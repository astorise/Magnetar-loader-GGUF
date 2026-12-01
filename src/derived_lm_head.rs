//! Tied-embedding `lm_head` derivation -- identical requirement and
//! algorithm to `loaders/huggingface::derived_lm_head` (that crate cannot
//! be depended on from here). A real GGUF export with `tie_word_embeddings:
//! true` genuinely omits `output.weight` entirely (llama.cpp's own GGUF
//! writer convention for tied checkpoints, matching Hugging Face's): a
//! synthetic `lm_head` tensor entry is added to the manifest, and a
//! payload-source wrapper answers a request for it by reading
//! `token_embedding`'s real bytes and transposing them, the same
//! row-major transpose `weight_layout.rs` implements for real, stored
//! projection weights.

use magnetar_runtime::model::ModelTensorMetadata;
use magnetar_runtime::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};

const LM_HEAD: &str = "lm_head";
const TOKEN_EMBEDDING: &str = "token_embedding";

/// If `tensors` has a `token_embedding` entry, no `lm_head` entry, and
/// `tied`, appends a synthetic `lm_head` tensor with `token_embedding`'s
/// shape swapped (`[vocab_size, hidden_size]` -> `[hidden_size,
/// vocab_size]`). Returns `true` if a synthetic tensor was appended.
pub fn append_synthetic_lm_head_if_tied(
    tensors: &mut Vec<ModelTensorMetadata>,
    tied: bool,
) -> bool {
    if !tied || tensors.iter().any(|tensor| tensor.name == LM_HEAD) {
        return false;
    }
    let Some(token_embedding) = tensors.iter().find(|tensor| tensor.name == TOKEN_EMBEDDING) else {
        return false;
    };
    if token_embedding.shape.len() != 2 {
        return false;
    }
    let mut lm_head = token_embedding.clone();
    lm_head.name = LM_HEAD.to_string();
    lm_head.shape.swap(0, 1);
    if crate::weight_layout::is_block_quantized(lm_head.storage_dtype) {
        // A block-quantized table is not transposed byte by byte: the
        // derived lm_head is the table's own bytes, declared as transposed
        // storage, and its digest still describes them.
        lm_head.layout =
            Some(magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT.to_string());
    } else {
        lm_head.digest = None;
    }
    tensors.push(lm_head);
    true
}

/// Wraps an inner payload source: a request for the `lm_head` identity is
/// answered by reading `token_embedding`'s real bytes from the inner
/// source and transposing them; every other identity passes through
/// unchanged.
pub struct DerivedLmHeadPayloadSource<S> {
    inner: S,
    token_embedding_range: ProductionPayloadRange,
    vocab_size: u64,
    hidden_size: u64,
    element_bytes: u64,
    /// The table's bytes are served untransposed (block-quantized storage).
    transposed_storage: bool,
}

impl<S> DerivedLmHeadPayloadSource<S> {
    /// `token_embedding` is the real tensor's own metadata (as discovered,
    /// *not* the synthetic `lm_head` entry).
    pub fn new(inner: S, token_embedding: &ModelTensorMetadata) -> Option<Self> {
        let (offset, length) = (token_embedding.offset_bytes?, token_embedding.size_bytes?);
        let [vocab_size, hidden_size] = token_embedding.shape[..] else {
            return None;
        };
        Some(Self {
            inner,
            token_embedding_range: ProductionPayloadRange {
                identity: TOKEN_EMBEDDING.to_string(),
                offset,
                length,
                digest: token_embedding.digest.clone(),
            },
            vocab_size,
            hidden_size,
            element_bytes: token_embedding.storage_dtype.descriptor().size_bytes(),
            transposed_storage: crate::weight_layout::is_block_quantized(
                token_embedding.storage_dtype,
            ),
        })
    }
}

impl<S: ProductionArtifactPayloadSource> ProductionArtifactPayloadSource
    for DerivedLmHeadPayloadSource<S>
{
    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<std::sync::Arc<dyn MappedPayload>>, ProductionIngestionError> {
        if range.identity == LM_HEAD {
            return Ok(None);
        }
        self.inner.map_payload(range)
    }

    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        if range.identity != LM_HEAD {
            return self.inner.read_payload(range);
        }
        let bytes = self.inner.read_payload(&self.token_embedding_range)?;
        if self.transposed_storage {
            return Ok(bytes);
        }
        let element_count = self
            .vocab_size
            .checked_mul(self.hidden_size)
            .ok_or_else(|| ProductionIngestionError::MalformedMetadata {
                reason: "derived lm_head element count overflows".into(),
            })?;
        if bytes.len() as u64 != element_count.saturating_mul(self.element_bytes) {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "token_embedding byte length {} does not match {}x{} elements at {} \
                     bytes/element while deriving lm_head",
                    bytes.len(),
                    self.vocab_size,
                    self.hidden_size,
                    self.element_bytes
                ),
            });
        }
        let rows = self.vocab_size as usize;
        let cols = self.hidden_size as usize;
        let element_bytes = self.element_bytes as usize;
        let mut transposed = vec![0u8; bytes.len()];
        for row in 0..rows {
            for col in 0..cols {
                let source_offset = (row * cols + col) * element_bytes;
                let dest_offset = (col * rows + row) * element_bytes;
                transposed[dest_offset..dest_offset + element_bytes]
                    .copy_from_slice(&bytes[source_offset..source_offset + element_bytes]);
            }
        }
        Ok(transposed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_runtime::model::ModelDType;
    use std::collections::BTreeMap;

    struct FixedPayloadSource(BTreeMap<String, Vec<u8>>);

    impl ProductionArtifactPayloadSource for FixedPayloadSource {
        fn read_payload(
            &self,
            range: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            self.0.get(&range.identity).cloned().ok_or_else(|| {
                ProductionIngestionError::PayloadOutOfBounds {
                    identity: range.identity.clone(),
                }
            })
        }
    }

    fn tensor(name: &str, shape: Vec<u64>) -> ModelTensorMetadata {
        ModelTensorMetadata {
            name: name.to_string(),
            shape,
            storage_dtype: ModelDType::F32,
            layout: None,
            shard: None,
            offset_bytes: Some(0),
            size_bytes: Some(0),
            quantization: None,
            expected_compute_dtype: None,
            digest: None,
        }
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn appends_synthetic_lm_head_only_when_tied_and_absent() {
        let mut tensors = vec![tensor("token_embedding", vec![16, 4])];
        assert!(append_synthetic_lm_head_if_tied(&mut tensors, true));
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[1].name, "lm_head");
        assert_eq!(tensors[1].shape, vec![4, 16]);
        assert!(tensors[1].digest.is_none());
    }

    #[test]
    fn does_not_append_when_untied() {
        let mut tensors = vec![tensor("token_embedding", vec![16, 4])];
        assert!(!append_synthetic_lm_head_if_tied(&mut tensors, false));
        assert_eq!(tensors.len(), 1);
    }

    #[test]
    fn does_not_append_when_lm_head_already_present() {
        let mut tensors = vec![
            tensor("token_embedding", vec![16, 4]),
            tensor("lm_head", vec![4, 16]),
        ];
        assert!(!append_synthetic_lm_head_if_tied(&mut tensors, true));
        assert_eq!(tensors.len(), 2);
    }

    /// A tied `Q8_0` table (`execute-direct-quantized-weights`): the derived
    /// lm_head serves the table's own packed bytes and declares them as
    /// transposed storage, keeping their digest, instead of a per-element
    /// byte transpose that would corrupt the blocks. Model Loading's
    /// conversion then yields the transpose of the dequantized table.
    #[test]
    fn derives_a_block_quantized_lm_head_as_the_tables_transposed_storage() {
        // vocab = 2 rows of hidden = 32 values: d = 1.0 then d = 0.5.
        let mut raw = 0x3C00_u16.to_le_bytes().to_vec();
        raw.extend((0..32).map(|i| i as u8));
        raw.extend(0x3800_u16.to_le_bytes());
        raw.extend((0..32).map(|i| (100 - i) as u8));
        let mut token_embedding = tensor("token_embedding", vec![2, 32]);
        token_embedding.storage_dtype = ModelDType::Q8;
        token_embedding.size_bytes = Some(raw.len() as u64);
        token_embedding.digest = Some(magnetar_runtime::model::ModelDigest::sha256(&raw));
        let mut tensors = vec![token_embedding.clone()];
        assert!(append_synthetic_lm_head_if_tied(&mut tensors, true));
        let lm_head = &tensors[1];
        assert_eq!(lm_head.shape, vec![32, 2]);
        assert_eq!(
            lm_head.layout.as_deref(),
            Some(magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT)
        );
        assert_eq!(lm_head.digest, token_embedding.digest);

        let source = DerivedLmHeadPayloadSource::new(
            FixedPayloadSource(BTreeMap::from([(
                "token_embedding".to_string(),
                raw.clone(),
            )])),
            &token_embedding,
        )
        .unwrap();
        let converted =
            magnetar_runtime::model_loading::host_tensor_from_payload_source(lm_head, &source)
                .unwrap();
        assert_eq!(converted.shape, vec![32, 2]);
        for h in 0..32 {
            assert_eq!(converted.data[h * 2], h as f32);
            assert_eq!(converted.data[h * 2 + 1], 0.5 * (100 - h) as f32);
        }
    }

    #[test]
    fn derives_lm_head_bytes_as_the_transpose_of_token_embedding() {
        // 2x3 (vocab=2, hidden=3): [[1,2,3],[4,5,6]]
        let raw = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut token_embedding = tensor("token_embedding", vec![2, 3]);
        token_embedding.offset_bytes = Some(0);
        token_embedding.size_bytes = Some(raw.len() as u64);
        let mut bytes_by_name = BTreeMap::new();
        bytes_by_name.insert("token_embedding".to_string(), raw);
        let source =
            DerivedLmHeadPayloadSource::new(FixedPayloadSource(bytes_by_name), &token_embedding)
                .unwrap();

        let derived = source
            .read_payload(&ProductionPayloadRange {
                identity: "lm_head".into(),
                offset: 0,
                length: 24,
                digest: None,
            })
            .unwrap();
        let values: Vec<f32> = derived
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        // 3x2 transpose: [[1,4],[2,5],[3,6]]
        assert_eq!(values, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
