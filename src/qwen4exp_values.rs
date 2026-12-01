//! The two value conversions a `qwen4exp` (Qwen3.8-Flash-Next) file needs,
//! done as its tensors are read.
//!
//! llama.cpp's converter writes a small set of per-layer `F32` tensors in
//! the form its own graph applies, where `loaders/huggingface` keeps the
//! checkpoint's:
//! - `ssm_a` is `-exp(A_log)` (the decay the recurrence multiplies by);
//!   the canonical `a_log` is `ln(-ssm_a)`.
//! - every zero-centered RMSNorm weight is stored as its effective
//!   multiplier, `1 + w` (the residual streams' mixers, the n-gram
//!   embedding's norms, the per-head query and key norms and the indexer's):
//!   the Component adds its `norm_weight_offset` of 1 itself, so the loader
//!   subtracts it. The gated-delta layers' own norm (`ssm_norm`) is a plain
//!   weight and is left as it is.
//!
//! Both are read off the real export (the weights' signs and means, and
//! Strata's graph, which multiplies by them with no offset).

use magnetar_runtime::model::{ModelArchitectureConfig, ModelDType, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// How one tensor's `f32` values change on the way from the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conversion {
    /// `ln(-x)`: llama.cpp's `-exp(A_log)` back to `A_log`.
    LogOfNegated,
    /// `x - 1`: an effective RMSNorm multiplier back to its zero-centered
    /// weight.
    SubtractOne,
}

impl Conversion {
    fn apply(self, value: f32, identity: &str) -> Result<f32, ProductionIngestionError> {
        let converted = match self {
            Self::LogOfNegated => {
                if value >= 0.0 {
                    return Err(ProductionIngestionError::MalformedMetadata {
                        reason: format!(
                            "tensor '{identity}' holds {value}: a decay stored as -exp(A_log) is \
                             negative"
                        ),
                    });
                }
                (-value).ln()
            }
            Self::SubtractOne => value - 1.0,
        };
        if !converted.is_finite() {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!("tensor '{identity}' converts to a non-finite value"),
            });
        }
        Ok(converted)
    }
}

/// The conversion of the canonical tensor `name`, if it has one.
pub fn conversion_of(name: &str) -> Option<Conversion> {
    let (_, field) = match name.strip_prefix("layers.") {
        Some(rest) => rest.split_once('.')?,
        None => ("", name),
    };
    match field {
        "linear_attn.a_log" => Some(Conversion::LogOfNegated),
        "attn_hyper.norm"
        | "mlp_hyper.norm"
        | "final_hyper.norm"
        | "ple.norm_key"
        | "ple.norm_query"
        | "ple.norm_conv"
        | "self_attn.q_norm"
        | "self_attn.k_norm"
        | "self_attn.index_q_norm"
        | "self_attn.index_k_norm" => Some(Conversion::SubtractOne),
        _ => None,
    }
}

/// The conversions the tensors of a `qwen4exp` file call for, with their
/// declared digests cleared (a digest describes the stored values, the
/// converted ones are not those). A tensor that is not `F32` is refused: the
/// export stores these in `F32`, and an unconverted copy would be wrong.
pub fn plan(
    tensors: &mut [ModelTensorMetadata],
) -> Result<BTreeMap<String, Conversion>, ProductionIngestionError> {
    let mut plan = BTreeMap::new();
    for tensor in tensors {
        let Some(conversion) = conversion_of(&tensor.name) else {
            continue;
        };
        if tensor.storage_dtype != ModelDType::F32 {
            return Err(ProductionIngestionError::UnsupportedFormat {
                reason: format!(
                    "tensor '{}' is stored as {:?}; only F32 values are converted ({conversion:?})",
                    tensor.name, tensor.storage_dtype
                ),
            });
        }
        tensor.digest = None;
        plan.insert(tensor.name.clone(), conversion);
    }
    Ok(plan)
}

/// Gives the file's one n-gram table (`per_layer_token_embd`, stored once
/// outside the blocks) the name of the table of the layer that embeds
/// n-grams, `layers.{n}.ple.table`, and returns the name the file knows it
/// by for each such rename. More than one n-gram layer would need one table
/// each, which the file does not carry: refused.
pub fn place_ngram_table(
    tensors: &mut [ModelTensorMetadata],
    config: &ModelArchitectureConfig,
) -> Result<BTreeMap<String, String>, ProductionIngestionError> {
    let mut renames = BTreeMap::new();
    let Some(table) = tensors
        .iter_mut()
        .find(|tensor| tensor.name == crate::naming::QWEN4EXP_NGRAM_TABLE)
    else {
        return Ok(renames);
    };
    let layers: Vec<usize> = config
        .decoder_extensions
        .ngram_embeddings
        .iter()
        .flat_map(|ngram| ngram.layers.iter().enumerate())
        .filter(|(_, on)| **on)
        .map(|(layer, _)| layer)
        .collect();
    let [layer] = layers[..] else {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!(
                "the file has one n-gram table, for {} n-gram layers",
                layers.len()
            ),
        });
    };
    let name = format!("layers.{layer}.ple.table");
    renames.insert(name.clone(), std::mem::replace(&mut table.name, name));
    Ok(renames)
}

/// Wraps an inner payload source: the tensors in the plan are read from it
/// and converted, the renamed ones are asked for by the name the inner
/// source knows; every other identity (and every mapping) passes through.
pub struct ConvertingPayloadSource<S> {
    inner: S,
    plan: BTreeMap<String, Conversion>,
    /// New identity -> the identity the inner source knows.
    renames: BTreeMap<String, String>,
}

impl<S> ConvertingPayloadSource<S> {
    pub fn new(
        inner: S,
        plan: BTreeMap<String, Conversion>,
        renames: BTreeMap<String, String>,
    ) -> Self {
        Self {
            inner,
            plan,
            renames,
        }
    }

    /// `range` as the inner source knows it.
    fn inner_range(&self, range: &ProductionPayloadRange) -> ProductionPayloadRange {
        match self.renames.get(&range.identity) {
            Some(original) => ProductionPayloadRange {
                identity: original.clone(),
                ..range.clone()
            },
            None => range.clone(),
        }
    }
}

impl<S: ProductionArtifactPayloadSource> ProductionArtifactPayloadSource
    for ConvertingPayloadSource<S>
{
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        let Some(conversion) = self.plan.get(&range.identity).copied() else {
            return self.inner.read_payload(&self.inner_range(range));
        };
        // The inner source verifies the stored bytes' digest, if any.
        let mut bytes = self.inner.read_payload(&self.inner_range(range))?;
        if bytes.len() % 4 != 0 {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "tensor '{}' is not a whole number of f32 values",
                    range.identity
                ),
            });
        }
        for chunk in bytes.chunks_exact_mut(4) {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            chunk.copy_from_slice(&conversion.apply(value, &range.identity)?.to_le_bytes());
        }
        Ok(bytes)
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        if self.plan.contains_key(&range.identity) {
            return Ok(None);
        }
        self.inner.map_payload(&self.inner_range(range))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Neg;

    struct Fixed(Vec<u8>);

    impl ProductionArtifactPayloadSource for Fixed {
        fn read_payload(
            &self,
            _range: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            Ok(self.0.clone())
        }
    }

    fn range(identity: &str) -> ProductionPayloadRange {
        ProductionPayloadRange {
            identity: identity.into(),
            offset: 0,
            length: 0,
            digest: None,
        }
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn values(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    /// Which canonical tensors are converted, and how: the decay, and every
    /// zero-centered norm but the gated-delta layers' own.
    #[test]
    fn the_converted_tensors_are_the_decay_and_the_zero_centered_norms() {
        for name in ["layers.4.linear_attn.a_log"] {
            assert_eq!(
                conversion_of(name),
                Some(Conversion::LogOfNegated),
                "{name}"
            );
        }
        for name in [
            "final_hyper.norm",
            "layers.0.attn_hyper.norm",
            "layers.0.mlp_hyper.norm",
            "layers.1.ple.norm_key",
            "layers.1.ple.norm_query",
            "layers.1.ple.norm_conv",
            "layers.3.self_attn.q_norm",
            "layers.3.self_attn.k_norm",
            "layers.3.self_attn.index_q_norm",
            "layers.3.self_attn.index_k_norm",
        ] {
            assert_eq!(conversion_of(name), Some(Conversion::SubtractOne), "{name}");
        }
        for name in [
            "layers.0.linear_attn.norm",
            "layers.0.linear_attn.dt_bias",
            "layers.0.linear_attn.conv1d",
            "layers.0.attn_hyper.down",
            "layers.1.ple.conv1d",
            "token_embedding",
            "lm_head",
        ] {
            assert_eq!(conversion_of(name), None, "{name}");
        }
    }

    #[test]
    fn values_convert_as_the_converter_wrote_them() {
        let plan = BTreeMap::from([
            (
                "layers.0.linear_attn.a_log".to_string(),
                Conversion::LogOfNegated,
            ),
            (
                "layers.3.self_attn.q_norm".to_string(),
                Conversion::SubtractOne,
            ),
        ]);
        // ssm_a = -exp(A_log) for A_log = 0, ln 2, -1.
        let ssm_a = f32_bytes(&[-1.0, -2.0, (-1.0_f32).exp().neg()]);
        let source = ConvertingPayloadSource::new(Fixed(ssm_a), plan.clone(), BTreeMap::new());
        let a_log = values(
            &source
                .read_payload(&range("layers.0.linear_attn.a_log"))
                .unwrap(),
        );
        for (value, expected) in a_log.iter().zip([0.0, 2.0_f32.ln(), -1.0]) {
            assert!((value - expected).abs() < 1e-6, "{value} vs {expected}");
        }
        let source = ConvertingPayloadSource::new(
            Fixed(f32_bytes(&[1.28, 0.94, 1.0])),
            plan.clone(),
            BTreeMap::new(),
        );
        let weights = values(
            &source
                .read_payload(&range("layers.3.self_attn.q_norm"))
                .unwrap(),
        );
        for (value, expected) in weights.iter().zip([0.28, -0.06, 0.0]) {
            assert!((value - expected).abs() < 1e-6, "{value} vs {expected}");
        }
        // Anything not in the plan passes through unchanged.
        let source =
            ConvertingPayloadSource::new(Fixed(f32_bytes(&[1.5])), plan.clone(), BTreeMap::new());
        assert_eq!(
            values(
                &source
                    .read_payload(&range("layers.0.linear_attn.norm"))
                    .unwrap()
            ),
            [1.5]
        );
        // A decay that is not negative is no -exp(A_log).
        let source = ConvertingPayloadSource::new(Fixed(f32_bytes(&[0.5])), plan, BTreeMap::new());
        assert!(
            source
                .read_payload(&range("layers.0.linear_attn.a_log"))
                .is_err()
        );
    }

    #[test]
    fn a_converted_tensor_that_is_not_f32_is_refused_and_its_digest_cleared() {
        let tensor = |name: &str, dtype| ModelTensorMetadata {
            name: name.into(),
            shape: vec![4],
            storage_dtype: dtype,
            layout: None,
            shard: None,
            offset_bytes: Some(0),
            size_bytes: Some(16),
            quantization: None,
            expected_compute_dtype: None,
            digest: Some(magnetar_runtime::model::ModelDigest::sha256(b"x")),
        };
        let mut tensors = vec![
            tensor("layers.3.self_attn.q_norm", ModelDType::F32),
            tensor("layers.0.linear_attn.norm", ModelDType::F32),
        ];
        let plan = plan(&mut tensors).unwrap();
        assert_eq!(plan.len(), 1);
        assert!(
            tensors[0].digest.is_none(),
            "converted values are not the stored ones"
        );
        assert!(tensors[1].digest.is_some());
        let mut half = vec![tensor("layers.3.self_attn.q_norm", ModelDType::F16)];
        assert!(super::plan(&mut half).is_err());
    }
}
