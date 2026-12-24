//! Real, GGUF-embedded-vocabulary [`Tokenizer`] implementation. A GGUF
//! file embeds its tokenizer's full vocabulary directly in its key-value
//! metadata -- `tokenizer.ggml.tokens` with `tokenizer.ggml.merges` for a
//! byte-level BPE (`tokenizer.ggml.model == "gpt2"`, Qwen2's real
//! tokenizer shape), or with `tokenizer.ggml.scores` for a SentencePiece
//! BPE (`"llama"`, Llama 2 and Mistral) -- rather than shipping a separate
//! `tokenizer.json` file, so this constructs a real `tokenizers::Tokenizer`
//! programmatically via `BPE::builder().vocab_and_merges(...)` instead of
//! parsing bytes.
//! Encode/decode delegate to that real tokenizer exactly like
//! `loaders/huggingface::HuggingFaceTokenizer` does; the only difference
//! is construction. Kept entirely outside `magnetar-runtime` -- this crate
//! and `loaders/huggingface` each depend on `tokenizers` independently.

use crate::text_splitting::TextSplitting;
use magnetar_format_gguf::GgufMetadataValue;
use magnetar_runtime::ModelDigest;
use magnetar_runtime::production_model_ingestion::ProductionIngestionError;
use magnetar_runtime::tokenizer::{
    DecodeInput, DecodeOutput, EncodeInput, EncodeOutput, SpecialToken, SpecialTokenKind,
    TokenIdRange, Tokenizer, TokenizerArtifactId, TokenizerError, TokenizerFamily, TokenizerId,
    TokenizerMetadata, TokenizerRevision, TruncationPolicy,
};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer as HfTokenizerImpl};

fn malformed(reason: impl Into<String>) -> ProductionIngestionError {
    ProductionIngestionError::MalformedMetadata {
        reason: reason.into(),
    }
}

fn string_array<'a>(
    metadata: &'a BTreeMap<String, GgufMetadataValue>,
    key: &str,
) -> Option<Vec<&'a str>> {
    match metadata.get(key) {
        Some(GgufMetadataValue::Array(values)) => Some(
            values
                .iter()
                .filter_map(|value| match value {
                    GgufMetadataValue::String(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}

fn uint_value(metadata: &BTreeMap<String, GgufMetadataValue>, key: &str) -> Option<u64> {
    match metadata.get(key) {
        Some(GgufMetadataValue::UInt32(value)) => Some(u64::from(*value)),
        Some(GgufMetadataValue::UInt64(value)) => Some(*value),
        _ => None,
    }
}

struct BuiltTokenizerSpec {
    model: Value,
    normalizer: Value,
    pre_tokenizer: Value,
    decoder: Value,
}

fn vocab_json(tokens: &[&str]) -> Map<String, Value> {
    let mut map = Map::with_capacity(tokens.len());
    for (id, token) in tokens.iter().enumerate() {
        map.insert((*token).to_string(), json!(id as u32));
    }
    map
}

/// A byte-level BPE (`tokenizer.ggml.model == "gpt2"`, Qwen2's real
/// tokenizer shape) from the vocabulary and `tokenizer.ggml.merges`, its text
/// split as `tokenizer.ggml.pre` says.
fn byte_level_bpe(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    tokens: &[&str],
) -> Result<BuiltTokenizerSpec, ProductionIngestionError> {
    let merges_raw = string_array(metadata, "tokenizer.ggml.merges").ok_or_else(|| {
        malformed("GGUF metadata is missing required key 'tokenizer.ggml.merges'")
    })?;
    let merges: Vec<Value> = merges_raw
        .iter()
        .map(|entry| {
            entry
                .split_once(' ')
                .map(|(left, right)| json!([left, right]))
                .ok_or_else(|| {
                    malformed(format!(
                        "GGUF tokenizer.ggml.merges entry '{entry}' is not a space-separated pair"
                    ))
                })
        })
        .collect::<Result<_, _>>()?;
    let splitting = TextSplitting::from_metadata(metadata)?;
    Ok(BuiltTokenizerSpec {
        model: json!({
            "type": "BPE",
            "vocab": vocab_json(tokens),
            "merges": merges,
            "byte_fallback": false,
            "fuse_unk": false,
            "ignore_merges": splitting.ignore_merges,
        }),
        normalizer: splitting.normalizer,
        pre_tokenizer: splitting.pre_tokenizer,
        decoder: json!({
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true,
        }),
    })
}

/// llama.cpp's `token_type` for an ordinary vocabulary piece.
const NORMAL_TOKEN_TYPE: i32 = 1;

/// A SentencePiece BPE (`tokenizer.ggml.model == "llama"`).
fn sentencepiece_bpe(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    tokens: &[&str],
) -> Result<BuiltTokenizerSpec, ProductionIngestionError> {
    let scores: Vec<f32> = match metadata.get("tokenizer.ggml.scores") {
        Some(GgufMetadataValue::Array(values)) => values
            .iter()
            .map(|value| match value {
                GgufMetadataValue::Float32(score) => Ok(*score),
                _ => Err(malformed(
                    "GGUF tokenizer.ggml.scores holds a non-f32 value",
                )),
            })
            .collect::<Result<_, _>>()?,
        _ => {
            return Err(malformed(
                "GGUF metadata is missing required key 'tokenizer.ggml.scores'",
            ));
        }
    };
    let token_types: Vec<i32> = match metadata.get("tokenizer.ggml.token_type") {
        Some(GgufMetadataValue::Array(values)) => values
            .iter()
            .map(|value| match value {
                GgufMetadataValue::Int32(kind) => *kind,
                _ => NORMAL_TOKEN_TYPE,
            })
            .collect(),
        _ => vec![NORMAL_TOKEN_TYPE; tokens.len()],
    };
    if scores.len() != tokens.len() || token_types.len() != tokens.len() {
        return Err(malformed(format!(
            "GGUF declares {} tokens, {} scores and {} token types",
            tokens.len(),
            scores.len(),
            token_types.len()
        )));
    }

    let vocab_lookup: std::collections::HashMap<&str, u32> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (*token, id as u32))
        .collect();

    // (merged score, merged id, left id, right id, left, right).
    let mut ranked = Vec::new();
    for (id, piece) in tokens.iter().enumerate() {
        if token_types[id] != NORMAL_TOKEN_TYPE {
            continue;
        }
        for (split, _) in piece.char_indices().skip(1) {
            let (left, right) = piece.split_at(split);
            if let (Some(&left_id), Some(&right_id)) =
                (vocab_lookup.get(left), vocab_lookup.get(right))
            {
                ranked.push((scores[id], id as u32, left_id, right_id, left, right));
            }
        }
    }
    ranked.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    let merges: Vec<Value> = ranked
        .into_iter()
        .map(|(_, _, _, _, left, right)| json!([left, right]))
        .collect();

    let unk_token = uint_value(metadata, "tokenizer.ggml.unknown_token_id")
        .and_then(|id| tokens.get(id as usize))
        .copied();
    Ok(BuiltTokenizerSpec {
        model: json!({
            "type": "BPE",
            "vocab": vocab_json(tokens),
            "merges": merges,
            "byte_fallback": true,
            "fuse_unk": true,
            "unk_token": unk_token,
        }),
        normalizer: Value::Null,
        pre_tokenizer: json!({
            "type": "Metaspace",
            "replacement": "\u{2581}",
            "prepend_scheme": "first",
            "split": false,
        }),
        decoder: json!({
            "type": "Sequence",
            "decoders": [
                {
                    "type": "Replace",
                    "pattern": { "String": "\u{2581}" },
                    "content": " ",
                },
                { "type": "ByteFallback" },
                { "type": "Fuse" },
                { "type": "Strip", "content": " ", "start": 1, "stop": 0 },
            ],
        }),
    })
}

/// Gemma 4's tokenizer (`tokenizer.ggml.model == "gemma4"`).
fn gemma4_bpe(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    tokens: &[&str],
) -> Result<BuiltTokenizerSpec, ProductionIngestionError> {
    let merges_raw = string_array(metadata, "tokenizer.ggml.merges").ok_or_else(|| {
        malformed("GGUF metadata is missing required key 'tokenizer.ggml.merges'")
    })?;
    let merges: Vec<Value> = merges_raw
        .iter()
        .map(|entry| {
            let first = entry.chars().next().map_or(0, char::len_utf8);
            entry[first..]
                .find(' ')
                .map(|at| {
                    let (left, right) = entry.split_at(first + at);
                    json!([left, &right[1..]])
                })
                .ok_or_else(|| {
                    malformed(format!(
                        "GGUF tokenizer.ggml.merges entry '{entry}' is not a space-separated pair"
                    ))
                })
        })
        .collect::<Result<_, _>>()?;
    let unk_token = uint_value(metadata, "tokenizer.ggml.unknown_token_id")
        .and_then(|id| tokens.get(id as usize))
        .copied();
    Ok(BuiltTokenizerSpec {
        model: json!({
            "type": "BPE",
            "vocab": vocab_json(tokens),
            "merges": merges,
            "byte_fallback": true,
            "fuse_unk": true,
            "unk_token": unk_token,
        }),
        normalizer: json!({
            "type": "Replace",
            "pattern": { "String": " " },
            "content": "\u{2581}",
        }),
        pre_tokenizer: Value::Null,
        decoder: json!({
            "type": "Sequence",
            "decoders": [
                {
                    "type": "Replace",
                    "pattern": { "String": "\u{2581}" },
                    "content": " ",
                },
                { "type": "ByteFallback" },
                { "type": "Fuse" },
            ],
        }),
    })
}

/// Real, GGUF-embedded-vocabulary [`Tokenizer`] implementation
/// (Tokenizer Contract). Encode/decode delegate to a real
/// `tokenizers::Tokenizer` built from this GGUF file's own vocabulary.
pub struct GgufTokenizer {
    inner: HfTokenizerImpl,
    metadata: TokenizerMetadata,
}

impl GgufTokenizer {
    /// Builds a real tokenizer from a GGUF file's own key-value metadata:
    /// `tokenizer.ggml.model == "gpt2"` (byte-level BPE from
    /// `tokenizer.ggml.merges`, Qwen2's real tokenizer shape) or `"llama"`
    /// (SentencePiece BPE from the pieces' `tokenizer.ggml.scores`, with
    /// byte fallback). Validates the vocabulary against
    /// `expected_vocab_size` (the embedding table's real row count)
    /// exactly like `HuggingFaceTokenizer::from_bytes` does, for the same
    /// reason: a tokenizer vocabulary larger than the embedding table
    /// would let it produce a token id indexing past real weight rows.
    /// `tokenizer.ggml.add_bos_token` prefixes encodings that add special
    /// tokens with the beginning-of-sequence token.
    pub fn from_gguf_metadata(
        metadata: &BTreeMap<String, GgufMetadataValue>,
        artifact_id: impl Into<String>,
        expected_vocab_size: Option<u64>,
    ) -> Result<Self, ProductionIngestionError> {
        let model_kind = match metadata.get("tokenizer.ggml.model") {
            Some(GgufMetadataValue::String(value)) => value.as_str(),
            _ => {
                return Err(malformed(
                    "GGUF metadata is missing required string key 'tokenizer.ggml.model'",
                ));
            }
        };
        let tokens = string_array(metadata, "tokenizer.ggml.tokens").ok_or_else(|| {
            malformed("GGUF metadata is missing required key 'tokenizer.ggml.tokens'")
        })?;
        if tokens.is_empty() {
            return Err(malformed("GGUF metadata's tokenizer.ggml.tokens is empty"));
        }
        let vocabulary_size = tokens.len() as u32;
        if let Some(expected) = expected_vocab_size
            && u64::from(vocabulary_size) > expected
        {
            return Err(malformed(format!(
                "GGUF tokenizer.ggml.tokens vocabulary size {vocabulary_size} exceeds the \
                 model's real embedding table row count {expected}"
            )));
        }
        let (spec, family, byte_fallback) = match model_kind {
            "gpt2" => (byte_level_bpe(metadata, &tokens)?, "gguf-gpt2-bpe", false),
            "llama" => (
                sentencepiece_bpe(metadata, &tokens)?,
                "gguf-llama-spm",
                true,
            ),
            "gemma4" => (gemma4_bpe(metadata, &tokens)?, "gguf-gemma4-bpe", true),
            other => {
                return Err(ProductionIngestionError::UnsupportedFormat {
                    reason: format!(
                        "GGUF tokenizer.ggml.model is '{other}'; only 'gpt2' (byte-level BPE), \
                         'llama' (SentencePiece BPE) and 'gemma4' (BPE over SentencePiece \
                         pieces) are supported"
                    ),
                });
            }
        };

        let mut added_tokens: Vec<Value> = Vec::new();
        if let Some(GgufMetadataValue::Array(token_types)) =
            metadata.get("tokenizer.ggml.token_type")
        {
            // Both are matched whole in the text. A user-defined token
            // (Qwen's `<think>` and `<tool_call>`) is text the model writes:
            // decoding keeps it.
            const CONTROL_TOKEN_TYPE: i32 = 3;
            const USER_DEFINED_TOKEN_TYPE: i32 = 4;
            for (id, kind) in token_types.iter().enumerate() {
                if let GgufMetadataValue::Int32(
                    kind @ (CONTROL_TOKEN_TYPE | USER_DEFINED_TOKEN_TYPE),
                ) = kind
                    && let Some(text) = tokens.get(id)
                {
                    added_tokens.push(json!({
                        "id": id as u32,
                        "content": *text,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": *kind == CONTROL_TOKEN_TYPE,
                    }));
                }
            }
        }

        let post_processor = if matches!(
            metadata.get("tokenizer.ggml.add_bos_token"),
            Some(GgufMetadataValue::Bool(true))
        ) && let Some(bos) =
            uint_value(metadata, "tokenizer.ggml.bos_token_id")
                .and_then(|id| u32::try_from(id).ok())
            && let Some(text) = tokens.get(bos as usize)
        {
            let mut special_map = Map::new();
            special_map.insert(
                (*text).to_string(),
                json!({
                    "id": *text,
                    "ids": [bos],
                    "tokens": [*text],
                }),
            );
            json!({
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": *text, "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                ],
                "pair": [
                    { "SpecialToken": { "id": *text, "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "Sequence": { "id": "B", "type_id": 1 } },
                ],
                "special_tokens": special_map,
            })
        } else {
            Value::Null
        };

        let tokenizer_json = serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": spec.normalizer,
            "pre_tokenizer": spec.pre_tokenizer,
            "post_processor": post_processor,
            "decoder": spec.decoder,
            "model": spec.model,
        }))
        .map_err(|error| malformed(format!("GGUF tokenizer JSON serialization failed: {error}")))?;
        let inner = tokenizers::from_bytes(&tokenizer_json).map_err(|error| {
            malformed(format!(
                "GGUF vocabulary failed to build a tokenizer: {error}"
            ))
        })?;

        // `TokenizerMetadata::validate` rejects two special tokens sharing
        // the same id, regardless of kind -- a real constraint this
        // ingestor must satisfy exactly like `HuggingFaceTokenizer` does,
        // not a GGUF-specific relaxation. A real Hugging Face
        // `tokenizer_config.json` for a Qwen2 checkpoint commonly *omits*
        // `bos_token` entirely (Qwen2 has no true distinct
        // beginning-of-sequence token), so `HuggingFaceTokenizer` never
        // even attempts to register one there -- but GGUF's key-value
        // schema always writes a `tokenizer.ggml.bos_token_id` (llama.cpp's
        // real writer convention defaults it to the same id as
        // `eos_token_id` when the source model has no distinct one,
        // discovered running this ingestor against a real downloaded
        // Qwen2.5-0.5B-Instruct GGUF file, whose bos/eos ids are
        // identical). Registering ids in eos, bos, pad order and skipping
        // one that would collide with an id already claimed reproduces
        // exactly what the Hugging Face path's own field-omission already
        // achieves for the same real model.
        let mut special_tokens = Vec::new();
        let mut claimed_ids = std::collections::BTreeSet::new();
        let mut push_special = |kind: SpecialTokenKind, id: Option<u64>| {
            let Some(id) = id.and_then(|id| u32::try_from(id).ok()) else {
                return;
            };
            if !claimed_ids.insert(id) {
                return;
            }
            let Some(text) = tokens.get(id as usize) else {
                return;
            };
            special_tokens.push(SpecialToken::new(kind, *text, id));
        };
        push_special(
            SpecialTokenKind::Eos,
            uint_value(metadata, "tokenizer.ggml.eos_token_id"),
        );
        push_special(
            SpecialTokenKind::Bos,
            uint_value(metadata, "tokenizer.ggml.bos_token_id"),
        );
        push_special(
            SpecialTokenKind::Pad,
            uint_value(metadata, "tokenizer.ggml.padding_token_id"),
        );

        let max_id = special_tokens
            .iter()
            .map(|token| token.id)
            .max()
            .unwrap_or(0)
            .max(vocabulary_size.saturating_sub(1));

        let artifact_id = artifact_id.into();
        let tokenizer_metadata = TokenizerMetadata {
            id: TokenizerId::new(&artifact_id).map_err(|error| {
                malformed(format!("invalid tokenizer id '{artifact_id}': {error}"))
            })?,
            artifact: TokenizerArtifactId::new(&artifact_id).map_err(|error| {
                malformed(format!(
                    "invalid tokenizer artifact id '{artifact_id}': {error}"
                ))
            })?,
            digest: ModelDigest::sha256(
                tokens
                    .iter()
                    .flat_map(|token| token.as_bytes())
                    .copied()
                    .collect::<Vec<u8>>()
                    .as_slice(),
            ),
            family: TokenizerFamily::new(family).map_err(|error| malformed(error.to_string()))?,
            revision: TokenizerRevision::new("1").map_err(|error| malformed(error.to_string()))?,
            vocabulary_size,
            added_token_count: inner
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .count() as u32,
            token_id_range: TokenIdRange::new(0, max_id),
            model_max_length: None,
            special_tokens,
            additional_special_tokens: Vec::new(),
            byte_fallback,
            normalization: None,
            pre_tokenizer: None,
            supports_offsets: false,
            supports_token_type_ids: false,
            supports_browser: false,
        };
        tokenizer_metadata
            .validate()
            .map_err(|error| malformed(format!("tokenizer metadata failed validation: {error}")))?;

        Ok(Self {
            inner,
            metadata: tokenizer_metadata,
        })
    }
}

impl Tokenizer for GgufTokenizer {
    fn metadata(&self) -> &TokenizerMetadata {
        &self.metadata
    }

    fn encode(&self, input: EncodeInput) -> Result<EncodeOutput, TokenizerError> {
        if input.return_offsets && !self.metadata.supports_offsets {
            return Err(TokenizerError::OffsetsUnsupported);
        }
        let encode_options =
            EncodeOptions::default().with_add_special_tokens(input.add_special_tokens);
        let encodings = self
            .inner
            .encode(input.text.as_str(), &encode_options)
            .wait()
            .map_err(|error| TokenizerError::BatchInputInvalid {
                message: error.to_string(),
            })?;
        let mut token_ids: Vec<u32> = encodings
            .first()
            .map(|encoding| encoding.ids().to_vec())
            .unwrap_or_default();

        let limit = input.max_tokens;
        if let Some(limit) = limit
            && token_ids.len() > limit
        {
            match input.truncation {
                TruncationPolicy::None => {
                    return Err(TokenizerError::PromptTooLong {
                        token_count: token_ids.len(),
                        limit,
                    });
                }
                TruncationPolicy::Left | TruncationPolicy::ClientPolicy => {
                    let drop = token_ids.len() - limit;
                    token_ids.drain(0..drop);
                }
                TruncationPolicy::Right | TruncationPolicy::ModelDefault => {
                    token_ids.truncate(limit);
                }
                TruncationPolicy::Middle => {
                    let left = limit / 2;
                    let right = limit - left;
                    let tail_start = token_ids.len() - right;
                    let mut truncated = token_ids[..left].to_vec();
                    truncated.extend_from_slice(&token_ids[tail_start..]);
                    token_ids = truncated;
                }
            }
        }

        Ok(EncodeOutput {
            token_count: token_ids.len(),
            attention_mask: Some(vec![1u8; token_ids.len()]),
            token_type_ids: None,
            token_ids,
            offsets: None,
            diagnostics: Vec::new(),
        })
    }

    fn decode(&self, input: DecodeInput) -> Result<DecodeOutput, TokenizerError> {
        for id in &input.token_ids {
            if !self.metadata.token_id_range.contains(*id) {
                return Err(TokenizerError::InvalidTokenId { token_id: *id });
            }
        }
        let decode_options =
            DecodeOptions::default().with_skip_special_tokens(input.skip_special_tokens);
        let text = self
            .inner
            .decode(&input.token_ids, &decode_options)
            .map_err(|error| TokenizerError::InvalidUtf8 {
                message: error.to_string(),
            })?;
        Ok(DecodeOutput {
            text,
            consumed_token_count: input.token_ids.len(),
            pending_partial_state: None,
            diagnostics: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_metadata_with(
        bos: Option<u32>,
        eos: Option<u32>,
    ) -> BTreeMap<String, GgufMetadataValue> {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".into(),
            GgufMetadataValue::String("gpt2".into()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            GgufMetadataValue::Array(vec![
                GgufMetadataValue::String("<|endoftext|>".into()),
                GgufMetadataValue::String("hello".into()),
                GgufMetadataValue::String("world".into()),
            ]),
        );
        metadata.insert(
            "tokenizer.ggml.merges".into(),
            GgufMetadataValue::Array(Vec::new()),
        );
        if let Some(bos) = bos {
            metadata.insert(
                "tokenizer.ggml.bos_token_id".into(),
                GgufMetadataValue::UInt32(bos),
            );
        }
        if let Some(eos) = eos {
            metadata.insert(
                "tokenizer.ggml.eos_token_id".into(),
                GgufMetadataValue::UInt32(eos),
            );
        }
        metadata
    }

    /// A real, discovered bug: llama.cpp's GGUF writer always declares
    /// `tokenizer.ggml.bos_token_id`, defaulting it to the same id as
    /// `eos_token_id` for a model with no distinct BOS (Qwen2.5-0.5B-
    /// Instruct's real GGUF export does exactly this) --
    /// `TokenizerMetadata::validate` rejects two special tokens sharing
    /// one id regardless of kind, so both must not be registered.
    #[test]
    fn shared_bos_eos_id_does_not_conflict() {
        let metadata = tiny_metadata_with(Some(0), Some(0));
        let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "conflict-test", Some(3))
            .expect("a shared bos/eos id must not be treated as a validation conflict");
        assert!(
            tokenizer
                .metadata()
                .special_token(SpecialTokenKind::Eos)
                .is_some(),
            "eos must still be registered"
        );
        assert!(
            tokenizer
                .metadata()
                .special_token(SpecialTokenKind::Bos)
                .is_none(),
            "bos must be skipped once eos already claimed the same id"
        );
    }

    /// A byte-level BPE adds no space before the text: "hi" is "h" "i",
    /// not "Ġ" "h" "i", as llama.cpp and the upstream `tokenizer.json`
    /// encode it.
    #[test]
    fn byte_level_bpe_adds_no_space_before_the_text() {
        let mut metadata = tiny_metadata_with(None, None);
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            GgufMetadataValue::Array(
                ["Ġ", "h", "i"]
                    .into_iter()
                    .map(|token| GgufMetadataValue::String(token.into()))
                    .collect(),
            ),
        );
        let tokenizer =
            GgufTokenizer::from_gguf_metadata(&metadata, "prefix-test", Some(3)).unwrap();
        let encode = |text: &str| tokenizer.encode(EncodeInput::new(text)).unwrap().token_ids;
        assert_eq!(encode("hi"), vec![1, 2]);
        assert_eq!(encode("h i"), vec![1, 0, 2]);
        assert_eq!(encode(" hi"), vec![0, 1, 2]);
    }

    /// Gemma 4's tokenizer: spaces become `▁`, nothing is prepended, the
    /// merges run over the whole text, an unknown character falls back to
    /// its byte piece, and decoding restores the text.
    #[test]
    fn gemma4_bpe_merges_spaces_as_markers_with_byte_fallback() {
        let strings = |values: &[&str]| {
            GgufMetadataValue::Array(
                values
                    .iter()
                    .map(|value| GgufMetadataValue::String((*value).into()))
                    .collect(),
            )
        };
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "tokenizer.ggml.model".into(),
            GgufMetadataValue::String("gemma4".into()),
        );
        let mut tokens: Vec<String> = vec![
            "<unk>".into(),
            "h".into(),
            "i".into(),
            "\u{2581}".into(),
            "hi".into(),
            "\u{2581}hi".into(),
            "<0x21>".into(),
        ];
        for byte in 0u8..=u8::MAX {
            if byte != 0x21 {
                tokens.push(format!("<0x{byte:02X}>"));
            }
        }
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        metadata.insert("tokenizer.ggml.tokens".into(), strings(&token_refs));
        metadata.insert(
            "tokenizer.ggml.merges".into(),
            strings(&["h i", "\u{2581} hi"]),
        );
        metadata.insert(
            "tokenizer.ggml.unknown_token_id".into(),
            GgufMetadataValue::UInt32(0),
        );
        let tokenizer =
            GgufTokenizer::from_gguf_metadata(&metadata, "gemma4-test", Some(tokens.len() as u64))
                .unwrap();
        let encode = |text: &str| tokenizer.encode(EncodeInput::new(text)).unwrap().token_ids;
        assert_eq!(encode("hi"), vec![4]);
        assert_eq!(encode("hi hi!"), vec![4, 5, 6]);
        let decoded = tokenizer
            .decode(DecodeInput {
                token_ids: vec![4, 5, 6],
                skip_special_tokens: true,
                clean_up_tokenization_spaces: false,
                streaming_state: None,
            })
            .unwrap()
            .text;
        assert_eq!(decoded, "hi hi!");
    }

    #[test]
    fn distinct_bos_and_eos_ids_are_both_registered() {
        let metadata = tiny_metadata_with(Some(0), Some(1));
        let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "distinct-test", Some(3))
            .expect("distinct bos/eos ids build successfully");
        assert_eq!(
            tokenizer
                .metadata()
                .special_token(SpecialTokenKind::Bos)
                .map(|token| token.id),
            Some(0)
        );
        assert_eq!(
            tokenizer
                .metadata()
                .special_token(SpecialTokenKind::Eos)
                .map(|token| token.id),
            Some(1)
        );
    }
}

/// Real GGUF tokenizers against their upstream `tokenizer.json`: set
/// `MAGNETAR_GGUF_SPM_HEADER` (a SentencePiece checkpoint),
/// `MAGNETAR_GGUF_GEMMA4_HEADER` (a gemma4 one) or
/// `MAGNETAR_GGUF_BPE_HEADER` (a byte-level BPE one) to a prefix of a GGUF
/// file holding its whole header, and the matching
/// `MAGNETAR_GGUF_{SPM,GEMMA4,BPE}_TOKENIZER_JSON` to the same checkpoint's
/// `tokenizer.json`. `MAGNETAR_GGUF_PARITY_TEXT` adds a text file to the texts.
#[cfg(test)]
mod upstream_parity {
    use super::*;

    const CORPUS: [&str; 16] = [
        "First line.\nSecond line!\n\n- item: 1,234.56\n- item?\r\n\r\nEnd.",
        "I'M sure they'Ll say it's DON'T, won't they?",
        "{\n  \"key\": [1, 22, 333, 4444],\n  \"b\": null\n}\n",
        "e\u{301}te\u{301} \u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940} \u{6771}\u{4eac}abc \u{d55c}\u{ad6d}",
        "<|im_start|>assistant\n<think>\nLet me see.\n</think>\n\n<tool_call>{}</tool_call>",
        "camelCaseWords HTTPServer x_1 a  \t b   \n   c",
        "The capital of France is",
        "Hello, world!",
        " leading space and  double  spaces",
        "[INST] What is 2+2? [/INST]",
        "naïve café — résumé 東京 🚀",
        "def f(x):\n    return x * 2\n",
        "Numbers 1234567 and 3.14159, e=mc^2.",
        "\t\ttabs\nnewlines\r\n",
        "Unbelievably, internationalization is antidisestablishmentarianism.",
        "",
    ];

    /// `CORPUS`, then the file of `MAGNETAR_GGUF_PARITY_TEXT` by pieces of
    /// about 4,000 bytes.
    fn texts() -> Vec<String> {
        let mut texts: Vec<String> = CORPUS.iter().map(|text| text.to_string()).collect();
        if let Ok(path) = std::env::var("MAGNETAR_GGUF_PARITY_TEXT") {
            let characters: Vec<char> = std::fs::read_to_string(path).unwrap().chars().collect();
            texts.extend(characters.chunks(4_000).map(|piece| piece.iter().collect()));
        }
        texts
    }

    fn tokenizers(header_env: &str, json_env: &str) -> (GgufTokenizer, HfTokenizerImpl) {
        let header = std::fs::read(std::env::var(header_env).unwrap()).unwrap();
        let artifact = magnetar_format_gguf::parse_prefix(&header, u64::MAX / 4).unwrap();
        let ours = GgufTokenizer::from_gguf_metadata(&artifact.metadata, "parity", None).unwrap();
        let upstream_bytes = std::fs::read(std::env::var(json_env).unwrap()).unwrap();
        let upstream = tokenizers::from_bytes(&upstream_bytes).unwrap();
        (ours, upstream)
    }

    fn encode(tokenizer: &GgufTokenizer, text: &str, special: bool) -> Vec<u32> {
        let mut input = EncodeInput::new(text);
        input.add_special_tokens = special;
        tokenizer.encode(input).unwrap().token_ids
    }

    fn decode(tokenizer: &GgufTokenizer, token_ids: Vec<u32>) -> String {
        tokenizer
            .decode(DecodeInput {
                token_ids,
                skip_special_tokens: true,
                clean_up_tokenization_spaces: false,
                streaming_state: None,
            })
            .unwrap()
            .text
    }

    #[test]
    #[ignore = "needs a real SentencePiece GGUF header and its tokenizer.json"]
    fn encodes_and_decodes_like_the_upstream_tokenizer_json() {
        let (ours, upstream) = tokenizers(
            "MAGNETAR_GGUF_SPM_HEADER",
            "MAGNETAR_GGUF_SPM_TOKENIZER_JSON",
        );
        for text in texts() {
            let text = text.as_str();
            for special in [true, false] {
                let encode_options = EncodeOptions::default().with_add_special_tokens(special);
                let expected = upstream
                    .encode(text, &encode_options)
                    .wait()
                    .unwrap()
                    .first()
                    .map(|encoding| encoding.ids().to_vec())
                    .unwrap_or_default();
                let actual = encode(&ours, text, special);
                assert_eq!(
                    actual, expected,
                    "encoding {text:?} (special tokens {special})"
                );
                let decode_options = DecodeOptions::default().with_skip_special_tokens(true);
                assert_eq!(
                    decode(&ours, actual),
                    upstream.decode(&expected, &decode_options).unwrap(),
                    "decoding {text:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs a real byte-level BPE GGUF header and its tokenizer.json"]
    fn byte_level_bpe_encodes_and_decodes_like_the_upstream_tokenizer_json() {
        assert_text_parity(
            "MAGNETAR_GGUF_BPE_HEADER",
            "MAGNETAR_GGUF_BPE_TOKENIZER_JSON",
        );
    }

    #[test]
    #[ignore = "needs a real gemma4 GGUF header and its tokenizer.json"]
    fn gemma4_encodes_and_decodes_like_the_upstream_tokenizer_json() {
        assert_text_parity(
            "MAGNETAR_GGUF_GEMMA4_HEADER",
            "MAGNETAR_GGUF_GEMMA4_TOKENIZER_JSON",
        );
    }

    /// The text's own tokens; with special tokens, the beginning-of-sequence
    /// token before them when the file declares `add_bos_token` (an
    /// upstream `tokenizer.json` may leave that to `tokenizer_config.json`).
    fn assert_text_parity(header_env: &str, json_env: &str) {
        let (ours, upstream) = tokenizers(header_env, json_env);
        let bos = ours
            .metadata()
            .special_token(SpecialTokenKind::Bos)
            .map(|token| token.id);
        for text in texts() {
            let text = text.as_str();
            let encode_options = EncodeOptions::default().with_add_special_tokens(false);
            let expected = upstream
                .encode(text, &encode_options)
                .wait()
                .unwrap()
                .first()
                .map(|encoding| encoding.ids().to_vec())
                .unwrap_or_default();
            let actual = encode(&ours, text, false);
            assert_eq!(actual, expected, "encoding {text:?}");
            let with_special = encode(&ours, text, true);
            assert!(
                with_special == expected
                    || (bos.is_some()
                        && with_special[..1] == [bos.unwrap()]
                        && with_special[1..] == expected[..]),
                "encoding {text:?} with special tokens: {with_special:?}"
            );
            let decode_options = DecodeOptions::default().with_skip_special_tokens(true);
            assert_eq!(
                decode(&ours, actual),
                upstream.decode(&expected, &decode_options).unwrap(),
                "decoding {text:?}"
            );
        }
    }
}
