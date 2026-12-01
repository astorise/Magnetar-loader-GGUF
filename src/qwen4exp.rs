//! The `qwen4exp` architecture (Qwen3.8-Flash-Next) read from a GGUF file's
//! metadata, into the forms `loaders/huggingface` gives the same model:
//! gated-delta and indexed full-attention layers, residual streams, an
//! n-gram embedding, a mixture of experts in every layer with a shared
//! expert, zero-centered norms and a gated attention output. The keys are
//! the ones the ISTA-DASLab export declares (`design.md` D9); the three hash
//! arrays it also declares are read only to check them against the
//! derivation the n-gram operator makes.
//!
//! llama.cpp's converter reorders the linear-attention layers' value heads
//! (design D10), which the configuration says with `tiled_value_heads`.

use crate::config::{malformed, required_uint, uint_value};
use magnetar_format_gguf::GgufMetadataValue;
use magnetar_runtime::model::{
    DecoderExtensions, HyperConnectionConfig, LayerSpec, LinearAttentionConfig,
    MixtureOfExpertsConfig, ModelArchitectureConfig, NgramEmbeddingConfig, TokenSelectionConfig,
};
use magnetar_runtime::operator_semantics::NgramEmbedding;
use magnetar_runtime::production_model_ingestion::ProductionIngestionError;
use std::collections::BTreeMap;

pub const ARCHITECTURE: &str = "qwen4exp";

/// The first head's prime vocabulary starts above this when the file does
/// not say (`ple.vocab_size_base`, `ngram_vocab_size_base` upstream); the
/// head vocabularies the file lists are checked against it. The ISTA-DASLab
/// export has no such key, and a test file with a small table has.
const NGRAM_VOCABULARY_BASE: u64 = 20_000_000;
/// The combined n-gram vocabulary is padded to a multiple of this unless the
/// file says (`ple.vocab_size_divisor`, `make_ngram_vocab_size_divisible_by`).
const NGRAM_VOCABULARY_MULTIPLE: u32 = 128;
/// The seed of the n-gram hash multipliers the export was made with unless
/// the file says (`ple.seed`).
const NGRAM_SEED: u64 = 1234;

type Metadata = BTreeMap<String, GgufMetadataValue>;

fn array(metadata: &Metadata, key: &str) -> Option<Vec<u64>> {
    let GgufMetadataValue::Array(values) = metadata.get(key)? else {
        return None;
    };
    values
        .iter()
        .map(|value| match value {
            GgufMetadataValue::UInt32(value) => Some(u64::from(*value)),
            GgufMetadataValue::UInt64(value) => Some(*value),
            GgufMetadataValue::Int32(value) => u64::try_from(*value).ok(),
            GgufMetadataValue::Int64(value) => u64::try_from(*value).ok(),
            _ => None,
        })
        .collect()
}

fn narrow<T: TryFrom<u64>>(value: u64, key: &str) -> Result<T, ProductionIngestionError> {
    T::try_from(value).map_err(|_| malformed(format!("GGUF metadata's '{key}' is out of range")))
}

/// Sets `config`'s `qwen4exp` forms from `metadata`, on the base the common
/// keys gave (hidden size, layers, heads, head width, epsilon, rope base and
/// vocabulary).
pub fn apply(
    metadata: &Metadata,
    config: &mut ModelArchitectureConfig,
) -> Result<(), ProductionIngestionError> {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    let required = |name: &str| required_uint(metadata, &key(name));
    let layers = config.num_hidden_layers as usize;

    // Every `full_attention_interval`-th layer attends through an indexer;
    // the others mix with a gated-delta recurrence. The per-layer
    // compression ratios agree with that, or the file is not the model the
    // Components know.
    let interval = uint_value(metadata, &key("full_attention_interval")).unwrap_or(4);
    if interval == 0 {
        return Err(malformed("GGUF metadata's full_attention_interval is zero"));
    }
    let linear: Vec<bool> = (0..layers)
        .map(|layer| !(layer as u64 + 1).is_multiple_of(interval))
        .collect();
    let ratios = array(metadata, &key("attention.compress_ratios")).ok_or_else(|| {
        malformed("GGUF metadata is missing 'qwen4exp.attention.compress_ratios'")
    })?;
    if ratios.len() != layers {
        return Err(malformed(format!(
            "GGUF metadata's compress_ratios has {} entries for {layers} layers",
            ratios.len()
        )));
    }
    let mut compress_ratio = None;
    for (layer, (&ratio, &is_linear)) in ratios.iter().zip(&linear).enumerate() {
        if (ratio != 0) == is_linear {
            return Err(malformed(format!(
                "GGUF metadata's compress_ratios disagrees with full_attention_interval \
                 {interval} at layer {layer}"
            )));
        }
        if ratio != 0 && *compress_ratio.get_or_insert(ratio) != ratio {
            return Err(malformed(
                "GGUF metadata's compress_ratios are not one ratio on every indexed layer",
            ));
        }
    }

    let value_heads = required("ssm.time_step_rank")?;
    let inner = required("ssm.inner_size")?;
    if value_heads == 0 || !inner.is_multiple_of(value_heads) {
        return Err(malformed(format!(
            "GGUF metadata's ssm.inner_size {inner} is not a whole number of the \
             {value_heads} value heads"
        )));
    }
    config.linear_attention = Some(LinearAttentionConfig {
        layers: linear.clone(),
        key_heads: narrow(required("ssm.group_count")?, "ssm.group_count")?,
        value_heads: narrow(value_heads, "ssm.time_step_rank")?,
        key_head_dim: required("ssm.state_size")?,
        value_head_dim: inner / value_heads,
        conv_kernel: narrow(required("ssm.conv_kernel")?, "ssm.conv_kernel")?,
    });

    // The rotary part of each head: the dimension count over the head width
    // (Qwen3.5 text positions are equal on every M-RoPE axis, so the
    // interleaved sections come to one rotation of those first values).
    let rotary = required("rope.dimension_count")?;
    if rotary == 0 || rotary > config.head_dim {
        return Err(malformed(format!(
            "GGUF metadata's rope.dimension_count {rotary} does not fit the head width {}",
            config.head_dim
        )));
    }
    let expert_size = required("expert_feed_forward_length")?;
    let partial_rotary_factor = rotary as f64 / config.head_dim as f64;
    let layer = LayerSpec {
        sliding_window: None,
        head_dim: config.head_dim,
        num_key_value_heads: config.num_key_value_heads,
        rope_theta: config.rope_theta,
        partial_rotary_factor: (rotary != config.head_dim).then_some(partial_rotary_factor),
        value_from_key: false,
        kv_source_layer: None,
        intermediate_size: expert_size,
    };
    config.layer_layout = Some(vec![layer; layers]);
    config.attention_output_gate = true;
    // The export's norm weights are the effective multipliers (the Component
    // adds this offset, so the loader subtracts it).
    config.norm_weight_offset = Some(1.0);
    config.mixture_of_experts = Some(MixtureOfExpertsConfig {
        experts: narrow(required("expert_count")?, "expert_count")?,
        experts_per_token: narrow(required("expert_used_count")?, "expert_used_count")?,
        expert_intermediate_size: expert_size,
        shared_expert_intermediate_size: Some(required("expert_shared_feed_forward_length")?),
        normalize_top_k: true,
    });

    let hyper_connections = HyperConnectionConfig {
        streams: narrow(
            required("hyper_connection.count")?,
            "hyper_connection.count",
        )?,
        lowrank: narrow(
            required("hyper_connection.low_rank")?,
            "hyper_connection.low_rank",
        )?,
    };
    let token_selection = TokenSelectionConfig {
        heads: narrow(
            required("attention.indexer.head_count")?,
            "attention.indexer.head_count",
        )?,
        // One key head, which is what the indexer's projections hold.
        key_heads: 1,
        head_dim: required("attention.indexer.key_length")?,
        budget: narrow(
            required("attention.indexer.top_k")?,
            "attention.indexer.top_k",
        )?,
        compress_ratio: narrow(
            compress_ratio.ok_or_else(|| malformed("GGUF metadata has no indexed layer"))?,
            "compress_ratios",
        )?,
    };
    let extensions = DecoderExtensions {
        hyper_connections: Some(hyper_connections),
        ngram_embeddings: ngram_embeddings(metadata, config)?,
        token_selection: Some(token_selection),
        // The one numerical difference from Qwen3.5's linear attention.
        sigmoid_linear_gate: true,
        tiled_value_heads: true,
        ..DecoderExtensions::default()
    };
    config.decoder_extensions = extensions;
    Ok(())
}

/// The n-gram embedding's layers and geometry. `ple.layers` names decoder
/// layers from zero (the export's tensors sit in `blk.1` for `[1]`); the
/// embedding is the heads' rows side by side, `embedding_length_per_layer_input`
/// wide each.
fn ngram_embeddings(
    metadata: &Metadata,
    config: &ModelArchitectureConfig,
) -> Result<Option<NgramEmbeddingConfig>, ProductionIngestionError> {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    let Some(ple_layers) = array(metadata, &key("ple.layers")).filter(|ids| !ids.is_empty()) else {
        return Ok(None);
    };
    let layers = config.num_hidden_layers as usize;
    let mut flags = vec![false; layers];
    for &id in &ple_layers {
        *flags
            .get_mut(usize::try_from(id).unwrap_or(usize::MAX))
            .ok_or_else(|| malformed(format!("GGUF metadata's ple.layers names layer {id}")))? =
            true;
    }
    let required = |name: &str| required_uint(metadata, &key(name));
    let ngram_size: u32 = narrow(required("ple.ngram_size")?, "ple.ngram_size")?;
    let heads_per_ngram: u32 = narrow(required("ple.heads_per_ngram")?, "ple.heads_per_ngram")?;
    let heads = u64::from(ngram_size.saturating_sub(1)) * u64::from(heads_per_ngram);
    let eos_token: u32 = narrow(required("ple.eos_token_id")?, "ple.eos_token_id")?;
    let head_width = required("embedding_length_per_layer_input")?;
    let ngram = NgramEmbeddingConfig {
        layers: flags,
        embedding_dim: heads * head_width,
        conv_kernel: narrow(required("ple.conv_kernel")?, "ple.conv_kernel")?,
        ngram_size,
        heads_per_ngram,
        vocabulary_base: uint_value(metadata, &key("ple.vocab_size_base"))
            .unwrap_or(NGRAM_VOCABULARY_BASE),
        vocabulary_multiple: match uint_value(metadata, &key("ple.vocab_size_divisor")) {
            Some(multiple) => narrow(multiple, "ple.vocab_size_divisor")?,
            None => NGRAM_VOCABULARY_MULTIPLE,
        },
        seed: uint_value(metadata, &key("ple.seed")).unwrap_or(NGRAM_SEED),
        eos_token,
    };

    // The three hash arrays the file carries are what the operator derives
    // from the configuration for the first n-gram layer: refuse a file that
    // disagrees, since its table would be indexed by another hash.
    let hash = NgramEmbedding {
        ngram_size: ngram_size as usize,
        heads_per_ngram: heads_per_ngram as usize,
        vocab_size: config.vocab_size,
        vocab_base: ngram.vocabulary_base,
        layer_index: 0,
        seed: ngram.seed,
        eos_token_id: i64::from(eos_token),
        gathered_rows: false,
    };
    let sizes = hash.head_vocab_sizes();
    let offsets: Vec<u64> = sizes
        .iter()
        .scan(0_u64, |total, &size| {
            let offset = *total;
            *total += size;
            Some(offset)
        })
        .collect();
    let multipliers: Vec<u64> = hash
        .multipliers()
        .into_iter()
        .map(|multiplier| multiplier as u64)
        .collect();
    for (name, derived) in [
        ("ple.head_vocab_sizes", sizes),
        ("ple.head_offsets", offsets),
        ("ple.layer_multipliers", multipliers),
    ] {
        if let Some(declared) = array(metadata, &key(name))
            && declared != derived
        {
            return Err(malformed(format!(
                "GGUF metadata's {ARCHITECTURE}.{name} {declared:?} is not the n-gram hash this \
                 Runtime derives ({derived:?}): the file's table would be indexed differently"
            )));
        }
    }
    Ok(Some(ngram))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::normalize;
    use GgufMetadataValue::{Array, Float32, String as Text, UInt32, UInt64};

    /// The ISTA-DASLab export's metadata (everything but its tokenizer),
    /// as its headers declare it.
    fn real_metadata() -> Metadata {
        let u32s = |values: &[u32]| Array(values.iter().map(|&v| UInt32(v)).collect());
        let u64s = |values: &[u64]| Array(values.iter().map(|&v| UInt64(v)).collect());
        let mut ratios = Vec::new();
        for _ in 0..12 {
            ratios.extend([0, 0, 0, 4]);
        }
        let mut metadata = BTreeMap::new();
        let mut put = |name: &str, value: GgufMetadataValue| {
            metadata.insert(format!("qwen4exp.{name}"), value);
        };
        put("block_count", UInt32(48));
        put("embedding_length", UInt32(2560));
        put("attention.head_count", UInt32(24));
        put("attention.head_count_kv", UInt32(2));
        put("attention.key_length", UInt32(256));
        put("attention.value_length", UInt32(256));
        put("attention.layer_norm_rms_epsilon", Float32(1e-6));
        put("rope.freq_base", Float32(10_000_000.0));
        put("rope.dimension_count", UInt32(64));
        put("rope.dimension_sections", u32s(&[11, 11, 10, 0]));
        put("expert_count", UInt32(512));
        put("expert_used_count", UInt32(10));
        put("expert_feed_forward_length", UInt32(640));
        put("expert_shared_feed_forward_length", UInt32(640));
        put("ssm.conv_kernel", UInt32(4));
        put("ssm.state_size", UInt32(128));
        put("ssm.group_count", UInt32(16));
        put("ssm.time_step_rank", UInt32(48));
        put("ssm.inner_size", UInt32(6144));
        put("full_attention_interval", UInt32(4));
        put("hyper_connection.count", UInt32(4));
        put("hyper_connection.low_rank", UInt32(320));
        put("attention.indexer.head_count", UInt32(4));
        put("attention.indexer.key_length", UInt32(128));
        put("attention.indexer.top_k", UInt32(2048));
        put("attention.compress_ratios", u32s(&ratios));
        put("ple.layers", u32s(&[1]));
        put("ple.ngram_size", UInt32(3));
        put("ple.heads_per_ngram", UInt32(8));
        put("ple.conv_kernel", UInt32(4));
        put("ple.eos_token_id", UInt32(248_044));
        put("embedding_length_per_layer_input", UInt32(160));
        put(
            "ple.layer_multipliers",
            u64s(&[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
        );
        put(
            "ple.head_offsets",
            u64s(&[
                0,
                20_000_003,
                40_000_026,
                60_000_059,
                80_000_106,
                100_000_165,
                120_000_228,
                140_000_297,
                160_000_374,
                180_000_455,
                200_000_548,
                220_000_655,
                240_000_802,
                260_000_955,
                280_001_114,
                300_001_275,
            ]),
        );
        put(
            "ple.head_vocab_sizes",
            u64s(&[
                20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
                20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
                20_000_161, 20_000_171,
            ]),
        );
        metadata.insert("general.architecture".into(), Text("qwen4exp".into()));
        metadata
    }

    #[test]
    fn the_real_exports_metadata_gives_the_model_the_components_know() {
        let config = normalize(&real_metadata(), 248_320).unwrap();
        assert_eq!(
            (
                config.hidden_size,
                config.num_hidden_layers,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.vocab_size
            ),
            (2560, 48, 24, 2, 256, 248_320)
        );
        assert_eq!(config.rope_theta, 10_000_000.0);
        assert_eq!(config.hidden_activation.as_deref(), Some("silu"));
        assert!(config.attention_output_gate && !config.tie_word_embeddings);
        assert_eq!(config.norm_weight_offset, Some(1.0));
        // Layers 3, 7, ..., 47 are full attention; the rest gated-delta.
        let linear = config.linear_attention.as_ref().unwrap();
        assert_eq!(
            (
                linear.key_heads,
                linear.value_heads,
                linear.key_head_dim,
                linear.value_head_dim,
                linear.conv_kernel
            ),
            (16, 48, 128, 128, 4)
        );
        assert_eq!(linear.layers.iter().filter(|linear| **linear).count(), 36);
        assert!(linear.is_linear(0) && linear.is_linear(2) && !linear.is_linear(3));
        assert!(!linear.is_linear(47));
        let layout = config.layer_layout.as_ref().unwrap();
        assert_eq!(layout.len(), 48);
        assert_eq!(layout[0].partial_rotary_factor, Some(0.25));
        let moe = config.mixture_of_experts.unwrap();
        assert_eq!(
            (
                moe.experts,
                moe.experts_per_token,
                moe.expert_intermediate_size,
                moe.shared_expert_intermediate_size,
                moe.normalize_top_k
            ),
            (512, 10, 640, Some(640), true)
        );
        let extensions = &config.decoder_extensions;
        assert_eq!(
            extensions.hyper_connections,
            Some(HyperConnectionConfig {
                streams: 4,
                lowrank: 320
            })
        );
        let selection = extensions.token_selection.unwrap();
        assert_eq!(
            (
                selection.heads,
                selection.key_heads,
                selection.head_dim,
                selection.budget,
                selection.compress_ratio
            ),
            (4, 1, 128, 2048, 4)
        );
        let ngram = extensions.ngram_embeddings.as_ref().unwrap();
        assert_eq!(
            ngram
                .layers
                .iter()
                .enumerate()
                .filter(|(_, on)| **on)
                .map(|(layer, _)| layer)
                .collect::<Vec<_>>(),
            [1]
        );
        assert_eq!((ngram.embedding_dim, ngram.conv_kernel), (2560, 4));
        assert_eq!((ngram.ngram_size, ngram.heads_per_ngram), (3, 8));
        assert_eq!(ngram.eos_token, 248_044);
        assert!(extensions.sigmoid_linear_gate && extensions.tiled_value_heads);
    }

    /// A file whose n-gram hash is not the one this Runtime derives would
    /// index its table by other rows: refused.
    #[test]
    fn a_hash_the_runtime_does_not_derive_is_refused() {
        for name in [
            "ple.layer_multipliers",
            "ple.head_offsets",
            "ple.head_vocab_sizes",
        ] {
            let mut metadata = real_metadata();
            let key = format!("qwen4exp.{name}");
            let Some(Array(values)) = metadata.get_mut(&key) else {
                panic!("{key}");
            };
            let GgufMetadataValue::UInt64(first) = &mut values[1] else {
                panic!("{key}");
            };
            *first += 2;
            let error = normalize(&metadata, 248_320).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
        // Another vocabulary makes another multiplier.
        assert!(normalize(&real_metadata(), 248_321).is_err());
    }

    /// The three n-gram keys the real export lacks (a test file with a small
    /// table sets them) are read, and the hash arrays are checked against
    /// them.
    #[test]
    fn the_ngram_base_divisor_and_seed_come_from_the_file_when_it_has_them() {
        let mut metadata = real_metadata();
        let config = normalize(&metadata, 248_320).unwrap();
        let ngram = config.decoder_extensions.ngram_embeddings.unwrap();
        assert_eq!(
            (ngram.vocabulary_base, ngram.vocabulary_multiple, ngram.seed),
            (20_000_000, 128, 1234)
        );
        metadata.insert("qwen4exp.ple.seed".into(), UInt32(99));
        // The arrays the file carries were made with seed 1234.
        let error = normalize(&metadata, 248_320).unwrap_err().to_string();
        assert!(error.contains("ple.layer_multipliers"), "{error}");
        for name in [
            "ple.layer_multipliers",
            "ple.head_offsets",
            "ple.head_vocab_sizes",
        ] {
            metadata.remove(&format!("qwen4exp.{name}"));
        }
        metadata.insert("qwen4exp.ple.vocab_size_base".into(), UInt32(40));
        metadata.insert("qwen4exp.ple.vocab_size_divisor".into(), UInt32(8));
        let config = normalize(&metadata, 248_320).unwrap();
        let ngram = config.decoder_extensions.ngram_embeddings.unwrap();
        assert_eq!(
            (ngram.vocabulary_base, ngram.vocabulary_multiple, ngram.seed),
            (40, 8, 99)
        );
    }

    #[test]
    fn a_layer_pattern_that_disagrees_with_the_interval_is_refused() {
        let mut metadata = real_metadata();
        metadata.insert("qwen4exp.full_attention_interval".into(), UInt32(2));
        assert!(normalize(&metadata, 248_320).is_err());
        let mut metadata = real_metadata();
        let Some(Array(values)) = metadata.get_mut("qwen4exp.attention.compress_ratios") else {
            panic!("ratios");
        };
        values[3] = UInt32(0);
        assert!(normalize(&metadata, 248_320).is_err());
        let mut metadata = real_metadata();
        metadata.remove("qwen4exp.ssm.group_count");
        assert!(normalize(&metadata, 248_320).is_err());
    }
}
