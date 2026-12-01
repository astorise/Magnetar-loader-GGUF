//! Normalizes real GGUF (llama.cpp convention) Qwen2 tensor names (e.g.
//! `blk.0.attn_q.weight`, `token_embd.weight`) into the exact same
//! canonical Model Artifact names `loaders/huggingface`'s own
//! `naming::normalize_tensor_name` produces from Hugging Face Safetensors
//! names -- `magnetar-runtime`'s Qwen Component resolves weight edges by
//! this canonical identity alone and has no notion of which bundle format
//! (Hugging Face bundle or GGUF file) a checkpoint originally came from.
//! GGUF's own tensor-naming convention (`blk.N.*`, `token_embd`,
//! `output_norm`, `output`) is documented by `ggml-org/llama.cpp`'s GGUF
//! writer/reader and is stable across llama.cpp-produced GGUF files for
//! the Qwen2/Qwen2.5 architecture family.

use magnetar_runtime::production_model_ingestion::ProductionIngestionError;

/// Normalizes one real GGUF Qwen2 tensor name into its canonical Model
/// Artifact name, or rejects it structurally. Mirrors `loaders/huggingface`'s
/// `normalize_tensor_name` exactly in its accepted/rejected shapes:
/// - `blk.N.attn_{q,k,v}.bias` is accepted and canonicalized to
///   `layers.N.self_attn.{q,k,v}_bias` (Qwen2/2.5's real architectural
///   QKV bias, the only bias GGUF Qwen2 exports carry), and
///   `blk.N.exp_probs_b.bias` to `layers.N.moe.selection_bias` (a sigmoid
///   router's selection-only bias, which the Component adds itself).
/// - a latent-attention layer's fused projections take internal names
///   that `layered_tensors.rs` splits by rows.
/// - any other bias tensor is rejected with `UnsupportedFormat`: the
///   production Qwen Component's graph does not add a bias term to any
///   other projection, so silently dropping one would produce numerically
///   wrong results rather than a fail-closed error.
/// - an unrecognized name is rejected with `MalformedMetadata` naming it.
pub fn normalize_tensor_name(raw: &str) -> Result<String, ProductionIngestionError> {
    if let Some(suffix) = raw.strip_suffix(".bias") {
        if let Some(layer_suffix) = suffix.strip_prefix("blk.")
            && let Some((layer_index, rest)) = layer_suffix.split_once('.')
            && layer_index.parse::<u64>().is_ok()
        {
            let canonical_bias_suffix = match rest {
                "attn_q" => Some("self_attn.q_bias"),
                "attn_k" => Some("self_attn.k_bias"),
                "attn_v" => Some("self_attn.v_bias"),
                // A sigmoid router's selection-only bias per expert.
                "exp_probs_b" => Some("moe.selection_bias"),
                _ => None,
            };
            if let Some(canonical_bias_suffix) = canonical_bias_suffix {
                return Ok(format!("layers.{layer_index}.{canonical_bias_suffix}"));
            }
        }
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: format!(
                "tensor '{raw}' is a bias term for '{suffix}'; only attention q/k/v bias \
                 terms and a router's selection bias are supported"
            ),
        });
    }
    let Some(name) = raw.strip_suffix(".weight") else {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!("tensor '{raw}' does not end in '.weight' or '.bias'"),
        });
    };

    if name == "token_embd" {
        return Ok("token_embedding".to_string());
    }
    if name == "output_norm" {
        return Ok("final_norm".to_string());
    }
    if name == "output" {
        return Ok("lm_head".to_string());
    }
    if name == "rope_freqs" {
        // llama.cpp stores a per-frequency RoPE scaling (Llama 3.1+) as
        // precomputed factors, which no Model Component reads from GGUF.
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: "tensor 'rope_freqs.weight' declares a per-frequency RoPE scaling, which \
                     GGUF loading does not support"
                .into(),
        });
    }
    if let Some(layer_suffix) = name.strip_prefix("blk.") {
        let (layer_index, rest) = layer_suffix.split_once('.').ok_or_else(|| {
            ProductionIngestionError::MalformedMetadata {
                reason: format!("tensor '{raw}' has an unrecognized per-layer name shape"),
            }
        })?;
        layer_index
            .parse::<u64>()
            .map_err(|_| ProductionIngestionError::MalformedMetadata {
                reason: format!("tensor '{raw}' has a non-numeric layer index '{layer_index}'"),
            })?;
        let canonical_suffix = match rest {
            "attn_norm" => "input_norm",
            "ffn_norm" => "post_attn_norm",
            "attn_q" => "self_attn.q_proj",
            "attn_k" => "self_attn.k_proj",
            "attn_v" => "self_attn.v_proj",
            "attn_output" => "self_attn.o_proj",
            "ffn_gate" => "mlp.gate_proj",
            "ffn_up" => "mlp.up_proj",
            "ffn_down" => "mlp.down_proj",
            // `execute-and-cache-moe-experts` F02 (llama.cpp's `qwen2moe`):
            // the router, the stacked routed experts, and the shared expert
            // with its scalar gate.
            "ffn_gate_inp" => "moe.router_proj",
            "ffn_gate_exps" => "moe.experts_gate_proj",
            "ffn_up_exps" => "moe.experts_up_proj",
            "ffn_down_exps" => "moe.experts_down_proj",
            "ffn_gate_shexp" => "moe.shared_gate_proj",
            "ffn_up_shexp" => "moe.shared_up_proj",
            "ffn_down_shexp" => "moe.shared_down_proj",
            "ffn_gate_inp_shexp" => "moe.shared_expert_gate",
            // Latent attention (`express-latent-attention-forms`): the
            // fused projections take internal names that
            // `layered_tensors.rs` splits by rows.
            "attn_q_a" => "self_attn.q_a_proj",
            "attn_q_a_norm" => "self_attn.q_a_norm",
            "attn_q_b" => crate::layered_tensors::QUERY_UP_PROJECTION,
            "attn_kv_a_mqa" => crate::layered_tensors::LATENT_DOWN_PROJECTION,
            "attn_kv_a_norm" => "self_attn.kv_a_norm",
            "attn_kv_b" => crate::layered_tensors::LATENT_UP_PROJECTION,
            "attn_k_b" => crate::layered_tensors::KEY_UP_PER_HEAD,
            "attn_v_b" => crate::layered_tensors::VALUE_UP_PER_HEAD,
            other => {
                return Err(ProductionIngestionError::MalformedMetadata {
                    reason: format!(
                        "tensor '{raw}' names an unrecognized per-layer field '{other}'"
                    ),
                });
            }
        };
        return Ok(format!("layers.{layer_index}.{canonical_suffix}"));
    }

    Err(ProductionIngestionError::MalformedMetadata {
        reason: format!(
            "tensor '{raw}' does not match any recognized Qwen2 GGUF tensor name shape"
        ),
    })
}

/// The canonical name of `raw` in a file of `architecture`: a `gemma4`
/// file's layered decoder names its norms differently from the others
/// (its `ffn_norm` precedes the MLP, its `post_attention_norm` follows
/// attention), carries per-head `q_norm`/`k_norm`, a per-layer scalar and
/// per-layer input weights, and a `rope_freqs` table the loader reads
/// itself. Tables packing every layer's per-layer inputs, its fused expert
/// gate and up projections and its router take internal names that
/// `layered_tensors.rs` replaces with the per-layer and stacked tensors.
pub fn normalize_tensor_name_for(
    raw: &str,
    architecture: &str,
) -> Result<String, ProductionIngestionError> {
    if architecture == "qwen4exp" {
        return normalize_qwen4exp_tensor_name(raw);
    }
    if architecture != "gemma4" {
        return normalize_tensor_name(raw);
    }
    // The router's input scale and the experts' output scales have no
    // `.weight` suffix.
    if let Some((layer_index, field)) = raw
        .strip_suffix(".scale")
        .and_then(|name| name.strip_prefix("blk."))
        .and_then(|layer| layer.split_once('.'))
        .filter(|(index, _)| index.parse::<u64>().is_ok())
    {
        let canonical = match field {
            "ffn_gate_inp" => crate::layered_tensors::ROUTER_SCALE,
            "ffn_down_exps" => "moe.per_expert_scale",
            other => {
                return Err(ProductionIngestionError::MalformedMetadata {
                    reason: format!("tensor '{raw}' scales an unrecognized field '{other}'"),
                });
            }
        };
        return Ok(format!("layers.{layer_index}.{canonical}"));
    }
    let name =
        raw.strip_suffix(".weight")
            .ok_or_else(|| ProductionIngestionError::MalformedMetadata {
                reason: format!("tensor '{raw}' does not end in '.weight' or '.scale'"),
            })?;
    match name {
        "token_embd" => return Ok("token_embedding".into()),
        "output_norm" => return Ok("final_norm".into()),
        "output" => return Ok("lm_head".into()),
        "rope_freqs" => return Ok("rope_freqs".into()),
        "per_layer_proj_norm" => return Ok("per_layer_projection_norm".into()),
        "per_layer_token_embd" => {
            return Ok(crate::layered_tensors::PER_LAYER_EMBEDDING_TABLE.into());
        }
        "per_layer_model_proj" => {
            return Ok(crate::layered_tensors::PER_LAYER_PROJECTION_TABLE.into());
        }
        _ => {}
    }
    let Some((layer_index, rest)) = name
        .strip_prefix("blk.")
        .and_then(|layer| layer.split_once('.'))
        .filter(|(index, _)| index.parse::<u64>().is_ok())
    else {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!("tensor '{raw}' does not match any recognized gemma4 tensor name"),
        });
    };
    let canonical_suffix = match rest {
        "attn_norm" => "input_norm",
        "post_attention_norm" => "post_attn_norm",
        "ffn_norm" => "pre_ffn_norm",
        "post_ffw_norm" => "post_ffn_norm",
        "pre_ffw_norm_2" => "pre_ffn_norm_2",
        "post_ffw_norm_1" => "post_ffn_norm_1",
        "post_ffw_norm_2" => "post_ffn_norm_2",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "layer_output_scale" => "layer_scalar",
        "inp_gate" => "per_layer_input_gate",
        "proj" => "per_layer_projection",
        "post_norm" => "post_per_layer_input_norm",
        // Routed experts: the router and fused gate and up projections are
        // derived (`layered_tensors.rs`); separate gate, up and down
        // projections are already stacked.
        "ffn_gate_inp" => crate::layered_tensors::ROUTER_PROJECTION,
        "ffn_gate_up_exps" => crate::layered_tensors::EXPERTS_GATE_UP,
        "ffn_gate_exps" => "moe.experts_gate_proj",
        "ffn_up_exps" => "moe.experts_up_proj",
        "ffn_down_exps" => "moe.experts_down_proj",
        other => {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "tensor '{raw}' names an unrecognized gemma4 per-layer field '{other}'"
                ),
            });
        }
    };
    Ok(format!("layers.{layer_index}.{canonical_suffix}"))
}

/// The n-gram embedding table's name before the loader knows which layer it
/// belongs to: llama.cpp stores it once, outside the blocks
/// (`per_layer_token_embd`), where the Runtime keeps one per n-gram layer.
pub const QWEN4EXP_NGRAM_TABLE: &str = "ngram_table";

/// The canonical name of a `qwen4exp` (Qwen3.8-Flash-Next) GGUF tensor, in
/// the names `loaders/huggingface` gives the same weights: the residual
/// streams' mixers (`hc_*`), the gated-delta layers' `ssm_*` tensors, the
/// gated, indexed full attention, the n-gram embedding's `ple_*` tensors and
/// the routed experts with their shared expert. `ssm_a` (no `.weight`) and
/// `ssm_dt.bias` are the two tensors whose names do not end in `.weight`;
/// `ssm_a` is `-exp(a_log)` and the loader converts its values.
pub fn normalize_qwen4exp_tensor_name(raw: &str) -> Result<String, ProductionIngestionError> {
    let unrecognized = |what: &str| ProductionIngestionError::MalformedMetadata {
        reason: format!("tensor '{raw}' {what}"),
    };
    // `ssm_a` has no suffix and `ssm_dt` is a `.bias`: the two tensors of the
    // file that are not `.weight`s, each valid under its own spelling only.
    let name = match (raw.strip_suffix(".weight"), raw.strip_suffix(".bias")) {
        (Some(name), _) if !name.ends_with(".ssm_dt") && !name.ends_with(".ssm_a") => name,
        (_, Some(name)) if name.ends_with(".ssm_dt") => name,
        (None, None) if raw.ends_with(".ssm_a") => raw,
        _ => {
            return Err(unrecognized(
                "does not end in '.weight' (or is not 'ssm_dt.bias' or 'ssm_a')",
            ));
        }
    };
    match name {
        "token_embd" => return Ok("token_embedding".into()),
        "output" => return Ok("lm_head".into()),
        "output_hc_norm" => return Ok("final_hyper.norm".into()),
        "output_hc_down" => return Ok("final_hyper.down".into()),
        "output_hc_up" => return Ok("final_hyper.up".into()),
        "per_layer_token_embd" => return Ok(QWEN4EXP_NGRAM_TABLE.into()),
        _ => {}
    }
    let Some((layer_index, rest)) = name
        .strip_prefix("blk.")
        .and_then(|layer| layer.split_once('.'))
        .filter(|(index, _)| index.parse::<u64>().is_ok())
    else {
        return Err(unrecognized(
            "does not match any recognized qwen4exp tensor name",
        ));
    };
    let canonical_suffix = match rest {
        // The residual streams' mixers around each block.
        "hc_attn_norm" => "attn_hyper.norm",
        "hc_attn_down" => "attn_hyper.down",
        "hc_attn_up" => "attn_hyper.up",
        "hc_attn_inject" => "attn_hyper.inject",
        "hc_ffn_norm" => "mlp_hyper.norm",
        "hc_ffn_down" => "mlp_hyper.down",
        "hc_ffn_up" => "mlp_hyper.up",
        "hc_ffn_inject" => "mlp_hyper.inject",
        // Gated-delta layers.
        "attn_qkv" => "linear_attn.in_qkv",
        "attn_gate" => "linear_attn.in_z",
        "ssm_alpha" => "linear_attn.in_a",
        "ssm_beta" => "linear_attn.in_b",
        "ssm_conv1d" => "linear_attn.conv1d",
        "ssm_a" => "linear_attn.a_log",
        "ssm_dt" => "linear_attn.dt_bias",
        "ssm_norm" => "linear_attn.norm",
        "ssm_out" => "linear_attn.out",
        // Full attention: the fused query-and-gate projection, and the
        // indexer that selects the tokens it reads.
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "indexer.q_proj" => "self_attn.index_q_proj",
        "indexer.k_proj" => "self_attn.index_k_proj",
        "indexer.q_norm" => "self_attn.index_q_norm",
        "indexer.k_norm" => "self_attn.index_k_norm",
        // The routed experts and the shared expert with its gate.
        "ffn_gate_inp" => "moe.router_proj",
        "ffn_gate_exps" => "moe.experts_gate_proj",
        "ffn_up_exps" => "moe.experts_up_proj",
        "ffn_down_exps" => "moe.experts_down_proj",
        "ffn_gate_shexp" => "moe.shared_gate_proj",
        "ffn_up_shexp" => "moe.shared_up_proj",
        "ffn_down_shexp" => "moe.shared_down_proj",
        "ffn_gate_inp_shexp" => "moe.shared_expert_gate",
        // The n-gram embedding's layer.
        "ple_key" => "ple.key",
        "ple_value" => "ple.value",
        "ple_conv1d" => "ple.conv1d",
        "ple_norm_key" => "ple.norm_key",
        "ple_norm_query" => "ple.norm_query",
        "ple_norm_conv" => "ple.norm_conv",
        other => {
            return Err(unrecognized(&format!(
                "names an unrecognized qwen4exp per-layer field '{other}'"
            )));
        }
    };
    Ok(format!("layers.{layer_index}.{canonical_suffix}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_top_level_tensors() {
        assert_eq!(
            normalize_tensor_name("token_embd.weight").unwrap(),
            "token_embedding"
        );
        assert_eq!(
            normalize_tensor_name("output_norm.weight").unwrap(),
            "final_norm"
        );
        assert_eq!(normalize_tensor_name("output.weight").unwrap(), "lm_head");
    }

    #[test]
    fn normalizes_per_layer_tensors() {
        assert_eq!(
            normalize_tensor_name("blk.0.attn_q.weight").unwrap(),
            "layers.0.self_attn.q_proj"
        );
        assert_eq!(
            normalize_tensor_name("blk.12.ffn_down.weight").unwrap(),
            "layers.12.mlp.down_proj"
        );
        assert_eq!(
            normalize_tensor_name("blk.3.attn_norm.weight").unwrap(),
            "layers.3.input_norm"
        );
        assert_eq!(
            normalize_tensor_name("blk.3.ffn_norm.weight").unwrap(),
            "layers.3.post_attn_norm"
        );
    }

    #[test]
    fn normalizes_mixture_of_experts_tensors() {
        for (raw, canonical) in [
            ("blk.2.ffn_gate_inp.weight", "layers.2.moe.router_proj"),
            (
                "blk.2.ffn_gate_exps.weight",
                "layers.2.moe.experts_gate_proj",
            ),
            ("blk.2.ffn_up_exps.weight", "layers.2.moe.experts_up_proj"),
            (
                "blk.2.ffn_down_exps.weight",
                "layers.2.moe.experts_down_proj",
            ),
            (
                "blk.2.ffn_gate_shexp.weight",
                "layers.2.moe.shared_gate_proj",
            ),
            ("blk.2.ffn_up_shexp.weight", "layers.2.moe.shared_up_proj"),
            (
                "blk.2.ffn_down_shexp.weight",
                "layers.2.moe.shared_down_proj",
            ),
            (
                "blk.2.ffn_gate_inp_shexp.weight",
                "layers.2.moe.shared_expert_gate",
            ),
        ] {
            assert_eq!(normalize_tensor_name(raw).unwrap(), canonical);
        }
    }

    #[test]
    fn normalizes_qkv_bias_tensors() {
        assert_eq!(
            normalize_tensor_name("blk.0.attn_q.bias").unwrap(),
            "layers.0.self_attn.q_bias"
        );
        assert_eq!(
            normalize_tensor_name("blk.0.attn_k.bias").unwrap(),
            "layers.0.self_attn.k_bias"
        );
        assert_eq!(
            normalize_tensor_name("blk.7.attn_v.bias").unwrap(),
            "layers.7.self_attn.v_bias"
        );
    }

    #[test]
    fn rejects_bias_tensors_outside_qkv() {
        let error = normalize_tensor_name("blk.0.attn_output.bias").unwrap_err();
        assert!(matches!(
            error,
            ProductionIngestionError::UnsupportedFormat { .. }
        ));
        let error = normalize_tensor_name("blk.0.ffn_gate.bias").unwrap_err();
        assert!(matches!(
            error,
            ProductionIngestionError::UnsupportedFormat { .. }
        ));
        let error = normalize_tensor_name("output.bias").unwrap_err();
        assert!(matches!(
            error,
            ProductionIngestionError::UnsupportedFormat { .. }
        ));
    }

    #[test]
    fn rejects_unrecognized_names() {
        let error = normalize_tensor_name("blk.0.some_new_field.weight").unwrap_err();
        assert!(matches!(
            error,
            ProductionIngestionError::MalformedMetadata { .. }
        ));
        let error2 = normalize_tensor_name("something_else_entirely").unwrap_err();
        assert!(matches!(
            error2,
            ProductionIngestionError::MalformedMetadata { .. }
        ));
    }

    /// A `deepseek2` file's latent-attention projections and router bias.
    #[test]
    fn latent_attention_tensors_take_their_names() {
        let cases = [
            ("blk.2.attn_q_a.weight", "layers.2.self_attn.q_a_proj"),
            ("blk.2.attn_q_a_norm.weight", "layers.2.self_attn.q_a_norm"),
            ("blk.2.attn_q_b.weight", "layers.2.packed.q_b_proj"),
            (
                "blk.2.attn_kv_a_mqa.weight",
                "layers.2.packed.kv_a_proj_with_mqa",
            ),
            (
                "blk.2.attn_kv_a_norm.weight",
                "layers.2.self_attn.kv_a_norm",
            ),
            ("blk.2.attn_kv_b.weight", "layers.2.packed.kv_b_proj"),
            ("blk.2.attn_k_b.weight", "layers.2.packed.k_b_proj"),
            ("blk.2.attn_v_b.weight", "layers.2.packed.v_b_proj"),
            ("blk.2.exp_probs_b.bias", "layers.2.moe.selection_bias"),
        ];
        for (raw, canonical) in cases {
            assert_eq!(normalize_tensor_name(raw).unwrap(), canonical, "{raw}");
        }
    }

    /// Every tensor field of `DeepSeek-V2-Lite-Chat.Q4_K_M.gguf`
    /// (mradermacher, 2024), as listed by its header, has a canonical name.
    #[test]
    fn every_tensor_of_a_real_deepseek2_file_has_a_name() {
        let fields = [
            "attn_kv_a_mqa",
            "attn_kv_a_norm",
            "attn_kv_b",
            "attn_norm",
            "attn_output",
            "attn_q",
            "ffn_down",
            "ffn_down_exps",
            "ffn_down_shexp",
            "ffn_gate",
            "ffn_gate_exps",
            "ffn_gate_inp",
            "ffn_gate_shexp",
            "ffn_norm",
            "ffn_up",
            "ffn_up_exps",
            "ffn_up_shexp",
        ];
        for field in fields {
            let raw = format!("blk.3.{field}.weight");
            assert!(
                normalize_tensor_name_for(&raw, "deepseek2").is_ok(),
                "{raw}"
            );
        }
        for raw in ["output.weight", "output_norm.weight", "token_embd.weight"] {
            assert!(normalize_tensor_name_for(raw, "deepseek2").is_ok(), "{raw}");
        }
    }
}
#[cfg(test)]
mod gemma4_tests {
    use super::*;

    /// The tensor names of llama.cpp's `gemma4` files (read from the
    /// headers of `google/gemma-4-*-it-qat-q4_0-gguf`).
    #[test]
    fn gemma4_tensors_take_the_layered_logical_names() {
        let cases = [
            ("token_embd.weight", "token_embedding"),
            ("output_norm.weight", "final_norm"),
            ("rope_freqs.weight", "rope_freqs"),
            ("per_layer_proj_norm.weight", "per_layer_projection_norm"),
            ("blk.0.attn_norm.weight", "layers.0.input_norm"),
            (
                "blk.0.post_attention_norm.weight",
                "layers.0.post_attn_norm",
            ),
            ("blk.0.ffn_norm.weight", "layers.0.pre_ffn_norm"),
            ("blk.0.post_ffw_norm.weight", "layers.0.post_ffn_norm"),
            ("blk.3.post_ffw_norm_2.weight", "layers.3.post_ffn_norm_2"),
            ("blk.4.attn_q_norm.weight", "layers.4.self_attn.q_norm"),
            ("blk.4.attn_k.weight", "layers.4.self_attn.k_proj"),
            ("blk.4.layer_output_scale.weight", "layers.4.layer_scalar"),
            ("blk.4.inp_gate.weight", "layers.4.per_layer_input_gate"),
            ("blk.4.proj.weight", "layers.4.per_layer_projection"),
            (
                "blk.4.post_norm.weight",
                "layers.4.post_per_layer_input_norm",
            ),
        ];
        for (raw, canonical) in cases {
            assert_eq!(
                normalize_tensor_name_for(raw, "gemma4").unwrap(),
                canonical,
                "{raw}"
            );
        }
        // Other architectures keep their own naming.
        assert_eq!(
            normalize_tensor_name_for("blk.0.ffn_norm.weight", "qwen2").unwrap(),
            "layers.0.post_attn_norm"
        );
        // Packed tables, the router and fused experts take the names
        // `layered_tensors.rs` derives the requested tensors from.
        let packed = [
            ("per_layer_token_embd.weight", "packed.per_layer_token_embd"),
            ("per_layer_model_proj.weight", "packed.per_layer_model_proj"),
            (
                "blk.5.ffn_gate_up_exps.weight",
                "layers.5.packed.experts_gate_up",
            ),
            ("blk.5.ffn_gate_inp.weight", "layers.5.packed.router_proj"),
            ("blk.5.ffn_gate_inp.scale", "layers.5.packed.router_scale"),
            (
                "blk.5.ffn_down_exps.weight",
                "layers.5.moe.experts_down_proj",
            ),
            ("blk.5.ffn_down_exps.scale", "layers.5.moe.per_expert_scale"),
        ];
        for (raw, canonical) in packed {
            assert_eq!(
                normalize_tensor_name_for(raw, "gemma4").unwrap(),
                canonical,
                "{raw}"
            );
        }
        assert!(matches!(
            normalize_tensor_name_for("blk.5.attn_q.scale", "gemma4"),
            Err(ProductionIngestionError::MalformedMetadata { .. })
        ));
    }

    /// Every kind of tensor of the ISTA-DASLab Qwen3.8-Flash-Next export
    /// (read from its headers, blocks 0, 1 and 3) takes the name
    /// `loaders/huggingface` gives the same weight.
    #[test]
    fn qwen4exp_names_match_the_hugging_face_loaders() {
        for (raw, canonical) in [
            ("token_embd.weight", "token_embedding"),
            ("output.weight", "lm_head"),
            ("output_hc_down.weight", "final_hyper.down"),
            ("output_hc_up.weight", "final_hyper.up"),
            ("output_hc_norm.weight", "final_hyper.norm"),
            ("per_layer_token_embd.weight", QWEN4EXP_NGRAM_TABLE),
            ("blk.0.attn_gate.weight", "layers.0.linear_attn.in_z"),
            ("blk.0.attn_qkv.weight", "layers.0.linear_attn.in_qkv"),
            ("blk.0.ssm_alpha.weight", "layers.0.linear_attn.in_a"),
            ("blk.0.ssm_beta.weight", "layers.0.linear_attn.in_b"),
            ("blk.0.ssm_conv1d.weight", "layers.0.linear_attn.conv1d"),
            ("blk.0.ssm_a", "layers.0.linear_attn.a_log"),
            ("blk.0.ssm_dt.bias", "layers.0.linear_attn.dt_bias"),
            ("blk.0.ssm_norm.weight", "layers.0.linear_attn.norm"),
            ("blk.0.ssm_out.weight", "layers.0.linear_attn.out"),
            ("blk.0.hc_attn_down.weight", "layers.0.attn_hyper.down"),
            ("blk.0.hc_attn_up.weight", "layers.0.attn_hyper.up"),
            ("blk.0.hc_attn_inject.weight", "layers.0.attn_hyper.inject"),
            ("blk.0.hc_attn_norm.weight", "layers.0.attn_hyper.norm"),
            ("blk.0.hc_ffn_down.weight", "layers.0.mlp_hyper.down"),
            ("blk.0.hc_ffn_up.weight", "layers.0.mlp_hyper.up"),
            ("blk.0.hc_ffn_inject.weight", "layers.0.mlp_hyper.inject"),
            ("blk.0.hc_ffn_norm.weight", "layers.0.mlp_hyper.norm"),
            ("blk.0.ffn_gate_inp.weight", "layers.0.moe.router_proj"),
            (
                "blk.0.ffn_gate_exps.weight",
                "layers.0.moe.experts_gate_proj",
            ),
            ("blk.0.ffn_up_exps.weight", "layers.0.moe.experts_up_proj"),
            (
                "blk.0.ffn_down_exps.weight",
                "layers.0.moe.experts_down_proj",
            ),
            (
                "blk.0.ffn_gate_shexp.weight",
                "layers.0.moe.shared_gate_proj",
            ),
            ("blk.0.ffn_up_shexp.weight", "layers.0.moe.shared_up_proj"),
            (
                "blk.0.ffn_down_shexp.weight",
                "layers.0.moe.shared_down_proj",
            ),
            (
                "blk.0.ffn_gate_inp_shexp.weight",
                "layers.0.moe.shared_expert_gate",
            ),
            ("blk.1.ple_key.weight", "layers.1.ple.key"),
            ("blk.1.ple_value.weight", "layers.1.ple.value"),
            ("blk.1.ple_conv1d.weight", "layers.1.ple.conv1d"),
            ("blk.1.ple_norm_key.weight", "layers.1.ple.norm_key"),
            ("blk.1.ple_norm_query.weight", "layers.1.ple.norm_query"),
            ("blk.1.ple_norm_conv.weight", "layers.1.ple.norm_conv"),
            ("blk.3.attn_q.weight", "layers.3.self_attn.q_proj"),
            ("blk.3.attn_k.weight", "layers.3.self_attn.k_proj"),
            ("blk.3.attn_v.weight", "layers.3.self_attn.v_proj"),
            ("blk.3.attn_output.weight", "layers.3.self_attn.o_proj"),
            ("blk.3.attn_q_norm.weight", "layers.3.self_attn.q_norm"),
            ("blk.3.attn_k_norm.weight", "layers.3.self_attn.k_norm"),
            (
                "blk.3.indexer.q_proj.weight",
                "layers.3.self_attn.index_q_proj",
            ),
            (
                "blk.3.indexer.k_proj.weight",
                "layers.3.self_attn.index_k_proj",
            ),
            (
                "blk.3.indexer.q_norm.weight",
                "layers.3.self_attn.index_q_norm",
            ),
            (
                "blk.3.indexer.k_norm.weight",
                "layers.3.self_attn.index_k_norm",
            ),
        ] {
            assert_eq!(
                normalize_tensor_name_for(raw, "qwen4exp").unwrap(),
                canonical,
                "{raw}"
            );
        }
        for refused in [
            "blk.0.ssm_dt.weight",
            "blk.0.attn_q.bias",
            "blk.0.unknown.weight",
            "rope_freqs.weight",
            "blk.x.attn_q.weight",
        ] {
            assert!(
                normalize_tensor_name_for(refused, "qwen4exp").is_err(),
                "{refused}"
            );
        }
    }
}
