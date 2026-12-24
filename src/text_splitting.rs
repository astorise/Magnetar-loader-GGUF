//! How a byte-level BPE GGUF splits text before its merges run.
//!
//! The file names the rule in `tokenizer.ggml.pre` and leaves its pattern to
//! the reader (llama.cpp keeps a table of them). The merges were learned on
//! pieces cut by that rule, so cutting text any other way gives the model
//! tokens it was not trained on: a full stop and the newline after it are one
//! Qwen2 token and two under GPT-2's pattern. Each rule here is the one of an
//! upstream `tokenizer.json` published with a checkpoint of that name.

use magnetar_format_gguf::GgufMetadataValue;
use magnetar_runtime::production_model_ingestion::ProductionIngestionError;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// `QWEN2` with combining marks kept with their letters.
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// `QWEN2` with numbers cut by three digits.
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Applied one after the other, each to the pieces the one before left.
const DEEPSEEK_LLM: &[&str] = &[
    "[\r\n]",
    "\\s?[A-Za-z\u{b5}\u{c0}-\u{d6}\u{d8}-\u{f6}\u{f8}-\u{1ba}\u{1bc}-\u{1bf}\u{1c4}-\u{293}\u{295}-\u{2af}\u{370}-\u{373}\u{376}\u{377}\u{37b}-\u{37d}\u{37f}\u{386}\u{388}-\u{38a}\u{38c}\u{38e}-\u{3a1}\u{3a3}-\u{3f5}\u{3f7}-\u{481}\u{48a}-\u{52f}\u{531}-\u{556}\u{10a0}-\u{10c5}\u{13a0}-\u{13f5}\u{13f8}-\u{13fd}\u{1c90}-\u{1cba}\u{1cbd}-\u{1cbf}\u{1d00}-\u{1d2b}\u{1d6b}-\u{1d77}\u{1d79}-\u{1d9a}\u{1e00}-\u{1f15}\u{1f18}-\u{1f1d}\u{1f20}-\u{1f45}\u{1f48}-\u{1f4d}\u{1f50}-\u{1f57}\u{1f59}\u{1f5b}\u{1f5d}\u{1f5f}-\u{1f7d}\u{1f80}-\u{1fb4}\u{1fb6}-\u{1fbc}\u{1fbe}\u{1fc2}-\u{1fc4}\u{1fc6}-\u{1fcc}\u{1fd0}-\u{1fd3}\u{1fd6}-\u{1fdb}\u{1fe0}-\u{1fec}\u{1ff2}-\u{1ff4}\u{1ff6}-\u{1ffc}\u{2102}\u{2107}\u{210a}-\u{2113}\u{2115}\u{2119}-\u{211d}\u{2124}\u{2126}\u{2128}\u{212a}-\u{212d}\u{212f}-\u{2134}\u{2139}\u{213c}-\u{213f}\u{2145}-\u{2149}\u{214e}\u{2183}\u{2184}\u{2c00}-\u{2c7b}\u{2c7e}-\u{2ce4}\u{2ceb}-\u{2cee}\u{2cf2}\u{2cf3}\u{a640}-\u{a66d}\u{a680}-\u{a69b}\u{a722}-\u{a76f}\u{a771}-\u{a787}\u{a78b}-\u{a78e}\u{ab70}-\u{abbf}\u{fb00}-\u{fb06}\u{fb13}-\u{fb17}\u{ff21}-\u{ff3a}\u{ff41}-\u{ff5a}\u{10400}-\u{1044f}\u{104b0}-\u{104d3}\u{104d8}-\u{104fb}\u{10c80}-\u{10cb2}\u{10cc0}-\u{10cf2}\u{118a0}-\u{118df}\u{1e900}-\u{1e943}]+",
    "\\s?[!-/:-~\u{ff01}-\u{ff0f}\u{ff1a}-\u{ff5e}\u{2018}-\u{201f}\u{3000}-\u{3002}]+",
    r"\s+$",
    "[\u{4e00}-\u{9fa5}\u{800}-\u{4e00}\u{ac00}-\u{d7ff}]+",
];

const DEEPSEEK_CODER: &[&str] = &[
    "[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    "[\u{4e00}-\u{9fa5}\u{800}-\u{4e00}\u{ac00}-\u{d7ff}]+",
];

const DEEPSEEK_V3: &[&str] = &[
    r"\p{N}{1,3}",
    "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// How text reaches the merges of a byte-level BPE.
pub(crate) struct TextSplitting {
    pub(crate) normalizer: Value,
    pub(crate) pre_tokenizer: Value,
    /// A piece that is itself in the vocabulary is that token, whatever the
    /// merges would give.
    pub(crate) ignore_merges: bool,
}

impl TextSplitting {
    /// The rule `metadata` names in `tokenizer.ggml.pre`. A file that names
    /// none (it predates the key) or `default` is split by GPT-2's pattern;
    /// a name this table does not hold is refused, since any other rule would
    /// give its model the wrong tokens without a word.
    pub(crate) fn from_metadata(
        metadata: &BTreeMap<String, GgufMetadataValue>,
    ) -> Result<Self, ProductionIngestionError> {
        let name = match metadata.get("tokenizer.ggml.pre") {
            None => "default",
            Some(GgufMetadataValue::String(name)) => name.as_str(),
            Some(_) => {
                return Err(ProductionIngestionError::MalformedMetadata {
                    reason: "GGUF tokenizer.ggml.pre is not a string".into(),
                });
            }
        };
        let digits = json!({ "type": "Digits", "individual_digits": true });
        let nfc = json!({ "type": "NFC" });
        Ok(match name {
            "default" | "gpt-2" => Self::new(Vec::new(), true),
            "smollm" => Self::new(vec![digits], true),
            "qwen2" | "deepseek-r1-qwen" => Self {
                normalizer: nfc,
                ..Self::new(splits(&[QWEN2]), false)
            },
            "qwen35" => Self {
                normalizer: nfc,
                ..Self::new(splits(&[QWEN35]), false)
            },
            "llama-bpe" | "llama3" | "llama-v3" => Self {
                ignore_merges: true,
                ..Self::new(splits(&[LLAMA3]), false)
            },
            "tekken" => Self {
                ignore_merges: true,
                ..Self::new(splits(&[TEKKEN]), false)
            },
            "deepseek-llm" => Self::new([splits(DEEPSEEK_LLM), vec![digits]].concat(), false),
            "deepseek-coder" => Self::new([splits(DEEPSEEK_CODER), vec![digits]].concat(), false),
            "deepseek-v3" => Self::new(splits(DEEPSEEK_V3), false),
            other => {
                return Err(ProductionIngestionError::UnsupportedFormat {
                    reason: format!(
                        "GGUF tokenizer.ggml.pre is '{other}', a way of splitting text this \
                         loader does not know; its model would be given the wrong tokens"
                    ),
                });
            }
        })
    }

    /// `steps`, then the bytes' own characters, after GPT-2's pattern when
    /// `gpt2_pattern`.
    fn new(mut steps: Vec<Value>, gpt2_pattern: bool) -> Self {
        steps.push(json!({
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": gpt2_pattern,
        }));
        Self {
            normalizer: Value::Null,
            pre_tokenizer: json!({ "type": "Sequence", "pretokenizers": steps }),
            ignore_merges: false,
        }
    }
}

/// A cut around every match of each pattern.
fn splits(patterns: &[&str]) -> Vec<Value> {
    patterns
        .iter()
        .map(|pattern| {
            json!({
                "type": "Split",
                "pattern": { "Regex": pattern },
                "behavior": "Isolated",
                "invert": false,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::GgufTokenizer;
    use magnetar_runtime::tokenizer::{DecodeInput, EncodeInput, Tokenizer};

    fn strings(values: &[String]) -> GgufMetadataValue {
        GgufMetadataValue::Array(
            values
                .iter()
                .map(|value| GgufMetadataValue::String(value.clone()))
                .collect(),
        )
    }

    /// The characters a byte-level vocabulary writes `text`'s bytes with.
    fn byte_characters(text: &str) -> Vec<char> {
        text.bytes()
            .map(|byte| match byte {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(byte),
                0..=b' ' => char::from_u32(0x100 + u32::from(byte)).unwrap(),
                0x7f..=0xa0 => char::from_u32(0x121 + u32::from(byte) - 0x7f).unwrap(),
                0xad => '\u{143}',
            })
            .collect()
    }

    /// A tokenizer whose merges build `joined`, byte after byte.
    fn metadata(
        pre: Option<&str>,
        joined: &str,
        rest: &str,
    ) -> (BTreeMap<String, GgufMetadataValue>, u32) {
        let bytes = byte_characters(joined);
        let mut tokens: Vec<String> = Vec::new();
        for character in bytes.iter().copied().chain(byte_characters(rest)) {
            if !tokens.contains(&character.to_string()) {
                tokens.push(character.to_string());
            }
        }
        let mut merges = Vec::new();
        let mut prefix = bytes[0].to_string();
        for character in &bytes[1..] {
            merges.push(format!("{prefix} {character}"));
            prefix.push(*character);
            tokens.push(prefix.clone());
        }
        let whole = tokens.len() as u32 - 1;
        let mut metadata = BTreeMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                GgufMetadataValue::String("gpt2".into()),
            ),
            ("tokenizer.ggml.tokens".to_string(), strings(&tokens)),
            ("tokenizer.ggml.merges".to_string(), strings(&merges)),
        ]);
        if let Some(pre) = pre {
            metadata.insert(
                "tokenizer.ggml.pre".into(),
                GgufMetadataValue::String(pre.into()),
            );
        }
        (metadata, whole)
    }

    /// Whether the rule `pre` leaves `text` in one piece when `rest` follows.
    fn keeps(pre: Option<&str>, text: &str, rest: &str) -> bool {
        let (metadata, whole) = metadata(pre, text, rest);
        let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "splitting", None).unwrap();
        let encoded = tokenizer
            .encode(EncodeInput::new(format!("{text}{rest}")))
            .unwrap();
        encoded.token_ids[0] == whole
    }

    /// Each rule keeps together what the pre-tokenizer of the upstream
    /// `tokenizer.json` keeps together (`pre_tokenize_str` of the Python
    /// `tokenizers` 0.23.3): a mark and the newline after it, a contraction
    /// in capitals, digits, a letter and its combining mark, two scripts.
    #[test]
    fn each_rule_cuts_text_where_the_upstream_tokenizer_does() {
        let cases = [
            (".\n", ""),
            ("\n\n", "b"),
            ("12", ""),
            ("'M", ""),
            ("x\u{301}", ""),
            (".a", ""),
            ("aB", ""),
            ("\u{6771}a", ""),
            ("\u{939}\u{302a}", ""),
        ];
        for (pre, kept) in [
            (None, "..J...JJ."),
            (Some("default"), "..J...JJ."),
            (Some("gpt-2"), "..J...JJ."),
            (Some("smollm"), "......JJ."),
            (Some("qwen2"), "JJ.J.JJJ."),
            (Some("deepseek-r1-qwen"), "JJ.J.JJJ."),
            (Some("qwen35"), "JJ.JJJJJJ"),
            (Some("llama-bpe"), "JJJJ.JJJ."),
            (Some("llama3"), "JJJJ.JJJ."),
            (Some("llama-v3"), "JJJJ.JJJ."),
            (Some("tekken"), "JJ.JJJ.JJ"),
            (Some("deepseek-llm"), "......J.J"),
            (Some("deepseek-coder"), "......J.."),
            (Some("deepseek-v3"), "JJJJJJJ.J"),
        ] {
            let actual: String = cases
                .iter()
                .map(|(text, rest)| if keeps(pre, text, rest) { 'J' } else { '.' })
                .collect();
            assert_eq!(actual, kept, "{pre:?} over {cases:?}");
        }
    }

    /// Qwen's upstream tokenizers compose a letter and its accent first; the
    /// others leave the text as it is.
    #[test]
    fn qwen_text_is_composed() {
        for (pre, composed) in [("qwen2", true), ("qwen35", true), ("llama-bpe", false)] {
            let (metadata, whole) = metadata(Some(pre), "\u{e9}", "e\u{301}");
            let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "composed", None).unwrap();
            let encoded = tokenizer.encode(EncodeInput::new("e\u{301}")).unwrap();
            assert_eq!(encoded.token_ids == [whole], composed, "{pre}");
        }
    }

    /// Llama 3 and Tekken take a piece of the vocabulary as it is, even one
    /// no merge builds.
    #[test]
    fn a_whole_piece_needs_no_merge_where_upstream_ignores_them() {
        for (pre, taken) in [("llama-bpe", true), ("tekken", true), ("qwen2", false)] {
            let (mut metadata, whole) = metadata(Some(pre), "ab", "");
            metadata.insert("tokenizer.ggml.merges".into(), strings(&[]));
            let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "whole", None).unwrap();
            let encoded = tokenizer.encode(EncodeInput::new("ab")).unwrap();
            assert_eq!(encoded.token_ids == [whole], taken, "{pre}");
        }
    }

    #[test]
    fn an_unknown_rule_is_refused_by_name() {
        let (mut metadata, _) = metadata(Some("kimi-k2"), "ab", "");
        let refusal = |metadata: &BTreeMap<String, GgufMetadataValue>| {
            GgufTokenizer::from_gguf_metadata(metadata, "unknown", None)
                .err()
                .expect("refused")
        };
        assert!(matches!(
            refusal(&metadata),
            ProductionIngestionError::UnsupportedFormat { reason } if reason.contains("'kimi-k2'")
        ));
        metadata.insert("tokenizer.ggml.pre".into(), GgufMetadataValue::UInt32(2));
        assert!(matches!(
            refusal(&metadata),
            ProductionIngestionError::MalformedMetadata { reason }
                if reason.contains("tokenizer.ggml.pre")
        ));
    }

    /// `<think>` is one token in a prompt, and text the model wrote when it
    /// is decoded; a control token is skipped there.
    #[test]
    fn a_user_defined_token_is_matched_whole_and_decoded() {
        let (mut metadata, _) = metadata(Some("qwen2"), "ab", "<think>|");
        let Some(GgufMetadataValue::Array(tokens)) = metadata.get_mut("tokenizer.ggml.tokens")
        else {
            unreachable!()
        };
        let mut types = vec![GgufMetadataValue::Int32(1); tokens.len()];
        let think = tokens.len() as u32;
        tokens.push(GgufMetadataValue::String("<think>".into()));
        tokens.push(GgufMetadataValue::String("<|end|>".into()));
        types.push(GgufMetadataValue::Int32(4));
        types.push(GgufMetadataValue::Int32(3));
        metadata.insert(
            "tokenizer.ggml.token_type".into(),
            GgufMetadataValue::Array(types),
        );
        let tokenizer = GgufTokenizer::from_gguf_metadata(&metadata, "think", None).unwrap();
        let encoded = tokenizer
            .encode(EncodeInput::new("ab<think>ab<|end|>"))
            .unwrap();
        let ab = encoded.token_ids[0];
        assert_eq!(encoded.token_ids, [ab, think, ab, think + 1]);
        let decoded = tokenizer
            .decode(DecodeInput {
                token_ids: encoded.token_ids,
                skip_special_tokens: true,
                clean_up_tokenization_spaces: false,
                streaming_state: None,
            })
            .unwrap();
        assert_eq!(decoded.text, "ab<think>ab");
    }
}
