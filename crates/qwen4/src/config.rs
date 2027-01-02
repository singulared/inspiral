//! The configuration of the published model, from its `config.json`.
//!
//! The file describes the whole published model: the text model under `text_config`, and the vision tower and the
//! MTP layer, which the reference does not have and does not read. [`Config`] holds the values of the text model
//! that the reference uses: the ones that the shapes of the parameters do not give, and the sizes that
//! [`checkpoint`](crate::checkpoint) checks the shapes of a checkpoint against.
//!
//! Every value that the reference uses must be in the file, except four, which have the meaning that transformers
//! gives them when they are missing:
//!
//! - a missing or null `output_gate_type` is `silu`;
//! - a missing `partial_rotary_factor` is 1: every value of a head rotates;
//! - a missing `norm_topk_prob` is true;
//! - a missing `tie_word_embeddings` at the top of the file is false. transformers ties the output head to the
//!   embedding by this value only, and not by the one in `text_config`; so does the reference.
//!
//! A file without `quantization_config` describes a checkpoint in the layout of the published one, and one whose
//! `quantization_config` has the `quant_method` `exl3` describes a pack of ExLlamaV3 ([`Layout`]).
//!
//! Keys that the reference does not use are ignored. A value that the reference does not implement is refused, for
//! example an activation other than `silu`, biases in the attention, an indexer with more than one key head or a
//! number of values that rotate that is not whole and even. So are sizes that the parts would refuse when they are
//! built, for example more experts for each token than experts, so that a model read layer by layer does not stop
//! at its first layer of that kind.
//!
//! The rotary positions of the published model have three parts (`mrope_section`), for images and video. For a
//! token of text all three are its place in the sequence, so the rotation is the plain one of [`Rope`], and the
//! reference does not read them.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::gated_delta_net::{GatedDeltaNetConfig, OutputGate};
use crate::gated_residual::GatedResidualConfig;
use crate::ngram_embedding::NgramEmbeddingConfig;
use crate::rope::Rope;
use crate::sparse_attention::IndexerConfig;

/// The attention of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    /// Gated DeltaNet (`linear_attention`).
    GatedDeltaNet,
    /// The sparse attention with its indexer: `full_attention` in the published file, and `indexed_attention` in a
    /// file that transformers writes. transformers reads both as the same layer.
    Sparse,
}

/// What a layer has, from `layer_types` and `ple_layer_ids`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind {
    /// The attention.
    pub attention: AttentionKind,
    /// Whether the layer has an n-gram embedding.
    pub ngram: bool,
}

/// How a checkpoint stores the model, from `quantization_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// As the published checkpoint does, for a file without `quantization_config`.
    Published,
    /// As the packs of ExLlamaV3 do, for the `quant_method` `exl3`.
    Exl3,
}

/// The values of the text model's configuration that the reference uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub(crate) layout: Layout,
    pub(crate) hidden: usize,
    pub(crate) vocabulary: usize,
    pub(crate) layers: Vec<LayerKind>,
    pub(crate) branches: usize,
    pub(crate) rank: usize,
    pub(crate) norm_eps: f32,
    pub(crate) end_of_sequence: i64,
    pub(crate) tied_head: bool,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_intermediate: usize,
    pub(crate) shared_intermediate: usize,
    pub(crate) heads: usize,
    pub(crate) key_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rope_pairs: usize,
    pub(crate) rope_base: f32,
    pub(crate) linear_key_heads: usize,
    pub(crate) linear_value_heads: usize,
    pub(crate) linear_key_head_dim: usize,
    pub(crate) linear_value_head_dim: usize,
    pub(crate) linear_kernel: usize,
    pub(crate) output_gate: OutputGate,
    pub(crate) indexer_heads: usize,
    pub(crate) indexer_head_dim: usize,
    pub(crate) indexer_block: usize,
    pub(crate) indexer_budget: usize,
    pub(crate) ngram_embed_dim: usize,
    pub(crate) ngram_size: usize,
    pub(crate) ngram_heads: usize,
    pub(crate) ngram_parts: usize,
    pub(crate) ngram_kernel: usize,
}

/// The reason why a configuration was refused.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConfigError {
    /// The file could not be read.
    Io {
        /// The file.
        path: PathBuf,
        /// The error of the system.
        source: io::Error,
    },
    /// The text is not JSON, or a value that the reference uses is missing or has another JSON type.
    Json {
        /// What is wrong, as serde_json gives it.
        what: String,
    },
    /// A value is not valid, or the reference does not implement it.
    Value {
        /// The value's key, with `text_config.` before the keys of the text model.
        key: &'static str,
        /// What is wrong.
        what: String,
    },
}

impl Display for ConfigError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{} could not be read: {source}", path.display()),
            Self::Json { what } => write!(f, "the configuration is not one of Qwen4: {what}"),
            Self::Value { key, what } => write!(f, "`{key}` {what}"),
        }
    }
}

impl Error for ConfigError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// The file, as far as the reference reads it.
#[derive(Deserialize)]
struct File {
    model_type: String,
    text_config: Text,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    quantization_config: Option<Quantization>,
}

/// `quantization_config`.
#[derive(Deserialize)]
struct Quantization {
    quant_method: String,
}

/// `text_config`.
#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    ple_layer_ids: Vec<usize>,
    hc_count: usize,
    hc_lowrank: usize,
    rms_norm_eps: f64,
    eos_token_id: i64,
    hidden_act: String,
    attention_bias: bool,
    num_experts: usize,
    num_experts_per_tok: usize,
    #[serde(default)]
    norm_topk_prob: Option<bool>,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    rope_parameters: RopeParameters,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    #[serde(default)]
    output_gate_type: Option<String>,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_compress_ratio: usize,
    indexer_budget: usize,
    ple_embed_dim: usize,
    heads_per_ngram: usize,
    ngram_size: usize,
    split_ngram_parts: usize,
    ple_conv_kernel_size: usize,
}

/// `text_config.rope_parameters`.
#[derive(Deserialize)]
struct RopeParameters {
    rope_type: String,
    rope_theta: f64,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
}

fn invalid(key: &'static str, what: impl Into<String>) -> ConfigError {
    ConfigError::Value { key, what: what.into() }
}

/// Refuses `found` if it is not `expected`, a value that the reference implements only so.
fn only(key: &'static str, found: &str, expected: &str) -> Result<(), ConfigError> {
    if found == expected {
        Ok(())
    } else {
        Err(invalid(
            key,
            format!("is `{found}`, and the reference has only `{expected}`"),
        ))
    }
}

impl Config {
    /// Reads `config.json` from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] if the file cannot be read, and otherwise the errors of [`Config::from_json`].
    pub fn read(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::from_json(&text)
    }

    /// Reads the text of `config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Json`] if the text is not JSON or a value is missing or has another JSON type, and
    /// [`ConfigError::Value`] if a value is not valid or the reference does not implement it.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let file: File = serde_json::from_str(text).map_err(|error| ConfigError::Json {
            what: error.to_string(),
        })?;
        only("model_type", &file.model_type, "qwen4_moe")?;
        let layout = match &file.quantization_config {
            None => Layout::Published,
            Some(quantization) => {
                only("quantization_config.quant_method", &quantization.quant_method, "exl3")?;
                Layout::Exl3
            }
        };
        let text = file.text_config;
        only("text_config.model_type", &text.model_type, "qwen4_moe_text")?;
        only("text_config.hidden_act", &text.hidden_act, "silu")?;
        only(
            "text_config.rope_parameters.rope_type",
            &text.rope_parameters.rope_type,
            "default",
        )?;
        if text.attention_bias {
            return Err(invalid(
                "text_config.attention_bias",
                "is true, and the reference has no biases",
            ));
        }
        if text.indexer_kv_heads != 1 {
            return Err(invalid(
                "text_config.indexer_kv_heads",
                format!(
                    "is {}, and the reference's indexer has one key head",
                    text.indexer_kv_heads
                ),
            ));
        }
        if text.norm_topk_prob == Some(false) {
            return Err(invalid(
                "text_config.norm_topk_prob",
                "is false, and the reference has only true: the weights of a token's experts sum to 1",
            ));
        }

        let sizes = [
            ("text_config.hidden_size", text.hidden_size),
            ("text_config.vocab_size", text.vocab_size),
            ("text_config.hc_count", text.hc_count),
            ("text_config.hc_lowrank", text.hc_lowrank),
            ("text_config.num_experts", text.num_experts),
            ("text_config.num_experts_per_tok", text.num_experts_per_tok),
            ("text_config.moe_intermediate_size", text.moe_intermediate_size),
            (
                "text_config.shared_expert_intermediate_size",
                text.shared_expert_intermediate_size,
            ),
            ("text_config.num_attention_heads", text.num_attention_heads),
            ("text_config.num_key_value_heads", text.num_key_value_heads),
            ("text_config.head_dim", text.head_dim),
            ("text_config.linear_num_key_heads", text.linear_num_key_heads),
            ("text_config.linear_num_value_heads", text.linear_num_value_heads),
            ("text_config.linear_key_head_dim", text.linear_key_head_dim),
            ("text_config.linear_value_head_dim", text.linear_value_head_dim),
            ("text_config.linear_conv_kernel_dim", text.linear_conv_kernel_dim),
            ("text_config.indexer_n_heads", text.indexer_n_heads),
            ("text_config.indexer_head_dim", text.indexer_head_dim),
            ("text_config.indexer_compress_ratio", text.indexer_compress_ratio),
            ("text_config.indexer_budget", text.indexer_budget),
            ("text_config.ple_embed_dim", text.ple_embed_dim),
            ("text_config.heads_per_ngram", text.heads_per_ngram),
            ("text_config.split_ngram_parts", text.split_ngram_parts),
            ("text_config.ple_conv_kernel_size", text.ple_conv_kernel_size),
        ];
        if let Some((key, _)) = sizes.iter().find(|(_, size)| *size == 0) {
            return Err(invalid(key, "is 0"));
        }
        if text.num_experts_per_tok > text.num_experts {
            return Err(invalid(
                "text_config.num_experts_per_tok",
                format!(
                    "is {}, and there are {} experts",
                    text.num_experts_per_tok, text.num_experts
                ),
            ));
        }
        let multiples = [
            (
                "text_config.num_attention_heads",
                text.num_attention_heads,
                "num_key_value_heads",
                text.num_key_value_heads,
            ),
            (
                "text_config.linear_num_value_heads",
                text.linear_num_value_heads,
                "linear_num_key_heads",
                text.linear_num_key_heads,
            ),
            (
                "text_config.indexer_budget",
                text.indexer_budget,
                "indexer_compress_ratio",
                text.indexer_compress_ratio,
            ),
        ];
        for (key, size, of_key, of) in multiples {
            if !size.is_multiple_of(of) {
                return Err(invalid(
                    key,
                    format!("is {size}, and it must be a multiple of `{of_key}` ({of})"),
                ));
            }
        }

        let norm_eps = text.rms_norm_eps as f32;
        if !(norm_eps.is_finite() && norm_eps > 0.0) {
            return Err(invalid(
                "text_config.rms_norm_eps",
                format!("is {}, and it must be finite and above 0 as an f32", text.rms_norm_eps),
            ));
        }
        let rope_base = text.rope_parameters.rope_theta as f32;
        if !(rope_base.is_finite() && rope_base > 0.0) {
            return Err(invalid(
                "text_config.rope_parameters.rope_theta",
                format!(
                    "is {}, and it must be finite and above 0 as an f32",
                    text.rope_parameters.rope_theta
                ),
            ));
        }
        let rope_pairs = rope_pairs(&text)?;
        if 2 * rope_pairs > text.indexer_head_dim {
            return Err(invalid(
                "text_config.indexer_head_dim",
                format!(
                    "is {}, and {} values of a head rotate, in the indexer too",
                    text.indexer_head_dim,
                    2 * rope_pairs
                ),
            ));
        }
        let output_gate = match text.output_gate_type.as_deref() {
            None | Some("silu") => OutputGate::Silu,
            Some("sigmoid") => OutputGate::Sigmoid,
            Some(other) => {
                return Err(invalid(
                    "text_config.output_gate_type",
                    format!("is `{other}`, and the reference has `silu` and `sigmoid`"),
                ));
            }
        };

        if text.ngram_size < 2 {
            return Err(invalid(
                "text_config.ngram_size",
                format!("is {}, and an n-gram has at least 2 tokens", text.ngram_size),
            ));
        }
        let ngram_heads = (text.ngram_size - 1)
            .checked_mul(text.heads_per_ngram)
            .filter(|heads| text.ple_embed_dim.is_multiple_of(*heads))
            .ok_or_else(|| {
                invalid(
                    "text_config.ple_embed_dim",
                    format!(
                        "is {}, and it must be a multiple of the {} heads ({} sizes of n-grams times \
                         `heads_per_ngram`)",
                        text.ple_embed_dim,
                        (text.ngram_size - 1).saturating_mul(text.heads_per_ngram),
                        text.ngram_size - 1
                    ),
                )
            })?;

        let layers = layers(&text)?;
        Ok(Self {
            layout,
            hidden: text.hidden_size,
            vocabulary: text.vocab_size,
            layers,
            branches: text.hc_count,
            rank: text.hc_lowrank,
            norm_eps,
            end_of_sequence: text.eos_token_id,
            tied_head: file.tie_word_embeddings.unwrap_or(false),
            experts: text.num_experts,
            top_k: text.num_experts_per_tok,
            expert_intermediate: text.moe_intermediate_size,
            shared_intermediate: text.shared_expert_intermediate_size,
            heads: text.num_attention_heads,
            key_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            rope_pairs,
            rope_base,
            linear_key_heads: text.linear_num_key_heads,
            linear_value_heads: text.linear_num_value_heads,
            linear_key_head_dim: text.linear_key_head_dim,
            linear_value_head_dim: text.linear_value_head_dim,
            linear_kernel: text.linear_conv_kernel_dim,
            output_gate,
            indexer_heads: text.indexer_n_heads,
            indexer_head_dim: text.indexer_head_dim,
            indexer_block: text.indexer_compress_ratio,
            indexer_budget: text.indexer_budget,
            ngram_embed_dim: text.ple_embed_dim,
            ngram_size: text.ngram_size,
            ngram_heads,
            ngram_parts: text.split_ngram_parts,
            ngram_kernel: text.ple_conv_kernel_size,
        })
    }

    /// The hidden size (`hidden_size`).
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The number of tokens of the vocabulary (`vocab_size`).
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// How the checkpoint stores the model.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The layers, in their order.
    pub fn layers(&self) -> &[LayerKind] {
        &self.layers
    }

    /// Whether the output head is the matrix of the embedding: `tie_word_embeddings` at the top of the file.
    pub fn tied_head(&self) -> bool {
        self.tied_head
    }

    /// The end-of-sequence token (`eos_token_id`), which the n-gram hash takes as its padding token.
    pub fn end_of_sequence(&self) -> i64 {
        self.end_of_sequence
    }

    /// The number of experts of a layer (`num_experts`).
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// The number of experts that each token chooses (`num_experts_per_tok`).
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// The largest size of an n-gram of the n-gram embedding (`ngram_size`).
    pub fn ngram_size(&self) -> usize {
        self.ngram_size
    }

    /// The epsilon of the normalisations (`rms_norm_eps`), which the sparse attention takes on its own.
    pub fn norm_eps(&self) -> f32 {
        self.norm_eps
    }

    /// The rotation of the sparse attention and of its indexer. Its pairs are half of `head_dim` times
    /// `partial_rotary_factor`, for the indexer too; its base is `rope_theta`.
    pub fn rope(&self) -> Rope {
        Rope::new(self.rope_pairs, self.rope_base)
    }

    /// The configuration of the gated residuals and of the mixer after the last layer.
    pub fn gated_residual(&self) -> GatedResidualConfig {
        GatedResidualConfig {
            branches: self.branches,
            norm_eps: self.norm_eps,
        }
    }

    /// The configuration of Gated DeltaNet.
    pub fn gated_delta_net(&self) -> GatedDeltaNetConfig {
        GatedDeltaNetConfig {
            key_heads: self.linear_key_heads,
            norm_eps: self.norm_eps,
            output_gate: self.output_gate,
        }
    }

    /// The configuration of the indexer of the sparse attention.
    pub fn indexer(&self) -> IndexerConfig {
        IndexerConfig {
            block: self.indexer_block,
            budget: self.indexer_budget,
            norm_eps: self.norm_eps,
        }
    }

    /// The configuration of the n-gram embedding.
    pub fn ngram_embedding(&self) -> NgramEmbeddingConfig {
        NgramEmbeddingConfig {
            branches: self.branches,
            norm_eps: self.norm_eps,
        }
    }
}

/// Half of the number of values of a head that rotate.
fn rope_pairs(text: &Text) -> Result<usize, ConfigError> {
    let inner = text.rope_parameters.partial_rotary_factor;
    if let (Some(outer), Some(inner)) = (text.partial_rotary_factor, inner)
        && outer != inner
    {
        return Err(invalid(
            "text_config.partial_rotary_factor",
            format!("is {outer}, and `text_config.rope_parameters.partial_rotary_factor` is {inner}"),
        ));
    }
    // The key of the value that gives the factor, which an error names.
    let (key, factor) = match (inner, text.partial_rotary_factor) {
        (Some(factor), _) => ("text_config.rope_parameters.partial_rotary_factor", factor),
        (None, Some(factor)) => ("text_config.partial_rotary_factor", factor),
        (None, None) => ("text_config.head_dim", 1.0),
    };
    let dims = text.head_dim as f64 * factor;
    if dims.fract() == 0.0 && dims >= 2.0 && dims <= text.head_dim as f64 && (dims as usize).is_multiple_of(2) {
        return Ok(dims as usize / 2);
    }
    let what = if inner.or(text.partial_rotary_factor).is_some() {
        format!(
            "is {factor}, so {dims} of the {} values of a head would rotate",
            text.head_dim
        )
    } else {
        format!(
            "is {} with no `partial_rotary_factor`, so all {dims} values of a head would rotate",
            text.head_dim
        )
    };
    Err(invalid(
        key,
        format!("{what}, and the reference rotates a whole and even number of them, at least 2"),
    ))
}

/// The layers from `layer_types` and `ple_layer_ids`, which counts the layers from 1.
fn layers(text: &Text) -> Result<Vec<LayerKind>, ConfigError> {
    if text.layer_types.len() != text.num_hidden_layers {
        return Err(invalid(
            "text_config.layer_types",
            format!(
                "has {} entries, and `num_hidden_layers` is {}",
                text.layer_types.len(),
                text.num_hidden_layers
            ),
        ));
    }
    let mut layers = text
        .layer_types
        .iter()
        .map(|kind| {
            let attention = match kind.as_str() {
                "linear_attention" => AttentionKind::GatedDeltaNet,
                "full_attention" | "indexed_attention" => AttentionKind::Sparse,
                other => {
                    return Err(invalid(
                        "text_config.layer_types",
                        format!(
                            "has `{other}`, and the reference has `linear_attention`, and `full_attention` or \
                             `indexed_attention` for the sparse attention"
                        ),
                    ));
                }
            };
            Ok(LayerKind {
                attention,
                ngram: false,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    for &id in &text.ple_layer_ids {
        let layer = id
            .checked_sub(1)
            .and_then(|index| layers.get_mut(index))
            .ok_or_else(|| {
                invalid(
                    "text_config.ple_layer_ids",
                    format!("has {id}, and it counts the {} layers from 1", text.num_hidden_layers),
                )
            })?;
        if layer.ngram {
            return Err(invalid("text_config.ple_layer_ids", format!("has {id} twice")));
        }
        layer.ngram = true;
    }
    Ok(layers)
}
