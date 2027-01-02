//! The tensors of a checkpoint of the published model, and the parts of the reference that they belong to.
//!
//! The published checkpoint holds the whole model: the text model under `model.language_model.`, with its output
//! head `lm_head.weight`, the vision tower under `model.visual.` and the MTP layer under `mtp.`. The reference
//! reads the text model only. [`check`] compares the names, types and shapes of a checkpoint's tensors with the
//! ones that a [`Config`] gives, before anything is read: each tensor of the text model must be there, and no other
//! tensor may be there, except under the two prefixes that the reference skips.
//!
//! The names after the prefix are the ones that the documentation of each part gives, for example
//! `layers.3.self_attn.q_proj.weight`, with two exceptions:
//!
//! - The experts of a layer are two tensors, `mlp.experts.gate_up_proj` of shape `[experts, 2 * intermediate,
//!   hidden]` and `mlp.experts.down_proj`, as the model holds them. transformers' `save_pretrained` writes each
//!   expert's matrices apart (`mlp.experts.N.gate_proj.weight` and so on); the reference does not read that layout.
//! - The n-gram table of a layer is in parts, `ple.ple_embedding.ngram_embedding.shard_N.weight` for `N` from 0 to
//!   `split_ngram_parts - 1`, all of one shape except the last, which may have fewer rows. Joined in the order of
//!   `N`, they are the table: with `rows` rows in the first part, part `N` holds the rows from `N * rows`.
//!   transformers' `save_pretrained` splits a table so, in parts of its rows divided by the number of parts,
//!   rounded up. The published table divides exactly.
//!
//! Floating-point tensors may be BF16, F16 or F32, the types that the loader converts; the published ones are BF16.
//! The three tensors of the n-gram hash are I64.
//!
//! # Packs of ExLlamaV3
//!
//! A configuration with the [`Layout::Exl3`] describes a pack in the EXL3 format, which `inspiral_exl3` decodes. Its
//! tensors differ from the published ones so:
//!
//! - A matrix `NAME.weight` can be quantized. Then `NAME.trellis`, `NAME.suh`, `NAME.svh` and `NAME.mul1` are in its
//!   place. The last one has no use but to say which codebook the matrix has, and a matrix with another codebook is
//!   refused. The published packs quantize the output head and the matrices of the experts, of the shared expert and
//!   of both kinds of attention, but for the two small ones of Gated DeltaNet (`in_proj_a` and `in_proj_b`). The sizes
//!   of a quantized matrix must be multiples of 128, as all of these are.
//! - The embedding can be quantized too, as `embed_tokens.trellis` and `embed_tokens.signs`.
//! - Each expert has its matrices apart: `mlp.experts.N.gate_proj`, `up_proj` and `down_proj`.
//! - The shape of its `trellis` gives the number of bits of each quantized matrix. So the experts of one layer can have
//!   different numbers of bits, and so can the matrices of one expert. `inspiral-mix` writes a pack of such experts.
//! - The parts of an n-gram table are quantized, `ngram_embedding.shard_N.trellis`, and the bias of each head is in
//!   `ngram_embedding.head_bias`. The tensors of the hash are beside them: `ngram_embedding.layer_multipliers`,
//!   `head_vocab_sizes` and `head_offsets`.
//! - The tensors under `ngram_embedding.` are in a file of their own, `ngram_embedding.safetensors`, which the index
//!   does not name.
//!
//! # Reading the model
//!
//! [`CheckpointSource`] opens a model in a directory as the published one is, checks it, and gives its parts to
//! [`crate::model::logits_at`] one layer at a time. The embedding, the output head and each n-gram table are
//! [`CheckpointRows`]: matrices of which a pass reads only the rows that it needs. The values are converted to `f32`
//! as they are read, and the quantized ones are decoded, so the results are those of the same model in memory.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::path::Path;
use std::sync::Arc;

use inspiral_exl3::{BLOCK, Embedding, Exl3Error, GROUP, Rate, Rings};
use inspiral_loader::{Backend, Checkpoint, Dtype, LoaderError, Pending, Span, SpanBytes, Tensor, f32s, i64s};
use ndarray::{Array, Array1, Array2, Array3, ArrayD, Axis, Dimension, Ix1, IxDyn};

use crate::config::{AttentionKind, Config, ConfigError, Layout};
use crate::gated_delta_net::{GatedDeltaNet, GatedDeltaNetWeights};
use crate::gated_residual::{GatedResidual, Mixer, MixerWeights};
use crate::model::{Attention, Layer, LayerSource, ModelError};
use crate::moe::{Moe, MoeWeights};
use crate::ngram_embedding::{NgramEmbedding, NgramHash, NgramHashWeights, NgramLayerWeights};
use crate::parallel::in_parallel;
use crate::quantized::{NgramRows, QuantizedLinear, RowCodec};
use crate::rows::Rows;
use crate::shape::{Expected, fits};
use crate::sparse_attention::{Indexer, IndexerWeights, SparseAttention, SparseAttentionWeights};

/// The prefix of the text model's tensors.
pub const TEXT: &str = "model.language_model.";

/// The name of the output head.
pub const HEAD: &str = "lm_head.weight";

/// The prefixes of the tensors that the reference does not read: the vision tower and the MTP layer.
pub const SKIPPED: [&str; 2] = ["model.visual.", "mtp."];

/// The reason why [`check`] refused a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckpointError {
    /// A tensor of the text model is not in the checkpoint.
    Missing {
        /// The tensor.
        name: String,
    },
    /// A tensor is not one of the text model, and its name does not start with a prefix of [`SKIPPED`].
    Unexpected {
        /// The tensor.
        name: String,
    },
    /// A tensor has a type that the reference does not read for it.
    Dtype {
        /// The tensor.
        name: String,
        /// Its type.
        dtype: Dtype,
        /// The types that the reference reads for it.
        expected: &'static str,
    },
    /// A tensor does not have the shape that the configuration gives.
    Shape {
        /// The tensor.
        name: String,
        /// Its shape.
        shape: Vec<usize>,
        /// The shape that the configuration gives. `None` is a size that the configuration does not give: the
        /// number of rows of an n-gram table's first part. For the last part, the number of rows is the most that
        /// it may have.
        expected: Vec<Option<usize>>,
    },
    /// The first part of an n-gram table has no rows, so the table has none.
    NoRows {
        /// The tensor.
        name: String,
    },
    /// A quantized matrix does not have the codebook `mul1`, the only one that the reference decodes: the tensor
    /// `mul1` is not beside its `trellis`.
    Codebook {
        /// The `trellis` of the matrix.
        name: String,
    },
    /// A matrix is quantized whose sizes are not multiples of 128. ExLlamaV3 extends such a matrix with zeros, and the
    /// reference does not read that.
    Extended {
        /// The `trellis` of the matrix.
        name: String,
        /// The shape of the matrix that the configuration gives.
        shape: [usize; 2],
    },
    /// The sizes of a quantized tensor are not those of the EXL3 format.
    Exl3 {
        /// The tensor.
        name: String,
        /// What is wrong.
        source: Exl3Error,
    },
}

impl Display for CheckpointError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { name } => write!(f, "the checkpoint has no tensor `{name}`"),
            Self::Unexpected { name } => write!(f, "the tensor `{name}` is not one of the model"),
            Self::Dtype { name, dtype, expected } => {
                write!(f, "the tensor `{name}` has the type {dtype:?}, expected {expected}")
            }
            Self::Shape { name, shape, expected } => write!(
                f,
                "the tensor `{name}` has the shape {shape:?}, expected {}",
                Expected(expected)
            ),
            Self::NoRows { name } => write!(f, "the tensor `{name}`, the first part of an n-gram table, has no rows"),
            Self::Codebook { name } => write!(
                f,
                "the tensor `{name}` has no tensor `mul1` beside it, and the reference decodes only that codebook"
            ),
            Self::Extended { name, shape } => write!(
                f,
                "the tensor `{name}` is in the place of a matrix of shape {shape:?}, and the reference reads a \
                 quantized matrix only if its sizes are multiples of {BLOCK}"
            ),
            Self::Exl3 { name, source } => write!(f, "the tensor `{name}` is not in the EXL3 format: {source}"),
        }
    }
}

impl Error for CheckpointError {}

/// The types that the reference reads for a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// BF16, F16 or F32, read as f32.
    Float,
    /// I64.
    Int,
    /// I16: the bits of a quantized tensor.
    Bits,
    /// The same as `Float`, or the tensors of a quantized linear layer in its place.
    Matrix,
    /// The same as `Float`, or the tensors of a quantized embedding in its place.
    Embedding,
}

impl Kind {
    fn admits(self, dtype: Dtype) -> bool {
        match self {
            Self::Float | Self::Matrix | Self::Embedding => matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            Self::Int => dtype == Dtype::I64,
            Self::Bits => dtype == Dtype::I16,
        }
    }

    fn names(self) -> &'static str {
        match self {
            Self::Float | Self::Matrix | Self::Embedding => "BF16, F16 or F32",
            Self::Int => "I64",
            Self::Bits => "I16",
        }
    }
}

/// A tensor that the configuration gives.
struct Entry {
    name: String,
    kind: Kind,
    shape: Vec<Option<usize>>,
}

/// The name of the embedding.
fn embedding_name() -> String {
    format!("{TEXT}embed_tokens.weight")
}

/// The prefix of the names of the mixer after the last layer.
fn mixer_prefix() -> String {
    format!("{TEXT}hyper_connection_mixer.")
}

/// The prefix of the names of layer `index`.
fn layer_prefix(index: usize) -> String {
    format!("{TEXT}layers.{index}.")
}

/// The name of the tensor `tensor` of a pack that is in the place of the matrix `name`, or beside it.
fn beside(name: &str, tensor: &str) -> String {
    let stem = name.strip_suffix("weight").expect("the names of matrices end so");
    format!("{stem}{tensor}")
}

/// The prefix of the names of the n-gram table of a layer.
fn table_prefix(layer: &str) -> String {
    format!("{layer}ple.ple_embedding.ngram_embedding.")
}

/// The name of part `part` of the n-gram table whose names start with `table`.
fn part_name(layout: Layout, table: &str, part: usize) -> String {
    match layout {
        Layout::Published => format!("{table}shard_{part}.weight"),
        Layout::Exl3 => format!("{table}shard_{part}.trellis"),
    }
}

/// The names of the three tensors of the n-gram hash of a layer: the multipliers, the sizes of the heads and their
/// offsets.
fn hash_names(layout: Layout, layer: &str) -> [String; 3] {
    let (prefix, names) = match layout {
        Layout::Published => (
            format!("{layer}ple.ple_embedding."),
            ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"],
        ),
        Layout::Exl3 => (
            table_prefix(layer),
            ["layer_multipliers", "head_vocab_sizes", "head_offsets"],
        ),
    };
    names.map(|name| format!("{prefix}{name}"))
}

/// The name of a matrix of one expert in a pack. `projection` is `gate`, `up` or `down`.
fn expert_name(moe: &str, expert: usize, projection: &str) -> String {
    format!("{moe}experts.{expert}.{projection}_proj.weight")
}

/// The layer and the number of the expert that the tensor `name` of a pack belongs to, or `None` if it is not a tensor of
/// an expert of the text model. In the published layout the experts of a layer are together in one tensor, which is `None`
/// too.
pub fn expert_of(name: &str) -> Option<(usize, usize)> {
    let (layer, rest) = name.strip_prefix(TEXT)?.strip_prefix("layers.")?.split_once('.')?;
    let (expert, _) = rest.strip_prefix("mlp.experts.")?.split_once('.')?;
    Some((layer.parse().ok()?, expert.parse().ok()?))
}

/// The tensors of the text model, in the order of the model, with their parts of the n-gram tables apart.
struct Tensors {
    list: Vec<Entry>,
    /// The most experts of a layer whose matrices are listed apart.
    most_experts: usize,
    /// For each layer with an n-gram embedding: the prefix of its table's names and the size of a row.
    tables: Vec<(String, usize)>,
}

impl Tensors {
    /// No tensors yet.
    fn empty() -> Self {
        Self {
            list: Vec::new(),
            most_experts: usize::MAX,
            tables: Vec::new(),
        }
    }

    /// No tensors yet, to check a checkpoint of `count` tensors. If a layer has more experts than that, one of the
    /// first `count + 1` is missing, so its list ends with them: a wrong number does not make a list without end.
    fn to_check(count: usize) -> Self {
        Self {
            most_experts: count.saturating_add(1),
            ..Self::empty()
        }
    }

    /// The tensors of layer `index`.
    fn layer(&mut self, config: &Config, index: usize) {
        let layer = &config.layers[index];
        let prefix = layer_prefix(index);
        if layer.ngram {
            self.ngram(config, &prefix);
        }
        self.gated_residual(config, &format!("{prefix}attn_hyper_connection."), true);
        match layer.attention {
            AttentionKind::GatedDeltaNet => self.gated_delta_net(config, &format!("{prefix}linear_attn.")),
            AttentionKind::Sparse => self.sparse_attention(config, &format!("{prefix}self_attn.")),
        }
        self.gated_residual(config, &format!("{prefix}mlp_hyper_connection."), true);
        self.moe(config, &format!("{prefix}mlp."));
    }

    fn push(&mut self, name: String, kind: Kind, shape: &[usize]) {
        let shape = shape.iter().copied().map(Some).collect();
        self.list.push(Entry { name, kind, shape });
    }

    fn float(&mut self, name: String, shape: &[usize]) {
        self.push(name, Kind::Float, shape);
    }

    /// A tensor of `f32` values that a pack can quantize as `kind` says.
    fn pack(&mut self, config: &Config, name: String, kind: Kind, shape: &[usize]) {
        let kind = match config.layout {
            Layout::Published => Kind::Float,
            Layout::Exl3 => kind,
        };
        self.push(name, kind, shape);
    }

    /// A matrix of a linear layer, which a pack can quantize.
    fn matrix(&mut self, config: &Config, name: String, shape: &[usize]) {
        self.pack(config, name, Kind::Matrix, shape);
    }

    /// A gated residual, or with `inject` false the mixer after the last layer.
    fn gated_residual(&mut self, config: &Config, prefix: &str, inject: bool) {
        let width = config.branches.saturating_mul(config.hidden);
        self.float(format!("{prefix}hc_norm.weight"), &[width]);
        self.matrix(
            config,
            format!("{prefix}input_mix_weight_down.weight"),
            &[config.rank, width],
        );
        self.matrix(
            config,
            format!("{prefix}input_mix_weight_up.weight"),
            &[width, config.rank],
        );
        if inject {
            self.matrix(
                config,
                format!("{prefix}block_inject_weight.weight"),
                &[config.branches, width],
            );
        }
    }

    fn gated_delta_net(&mut self, config: &Config, prefix: &str) {
        let hidden = config.hidden;
        let heads = config.linear_value_heads;
        let key = config.linear_key_heads.saturating_mul(config.linear_key_head_dim);
        let value = heads.saturating_mul(config.linear_value_head_dim);
        let mixed = key.saturating_mul(2).saturating_add(value);
        self.matrix(config, format!("{prefix}in_proj_qkv.weight"), &[mixed, hidden]);
        self.float(format!("{prefix}conv1d.weight"), &[mixed, 1, config.linear_kernel]);
        self.matrix(config, format!("{prefix}in_proj_z.weight"), &[value, hidden]);
        self.matrix(config, format!("{prefix}in_proj_a.weight"), &[heads, hidden]);
        self.matrix(config, format!("{prefix}in_proj_b.weight"), &[heads, hidden]);
        self.float(format!("{prefix}A_log"), &[heads]);
        self.float(format!("{prefix}dt_bias"), &[heads]);
        self.float(format!("{prefix}norm.weight"), &[config.linear_value_head_dim]);
        self.matrix(config, format!("{prefix}out_proj.weight"), &[hidden, value]);
    }

    fn sparse_attention(&mut self, config: &Config, prefix: &str) {
        let (hidden, head_dim) = (config.hidden, config.head_dim);
        let queries = config.heads.saturating_mul(head_dim);
        let keys = config.key_heads.saturating_mul(head_dim);
        self.matrix(
            config,
            format!("{prefix}q_proj.weight"),
            &[queries.saturating_mul(2), hidden],
        );
        self.matrix(config, format!("{prefix}k_proj.weight"), &[keys, hidden]);
        self.matrix(config, format!("{prefix}v_proj.weight"), &[keys, hidden]);
        self.matrix(config, format!("{prefix}o_proj.weight"), &[hidden, queries]);
        self.float(format!("{prefix}q_norm.weight"), &[head_dim]);
        self.float(format!("{prefix}k_norm.weight"), &[head_dim]);
        // The indexer's queries and its one key head in one matrix.
        let indexer = config.indexer_head_dim;
        let rows = config.indexer_heads.saturating_add(1).saturating_mul(indexer);
        self.matrix(config, format!("{prefix}indexer.index_qk_proj.weight"), &[rows, hidden]);
        self.float(format!("{prefix}indexer.q_layernorm.weight"), &[indexer]);
        self.float(format!("{prefix}indexer.k_layernorm.weight"), &[indexer]);
    }

    fn moe(&mut self, config: &Config, prefix: &str) {
        let (hidden, experts) = (config.hidden, config.experts);
        let shared = config.shared_intermediate;
        self.matrix(config, format!("{prefix}gate.weight"), &[experts, hidden]);
        self.experts(config, prefix);
        self.matrix(
            config,
            format!("{prefix}shared_expert.gate_proj.weight"),
            &[shared, hidden],
        );
        self.matrix(
            config,
            format!("{prefix}shared_expert.up_proj.weight"),
            &[shared, hidden],
        );
        self.matrix(
            config,
            format!("{prefix}shared_expert.down_proj.weight"),
            &[hidden, shared],
        );
        self.matrix(config, format!("{prefix}shared_expert_gate.weight"), &[1, hidden]);
    }

    /// The matrices of the experts of a block.
    fn experts(&mut self, config: &Config, prefix: &str) {
        let (hidden, experts, intermediate) = (config.hidden, config.experts, config.expert_intermediate);
        match config.layout {
            Layout::Published => {
                self.float(
                    format!("{prefix}experts.gate_up_proj"),
                    &[experts, intermediate.saturating_mul(2), hidden],
                );
                self.float(format!("{prefix}experts.down_proj"), &[experts, hidden, intermediate]);
            }
            Layout::Exl3 => {
                for expert in 0..experts.min(self.most_experts) {
                    self.matrix(config, expert_name(prefix, expert, "gate"), &[intermediate, hidden]);
                    self.matrix(config, expert_name(prefix, expert, "up"), &[intermediate, hidden]);
                    self.matrix(config, expert_name(prefix, expert, "down"), &[hidden, intermediate]);
                }
            }
        }
    }

    /// The n-gram embedding of the layer whose names start with `layer`.
    fn ngram(&mut self, config: &Config, layer: &str) {
        let prefix = format!("{layer}ple.");
        let width = config.branches.saturating_mul(config.hidden);
        let embed = config.ngram_embed_dim;
        self.matrix(config, format!("{prefix}key_proj.weight"), &[width, embed]);
        self.matrix(config, format!("{prefix}value_proj.weight"), &[config.hidden, embed]);
        self.float(format!("{prefix}norm_key.weight"), &[width]);
        self.float(format!("{prefix}norm_query.weight"), &[width]);
        self.float(format!("{prefix}norm_conv.weight"), &[width]);
        self.float(format!("{prefix}conv1d.weight"), &[width, 1, config.ngram_kernel]);
        self.ngram_hash(config, layer);
    }

    /// The hash of that n-gram embedding, with its table apart.
    fn ngram_hash(&mut self, config: &Config, layer: &str) {
        let [multipliers, sizes, offsets] = hash_names(config.layout, layer);
        self.push(multipliers, Kind::Int, &[config.ngram_size]);
        self.push(sizes, Kind::Int, &[config.ngram_heads]);
        self.push(offsets, Kind::Int, &[config.ngram_heads]);
        let table = table_prefix(layer);
        let row = config.ngram_embed_dim / config.ngram_heads;
        if config.layout == Layout::Exl3 {
            self.float(format!("{table}head_bias"), &[config.ngram_heads, row]);
        }
        self.tables.push((table, row));
    }
}

/// The tensors that [`check`] has not taken yet, by name, with their types and shapes.
struct Left<'a>(BTreeMap<&'a str, (Dtype, &'a [usize])>);

impl<'a> Left<'a> {
    /// Removes the tensor `name`, and checks its type and shape. Returns its shape.
    fn take(&mut self, name: &str, kind: Kind, expected: &[Option<usize>]) -> Result<&'a [usize], CheckpointError> {
        let (dtype, shape) = self
            .0
            .remove(name)
            .ok_or_else(|| CheckpointError::Missing { name: name.to_owned() })?;
        if !kind.admits(dtype) {
            return Err(CheckpointError::Dtype {
                name: name.to_owned(),
                dtype,
                expected: kind.names(),
            });
        }
        if !fits(shape, expected) {
            return Err(CheckpointError::Shape {
                name: name.to_owned(),
                shape: shape.to_vec(),
                expected: expected.to_vec(),
            });
        }
        Ok(shape)
    }

    /// Removes the tensor of `entry`, or the quantized ones in its place, and checks their types and shapes.
    fn take_entry(&mut self, entry: &Entry) -> Result<(), CheckpointError> {
        if matches!(entry.kind, Kind::Matrix | Kind::Embedding) {
            let trellis = beside(&entry.name, "trellis");
            if self.0.contains_key(trellis.as_str()) {
                let &[Some(rows), Some(columns)] = entry.shape.as_slice() else {
                    panic!("`{}` is not a matrix", entry.name);
                };
                return match entry.kind {
                    Kind::Embedding => self.take_embedding(&entry.name, trellis, rows, columns),
                    _ => self.take_linear(&entry.name, trellis, rows, columns),
                };
            }
        }
        self.take(&entry.name, entry.kind, &entry.shape).map(|_| ())
    }

    /// Takes each tensor of the list of `expected`, in its order, and leaves the list empty.
    fn take_list(&mut self, expected: &mut Tensors) -> Result<(), CheckpointError> {
        expected.list.drain(..).try_for_each(|entry| self.take_entry(&entry))
    }

    /// Takes the tensors of a quantized linear layer in the place of the matrix `name`.
    fn take_linear(
        &mut self,
        name: &str,
        trellis: String,
        outputs: usize,
        inputs: usize,
    ) -> Result<(), CheckpointError> {
        if self.0.remove(beside(name, "mul1").as_str()).is_none() {
            return Err(CheckpointError::Codebook { name: trellis });
        }
        if !inputs.is_multiple_of(BLOCK) || !outputs.is_multiple_of(BLOCK) {
            return Err(CheckpointError::Extended {
                name: trellis,
                shape: [outputs, inputs],
            });
        }
        // A tile has 16 inputs and 16 outputs.
        let tiles = [Some(inputs / 16), Some(outputs / 16), None];
        let words = self.take(&trellis, Kind::Bits, &tiles)?[2];
        if Rate::from_tile_words(words).is_none() {
            return Err(CheckpointError::Exl3 {
                name: trellis,
                source: Exl3Error::Rate { words },
            });
        }
        self.take(&beside(name, "suh"), Kind::Float, &[Some(inputs)])?;
        self.take(&beside(name, "svh"), Kind::Float, &[Some(outputs)])?;
        Ok(())
    }

    /// Takes the tensors of a quantized embedding in the place of the matrix `name`.
    fn take_embedding(
        &mut self,
        name: &str,
        trellis: String,
        rows: usize,
        width: usize,
    ) -> Result<(), CheckpointError> {
        let words = self.take(&trellis, Kind::Bits, &[Some(rows), None])?[1];
        let groups = width.div_ceil(GROUP);
        self.take(&beside(name, "signs"), Kind::Float, &[Some(groups), Some(GROUP)])?;
        // What `Embedding::new` checks, without the values of `signs`.
        let ring = if words.is_multiple_of(groups) {
            Rings::new(GROUP, words / groups)
        } else {
            Err(Exl3Error::Ring {
                width: groups.saturating_mul(GROUP),
                words,
            })
        };
        ring.map(|_| ())
            .map_err(|source| CheckpointError::Exl3 { name: trellis, source })
    }
}

/// Checks the tensors of a checkpoint, given as their names, types and shapes, against `config`.
///
/// The tensors of the text model are checked in the order of the model, with the parts of the n-gram tables after
/// the others, and then the tensors that are left.
///
/// # Errors
///
/// Returns the first [`CheckpointError`]: a tensor of the text model that is missing, has another type or shape, or is
/// quantized in a way that the reference does not read, or an n-gram table without rows, or else a tensor that is not
/// one of the text model and is not skipped.
pub fn check<'a>(
    config: &Config,
    tensors: impl IntoIterator<Item = (&'a str, Dtype, &'a [usize])>,
) -> Result<(), CheckpointError> {
    let mut left = Left(
        tensors
            .into_iter()
            .filter(|(name, ..)| !SKIPPED.iter().any(|prefix| name.starts_with(prefix)))
            .map(|(name, dtype, shape)| (name, (dtype, shape)))
            .collect(),
    );
    // One layer at a time: with a wrong number of experts, the lists of all the layers would take gigabytes.
    let mut expected = Tensors::to_check(left.0.len());
    let words = [config.vocabulary, config.hidden];
    expected.pack(config, embedding_name(), Kind::Embedding, &words);
    left.take_list(&mut expected)?;
    for index in 0..config.layers.len() {
        expected.layer(config, index);
        left.take_list(&mut expected)?;
    }
    expected.gated_residual(config, &mixer_prefix(), false);
    if !config.tied_head {
        expected.matrix(config, HEAD.to_owned(), &words);
    }
    left.take_list(&mut expected)?;
    for (table, row) in &expected.tables {
        // The first part gives the number of rows of each part but the last, which has 1 to that number. In a pack it
        // also gives the size of a quantized row, which is the same in each part.
        let (kind, size) = match config.layout {
            Layout::Published => (Kind::Float, Some(*row)),
            Layout::Exl3 => (Kind::Bits, None),
        };
        let name = part_name(config.layout, table, 0);
        let first = left.take(&name, kind, &[None, size])?;
        if first[0] == 0 {
            return Err(CheckpointError::NoRows { name });
        }
        if config.layout == Layout::Exl3 {
            Rings::new(*row, first[1]).map_err(|source| CheckpointError::Exl3 { name, source })?;
        }
        let any = [None, Some(first[1])];
        let full = [Some(first[0]), Some(first[1])];
        for part in 1..config.ngram_parts {
            let name = part_name(config.layout, table, part);
            if part + 1 < config.ngram_parts {
                left.take(&name, kind, &full)?;
            } else {
                let last = left.take(&name, kind, &any)?;
                if last[0] == 0 || last[0] > first[0] {
                    return Err(CheckpointError::Shape {
                        name,
                        shape: last.to_vec(),
                        expected: full.to_vec(),
                    });
                }
            }
        }
    }
    match left.0.into_keys().next() {
        Some(name) => Err(CheckpointError::Unexpected { name: name.to_owned() }),
        None => Ok(()),
    }
}

/// The reason why a [`CheckpointSource`] could not open a model or give a layer.
#[derive(Debug)]
#[non_exhaustive]
pub enum SourceError {
    /// `config.json` could not be read, or it is not a configuration that the reference can use.
    Config(ConfigError),
    /// The checkpoint could not be opened or read.
    Loader(LoaderError),
    /// The tensors of the checkpoint do not fit the configuration.
    Check(CheckpointError),
    /// The values of the tensors of a part do not make the part: the n-gram hash names rows outside its table, for
    /// example. The types and shapes of the tensors are checked when the checkpoint opens.
    Part {
        /// The prefix of the names of the part's tensors.
        prefix: String,
        /// The error of the part.
        source: Box<dyn Error + Send + Sync>,
    },
    /// The parts do not fit one another.
    Model(ModelError),
}

impl Display for SourceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "the configuration: {error}"),
            Self::Loader(error) => write!(f, "{error}"),
            Self::Check(error) => write!(f, "the checkpoint does not fit its configuration: {error}"),
            Self::Part { prefix, source } => write!(f, "the tensors `{prefix}…` do not make a part: {source}"),
            Self::Model(error) => write!(f, "{error}"),
        }
    }
}

impl Error for SourceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Loader(error) => Some(error),
            Self::Check(error) => Some(error),
            Self::Part { source, .. } => Some(source.as_ref()),
            Self::Model(error) => Some(error),
        }
    }
}

impl From<ConfigError> for SourceError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<LoaderError> for SourceError {
    fn from(error: LoaderError) -> Self {
        Self::Loader(error)
    }
}

impl From<CheckpointError> for SourceError {
    fn from(error: CheckpointError) -> Self {
        Self::Check(error)
    }
}

impl From<ModelError> for SourceError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

/// A [`SourceError::Part`].
fn part(prefix: &str, error: impl Error + Send + Sync + 'static) -> SourceError {
    SourceError::Part {
        prefix: prefix.to_owned(),
        source: Box::new(error),
    }
}

/// A matrix of a checkpoint whose rows are read when they are needed: one tensor, or the parts of an n-gram table
/// joined in the order of their numbers. A read takes the rows that follow one another in a part as one span.
///
/// The quantized output head of a pack is the exception: the bytes of one of its rows are all over its `trellis`, so
/// the `trellis` is read when the model opens, and a read of rows decodes the blocks of 128 rows that have them.
#[derive(Debug, Clone)]
pub struct CheckpointRows {
    rows: usize,
    width: usize,
    source: RowSource,
}

/// Where the rows of a [`CheckpointRows`] come from.
#[derive(Debug, Clone)]
enum RowSource {
    Files(FileRows),
    Memory(Arc<QuantizedLinear<Vec<u8>>>),
}

/// Rows in the files of a checkpoint.
#[derive(Debug, Clone)]
struct FileRows {
    checkpoint: Arc<Checkpoint>,
    parts: Vec<Tensor>,
    /// The number of rows of each part but the last, which may have fewer.
    part_rows: usize,
    codec: RowCodec,
}

impl CheckpointRows {
    /// The tensors `names` of `checkpoint`, which [`check`] took as a matrix or as the parts of a table, with rows of
    /// `width` values.
    fn new(checkpoint: &Arc<Checkpoint>, names: &[String], width: usize, codec: RowCodec) -> Self {
        let parts: Vec<Tensor> = names.iter().map(|name| checked(checkpoint, name).clone()).collect();
        Self {
            rows: parts.iter().map(Tensor::rows).sum(),
            width,
            source: RowSource::Files(FileRows {
                checkpoint: Arc::clone(checkpoint),
                part_rows: parts[0].rows(),
                parts,
                codec,
            }),
        }
    }

    /// The embedding.
    fn embedding(checkpoint: &Arc<Checkpoint>, config: &Config) -> Result<Self, LoaderError> {
        let name = embedding_name();
        let trellis = beside(&name, "trellis");
        let (name, codec) = match checkpoint.tensor(&trellis) {
            Some(tensor) if config.layout == Layout::Exl3 => {
                let signs = read_f32s(checkpoint, &beside(&name, "signs"))?;
                let embedding = Embedding::new(signs, tensor.shape()[1], config.hidden);
                (
                    trellis,
                    RowCodec::Embedding(embedding.expect("the checkpoint was checked")),
                )
            }
            _ => (name, RowCodec::Plain),
        };
        Ok(Self::new(checkpoint, &[name], config.hidden, codec))
    }

    /// The output head, for a model whose head is not tied to the embedding.
    fn head(checkpoint: &Arc<Checkpoint>, config: &Config) -> Result<Self, LoaderError> {
        let trellis = match checkpoint.tensor(&beside(HEAD, "trellis")) {
            Some(tensor) if config.layout == Layout::Exl3 => tensor,
            _ => {
                return Ok(Self::new(
                    checkpoint,
                    &[HEAD.to_owned()],
                    config.hidden,
                    RowCodec::Plain,
                ));
            }
        };
        let suh: Array1<f32> = read_f32s(checkpoint, &beside(HEAD, "suh"))?;
        let svh: Array1<f32> = read_f32s(checkpoint, &beside(HEAD, "svh"))?;
        let head = QuantizedLinear {
            trellis: checkpoint.read(&[Span::whole(trellis)])?.wait()?.into_vec(),
            shape: tiles(trellis),
            suh: suh.to_vec(),
            svh: svh.to_vec(),
        };
        Ok(Self {
            rows: config.vocabulary,
            width: config.hidden,
            source: RowSource::Memory(Arc::new(head)),
        })
    }
}

impl Rows for CheckpointRows {
    type Error = LoaderError;

    fn size(&self) -> (usize, usize) {
        (self.rows, self.width)
    }

    fn gather(&self, indices: &[usize]) -> Result<Array2<f32>, LoaderError> {
        if let Some(index) = indices.iter().find(|&&index| index >= self.rows) {
            panic!("the row {index} is not below the number of rows, {}", self.rows);
        }
        match &self.source {
            RowSource::Files(files) => files.gather(indices, self.width),
            RowSource::Memory(head) => Ok(head.rows(indices)),
        }
    }
}

impl FileRows {
    /// The rows `indices`, which are in the parts, with `width` values each.
    fn gather(&self, indices: &[usize], width: usize) -> Result<Array2<f32>, LoaderError> {
        // Runs of rows that follow one another in one part: (part, first row, rows).
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for &index in indices {
            let (part, row) = (index / self.part_rows, index % self.part_rows);
            match runs.last_mut() {
                Some((last, first, count)) if *last == part && *first + *count == row => *count += 1,
                _ => runs.push((part, row, 1)),
            }
        }
        let spans: Vec<Span> = runs
            .iter()
            .map(|&(part, first, count)| Span::rows(&self.parts[part], first, count))
            .collect();
        let bytes = self.checkpoint.read(&spans)?.wait()?;
        match &self.codec {
            RowCodec::Plain => {
                let mut values = Vec::with_capacity(indices.len() * width);
                for (&(part, ..), bytes) in runs.iter().zip(bytes.iter()) {
                    values.extend(f32s(self.parts[part].dtype(), bytes)?);
                }
                Ok(Array2::from_shape_vec((indices.len(), width), values).expect("each row has `width` values"))
            }
            // The bytes of the spans follow one another, so they are the bytes of the rows in the order of `indices`.
            RowCodec::Embedding(embedding) => Ok(embedding.rows(bytes.as_slice())),
            RowCodec::Ngram(table) => Ok(table.decode(indices, bytes.as_slice())),
        }
    }
}

/// The name of the index of a checkpoint in shards.
const INDEX: &str = "model.safetensors.index.json";

/// The name of a checkpoint in one file.
const SINGLE: &str = "model.safetensors";

/// The name of the file of a pack that has its n-gram tables, which the index does not name.
pub const TABLES: &str = "ngram_embedding.safetensors";

/// A model in a directory, as the published model is: `config.json`, and the checkpoint in shards with
/// `model.safetensors.index.json` or in one file `model.safetensors`. A pack of ExLlamaV3 can have its n-gram tables in
/// `ngram_embedding.safetensors` too. It gives the parts to the passes of [`crate::model`] one layer at a time.
///
/// A layer is read whole but for its n-gram table, from which a pass reads only the rows that its tokens name.
/// When [`LayerSource::layer`] gives layer `i`, the read of layer `i + 1` has started, so it goes on while the
/// caller computes with layer `i`. With `pread`, where io_uring cannot be used, the checkpoint reads one request at
/// a time, so the rows that the n-gram table of layer `i` gives wait until layer `i + 1` is read. The values are
/// converted to `f32` when the layer is made, and quantized matrices are decoded then, on all cores. The embedding and
/// the output head are read by rows, and the mixer after the last layer is read when the model opens, with the
/// quantized output head of a pack ([`CheckpointRows`]).
#[derive(Debug)]
pub struct CheckpointSource {
    /// The layer whose read has started, with its read. It is the first field, so it is dropped first: that cancels
    /// the reads that have not started, which the checkpoint would otherwise do when its last handle is dropped.
    next: Option<(usize, Pending)>,
    checkpoint: Arc<Checkpoint>,
    config: Config,
    embedding: CheckpointRows,
    head: CheckpointRows,
    mixer: Mixer,
}

impl CheckpointSource {
    /// Opens the model in `directory`. It reads `config.json`, opens the checkpoint, [checks](check) its tensors
    /// against the configuration, and reads the mixer after the last layer.
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] that says which step failed.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, SourceError> {
        let directory = directory.as_ref();
        let config = Config::read(directory.join("config.json"))?;
        let index = directory.join(INDEX);
        let path = if index.is_file() { index } else { directory.join(SINGLE) };
        let tables = directory.join(TABLES);
        let more = if config.layout == Layout::Exl3 && tables.is_file() {
            vec![tables]
        } else {
            Vec::new()
        };
        let checkpoint = Arc::new(Checkpoint::open_files(path, &more, Backend::Auto)?);
        let tensors = checkpoint
            .tensors()
            .map(|(name, tensor)| (name, tensor.dtype(), tensor.shape()));
        check(&config, tensors)?;

        let embedding = CheckpointRows::embedding(&checkpoint, &config)?;
        let head = if config.tied_head {
            embedding.clone()
        } else {
            CheckpointRows::head(&checkpoint, &config)?
        };
        let mut tensors = Tensors::empty();
        tensors.gated_residual(&config, &mixer_prefix(), false);
        let bytes = read(&checkpoint, &tensors.list)?.wait()?;
        let mut values = Values::new(&checkpoint, &tensors.list, &bytes);
        let prefix = mixer_prefix();
        let mixer = Mixer::new(values.mixer(&prefix), config.gated_residual()).map_err(|error| part(&prefix, error))?;
        Ok(Self {
            checkpoint,
            config,
            embedding,
            head,
            mixer,
            next: None,
        })
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The files of the model, with all their tensors as they are stored.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// The tensors of layer `index` but the parts of its n-gram table.
    fn tensors(&self, index: usize) -> Tensors {
        let mut tensors = Tensors::empty();
        tensors.layer(&self.config, index);
        tensors
    }

    /// The hash of the n-gram embedding of layer `index`, with its table, or `None` if the layer has no n-gram
    /// embedding.
    /// It is the same as that of the layer, and reads none of the layer's other tensors.
    ///
    /// # Errors
    ///
    /// Returns the error of the read, or a [`SourceError::Part`] if the values do not make a hash.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not below the number of layers.
    pub fn ngram_hash(&self, index: usize) -> Result<Option<NgramHash<CheckpointRows>>, SourceError> {
        if !self.config.layers[index].ngram {
            return Ok(None);
        }
        let layer = layer_prefix(index);
        let mut tensors = Tensors::empty();
        tensors.ngram_hash(&self.config, &layer);
        let bytes = read(&self.checkpoint, &tensors.list)?.wait()?;
        let mut values = Values::new(&self.checkpoint, &tensors.list, &bytes);
        self.hash(&layer, &mut values).map(Some)
    }

    /// Makes the hash of the n-gram embedding of the layer whose names start with `layer`.
    fn hash(&self, layer: &str, values: &mut Values) -> Result<NgramHash<CheckpointRows>, SourceError> {
        let config = &self.config;
        let table = table_prefix(layer);
        let names: Vec<String> = (0..config.ngram_parts)
            .map(|part| part_name(config.layout, &table, part))
            .collect();
        let [multipliers, sizes, offsets] = hash_names(config.layout, layer);
        let offsets: Array1<i64> = values.i64s(&offsets);
        let row = config.ngram_embed_dim / config.ngram_heads;
        let codec = match config.layout {
            Layout::Published => RowCodec::Plain,
            Layout::Exl3 => {
                let words = checked(&self.checkpoint, &names[0]).shape()[1];
                RowCodec::Ngram(NgramRows {
                    rings: Rings::new(row, words).expect("the checkpoint was checked"),
                    bias: values.f32s(&format!("{table}head_bias")),
                    offsets: offsets.to_vec(),
                })
            }
        };
        let hash = NgramHashWeights {
            multipliers: values.i64s(&multipliers),
            sizes: values.i64s(&sizes),
            offsets,
            table: CheckpointRows::new(&self.checkpoint, &names, row, codec),
        };
        NgramHash::new(hash, config.end_of_sequence).map_err(|error| part(&format!("{layer}ple."), error))
    }

    /// Makes layer `index` from the bytes of its tensors.
    fn make(&self, index: usize, bytes: &SpanBytes) -> Result<Layer<CheckpointRows>, SourceError> {
        let config = &self.config;
        let tensors = self.tensors(index);
        let mut values = Values::new(&self.checkpoint, &tensors.list, bytes);
        let layer = layer_prefix(index);
        let kind = &config.layers[index];

        let ngram = if kind.ngram {
            let prefix = format!("{layer}ple.");
            let hash = self.hash(&layer, &mut values)?;
            let weights = NgramLayerWeights {
                key: values.f32s(&format!("{prefix}key_proj.weight")),
                value: values.f32s(&format!("{prefix}value_proj.weight")),
                key_norm: values.f32s(&format!("{prefix}norm_key.weight")),
                query_norm: values.f32s(&format!("{prefix}norm_query.weight")),
                conv_norm: values.f32s(&format!("{prefix}norm_conv.weight")),
                conv: values.conv(&format!("{prefix}conv1d.weight")),
            };
            let ngram = NgramEmbedding::new(hash, weights, config.ngram_embedding());
            Some(ngram.map_err(|error| part(&prefix, error))?)
        } else {
            None
        };

        let attention = match kind.attention {
            AttentionKind::GatedDeltaNet => {
                let prefix = format!("{layer}linear_attn.");
                let weights = GatedDeltaNetWeights {
                    qkv: values.f32s(&format!("{prefix}in_proj_qkv.weight")),
                    conv: values.conv(&format!("{prefix}conv1d.weight")),
                    z: values.f32s(&format!("{prefix}in_proj_z.weight")),
                    a: values.f32s(&format!("{prefix}in_proj_a.weight")),
                    b: values.f32s(&format!("{prefix}in_proj_b.weight")),
                    a_log: values.f32s(&format!("{prefix}A_log")),
                    dt_bias: values.f32s(&format!("{prefix}dt_bias")),
                    norm: values.f32s(&format!("{prefix}norm.weight")),
                    out: values.f32s(&format!("{prefix}out_proj.weight")),
                };
                let attention = GatedDeltaNet::new(weights, config.gated_delta_net());
                Attention::GatedDeltaNet(attention.map_err(|error| part(&prefix, error))?)
            }
            AttentionKind::Sparse => {
                let prefix = format!("{layer}self_attn.");
                let indexer = IndexerWeights {
                    qk: values.f32s(&format!("{prefix}indexer.index_qk_proj.weight")),
                    q_norm: values.f32s(&format!("{prefix}indexer.q_layernorm.weight")),
                    k_norm: values.f32s(&format!("{prefix}indexer.k_layernorm.weight")),
                };
                let weights = SparseAttentionWeights {
                    q: values.f32s(&format!("{prefix}q_proj.weight")),
                    k: values.f32s(&format!("{prefix}k_proj.weight")),
                    v: values.f32s(&format!("{prefix}v_proj.weight")),
                    o: values.f32s(&format!("{prefix}o_proj.weight")),
                    q_norm: values.f32s(&format!("{prefix}q_norm.weight")),
                    k_norm: values.f32s(&format!("{prefix}k_norm.weight")),
                };
                let indexer = Indexer::new(indexer, config.indexer(), config.rope());
                let attention = SparseAttention::new(weights, config.norm_eps, config.rope());
                Attention::Sparse {
                    indexer: indexer.map_err(|error| part(&format!("{prefix}indexer."), error))?,
                    attention: attention.map_err(|error| part(&prefix, error))?,
                }
            }
        };

        let prefix = format!("{layer}mlp.");
        let [gate_up, down] = values.experts(config, &prefix);
        let shared_scale: Array2<f32> = values.f32s(&format!("{prefix}shared_expert_gate.weight"));
        let weights = MoeWeights {
            router: values.f32s(&format!("{prefix}gate.weight")),
            gate_up,
            down,
            shared_gate: values.f32s(&format!("{prefix}shared_expert.gate_proj.weight")),
            shared_up: values.f32s(&format!("{prefix}shared_expert.up_proj.weight")),
            shared_down: values.f32s(&format!("{prefix}shared_expert.down_proj.weight")),
            // `[1, hidden]` in the files.
            shared_scale: shared_scale.index_axis_move(Axis(0), 0),
        };
        let moe = Moe::new(weights, config.top_k).map_err(|error| part(&prefix, error))?;

        Ok(Layer {
            ngram,
            attention_residual: values.gated_residual(config, &format!("{layer}attn_hyper_connection."))?,
            attention,
            moe_residual: values.gated_residual(config, &format!("{layer}mlp_hyper_connection."))?,
            moe,
        })
    }
}

impl LayerSource for CheckpointSource {
    type Rows = CheckpointRows;
    type Error = SourceError;

    fn embedding(&self) -> &CheckpointRows {
        &self.embedding
    }

    fn layers(&self) -> usize {
        self.config.layers.len()
    }

    /// Gives layer `index`, and starts to read layer `index + 1`. A layer asked for in another order is read then.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not below the number of layers.
    fn layer(&mut self, index: usize) -> Result<Layer<CheckpointRows>, SourceError> {
        let layers = self.layers();
        assert!(
            index < layers,
            "the layer {index} is not below the number of layers, {layers}"
        );
        let pending = match self.next.take() {
            Some((next, pending)) if next == index => pending,
            _ => read(&self.checkpoint, &self.tensors(index).list)?,
        };
        let bytes = pending.wait()?;
        if index + 1 < layers {
            let pending = read(&self.checkpoint, &self.tensors(index + 1).list)?;
            self.next = Some((index + 1, pending));
        }
        self.make(index, &bytes)
    }

    fn mixer(&self) -> &Mixer {
        &self.mixer
    }

    fn head(&self) -> &CheckpointRows {
        &self.head
    }
}

/// The matrices of the experts of every layer, from a file apart from the rest of the model: the experts of another
/// pack of the same model, for example, which have another number of bits.
#[derive(Debug)]
pub struct ExpertSource {
    checkpoint: Checkpoint,
    config: Config,
}

impl ExpertSource {
    /// Opens the safetensors file or index `path`, and checks that it has the experts of each layer of `config`, in the
    /// layout of `config`. Its other tensors are not looked at.
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] if the file cannot be opened, or if a matrix is missing or has another type or shape.
    pub fn open(path: impl AsRef<Path>, config: &Config) -> Result<Self, SourceError> {
        let checkpoint = Checkpoint::open(path)?;
        let tensors = checkpoint
            .tensors()
            .map(|(name, tensor)| (name, (tensor.dtype(), tensor.shape())));
        let mut left = Left(tensors.collect());
        let mut expected = Tensors::to_check(left.0.len());
        for index in 0..config.layers.len() {
            expected.experts(config, &format!("{}mlp.", layer_prefix(index)));
            left.take_list(&mut expected)?;
        }
        Ok(Self {
            checkpoint,
            config: config.clone(),
        })
    }

    /// The file or files of the experts, with all their tensors as they are stored.
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    /// The experts of layer `index`, as [`Moe::with_experts`] takes them: `gate_up` and `down`.
    ///
    /// # Errors
    ///
    /// Returns the error of the read.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not below the number of layers.
    pub fn layer(&self, index: usize) -> Result<[Array3<f32>; 2], SourceError> {
        let layers = self.config.layers.len();
        assert!(
            index < layers,
            "the layer {index} is not below the number of layers, {layers}"
        );
        let prefix = format!("{}mlp.", layer_prefix(index));
        let mut tensors = Tensors::empty();
        tensors.experts(&self.config, &prefix);
        let bytes = read(&self.checkpoint, &tensors.list)?.wait()?;
        Ok(Values::new(&self.checkpoint, &tensors.list, &bytes).experts(&self.config, &prefix))
    }
}

/// The tensor `name` of a checkpoint that [`check`] took.
fn checked<'a>(checkpoint: &'a Checkpoint, name: &str) -> &'a Tensor {
    checkpoint.tensor(name).expect("the checkpoint was checked")
}

/// The shape of a `trellis` of a linear layer.
fn tiles(trellis: &Tensor) -> [usize; 3] {
    trellis.shape().try_into().expect("the checkpoint was checked")
}

/// The tensors that hold the values of `entry`: its own, or the `trellis`, `suh` and `svh` of a quantized matrix.
fn stored<'a>(checkpoint: &'a Checkpoint, entry: &Entry) -> Vec<&'a Tensor> {
    if entry.kind == Kind::Matrix
        && let Some(trellis) = checkpoint.tensor(&beside(&entry.name, "trellis"))
    {
        let scale = |tensor| checked(checkpoint, &beside(&entry.name, tensor));
        return vec![trellis, scale("suh"), scale("svh")];
    }
    vec![checked(checkpoint, &entry.name)]
}

/// Starts to read the whole tensors of `list` from `checkpoint`, in one request.
fn read(checkpoint: &Checkpoint, list: &[Entry]) -> Result<Pending, LoaderError> {
    let spans: Vec<Span> = list
        .iter()
        .flat_map(|entry| stored(checkpoint, entry))
        .map(Span::whole)
        .collect();
    checkpoint.read(&spans)
}

/// Reads the tensor `name` of `checkpoint`, with the number of dimensions that [`check`] checked.
fn read_f32s<D: Dimension>(checkpoint: &Checkpoint, name: &str) -> Result<Array<f32, D>, LoaderError> {
    let tensor = checked(checkpoint, name);
    let bytes = checkpoint.read(&[Span::whole(tensor)])?.wait()?;
    Ok(array(tensor, f32s(tensor.dtype(), bytes.as_slice())?))
}

/// The values of a tensor in its shape.
fn array<T, D: Dimension>(tensor: &Tensor, values: Vec<T>) -> Array<T, D> {
    ArrayD::from_shape_vec(IxDyn(tensor.shape()), values)
        .and_then(Array::into_dimensionality)
        .expect("the checkpoint was checked")
}

/// The bytes that hold the values of an [`Entry`].
enum Value<'a> {
    /// Those of its tensor.
    Plain(&'a Tensor, &'a [u8]),
    /// Those of a quantized matrix.
    Quantized(QuantizedLinear<&'a [u8]>),
}

impl Value<'_> {
    /// The matrix, decoded on this thread.
    fn matrix(&self) -> Array2<f32> {
        match self {
            Self::Plain(tensor, bytes) => plain(tensor, bytes),
            Self::Quantized(quantized) => quantized.linear().weight(),
        }
    }
}

/// The values of a tensor whose type [`check`] checked.
fn plain<D: Dimension>(tensor: &Tensor, bytes: &[u8]) -> Array<f32, D> {
    array(tensor, f32s(tensor.dtype(), bytes).expect("the checkpoint was checked"))
}

/// The bytes of the tensors that a read gave, by the names of their entries. A part takes each entry once, and that
/// converts or decodes its values.
struct Values<'a>(BTreeMap<&'a str, Value<'a>>);

impl<'a> Values<'a> {
    /// The tensors of `list` of `checkpoint`, from `bytes`, the bytes that [`read`] gave for them.
    fn new(checkpoint: &'a Checkpoint, list: &'a [Entry], bytes: &'a SpanBytes) -> Self {
        let mut bytes = bytes.iter();
        let mut next = || bytes.next().expect("a read gives the bytes of each span");
        let mut values = BTreeMap::new();
        for entry in list {
            let value = match stored(checkpoint, entry)[..] {
                [trellis, suh, svh] => Value::Quantized(QuantizedLinear {
                    trellis: next(),
                    shape: tiles(trellis),
                    suh: plain::<Ix1>(suh, next()).to_vec(),
                    svh: plain::<Ix1>(svh, next()).to_vec(),
                }),
                [tensor] => Value::Plain(tensor, next()),
                _ => unreachable!("one tensor or three"),
            };
            values.insert(entry.name.as_str(), value);
        }
        Self(values)
    }

    /// Takes the entry `name`.
    fn take(&mut self, name: &str) -> Value<'a> {
        self.0
            .remove(name)
            .unwrap_or_else(|| panic!("`{name}` is not a tensor of the read"))
    }

    /// Takes the `f32` tensor `name`, with the number of dimensions that [`check`] checked.
    fn f32s<D: Dimension>(&mut self, name: &str) -> Array<f32, D> {
        match self.take(name) {
            Value::Plain(tensor, bytes) => plain(tensor, bytes),
            Value::Quantized(quantized) => quantized
                .weight()
                .into_dimensionality()
                .expect("a quantized entry is a matrix"),
        }
    }

    /// Takes the `i64` tensor `name`, with the number of dimensions that [`check`] checked.
    fn i64s<D: Dimension>(&mut self, name: &str) -> Array<i64, D> {
        match self.take(name) {
            Value::Plain(tensor, bytes) => {
                array(tensor, i64s(tensor.dtype(), bytes).expect("the checkpoint was checked"))
            }
            Value::Quantized(_) => panic!("`{name}` is not an `i64` tensor"),
        }
    }

    /// Takes the matrices of the experts of the block whose names start with `prefix`, as [`MoeWeights`] holds them:
    /// `gate_up` and `down`.
    fn experts(&mut self, config: &Config, prefix: &str) -> [Array3<f32>; 2] {
        if config.layout == Layout::Published {
            return ["gate_up", "down"].map(|name| self.f32s(&format!("{prefix}experts.{name}_proj")));
        }
        let (experts, hidden, intermediate) = (config.experts, config.hidden, config.expert_intermediate);
        let mut gate_up = Array3::zeros((experts, 2 * intermediate, hidden));
        let mut down = Array3::zeros((experts, hidden, intermediate));
        let mut jobs = Vec::with_capacity(3 * experts);
        for (expert, (gate_up, down)) in gate_up.outer_iter_mut().zip(down.outer_iter_mut()).enumerate() {
            let (gate, up) = gate_up.split_at(Axis(0), intermediate);
            for (projection, target) in [("gate", gate), ("up", up), ("down", down)] {
                jobs.push((self.take(&expert_name(prefix, expert, projection)), target));
            }
        }
        in_parallel(jobs, |(value, mut target)| target.assign(&value.matrix()));
        [gate_up, down]
    }

    /// Takes the weight of a convolution, `[channels, 1, kernel]` in the files, without its middle dimension.
    fn conv(&mut self, name: &str) -> Array2<f32> {
        let conv: Array3<f32> = self.f32s(name);
        conv.index_axis_move(Axis(1), 0)
    }

    /// Takes the weights of the mixer of a gated residual, or of the mixer after the last layer.
    fn mixer(&mut self, prefix: &str) -> MixerWeights {
        MixerWeights {
            norm: self.f32s(&format!("{prefix}hc_norm.weight")),
            down: self.f32s(&format!("{prefix}input_mix_weight_down.weight")),
            up: self.f32s(&format!("{prefix}input_mix_weight_up.weight")),
        }
    }

    /// Takes the tensors of a gated residual, and makes it.
    fn gated_residual(&mut self, config: &Config, prefix: &str) -> Result<GatedResidual, SourceError> {
        let inject = self.f32s(&format!("{prefix}block_inject_weight.weight"));
        GatedResidual::new(self.mixer(prefix), inject, config.gated_residual()).map_err(|error| part(prefix, error))
    }
}
