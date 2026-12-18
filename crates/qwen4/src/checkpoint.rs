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
//! Floating-point tensors may be BF16 or F32, the types that the loader converts; the published ones are BF16. The
//! three tensors of the n-gram hash are I64.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use inspiral_loader::Dtype;

use crate::config::{AttentionKind, Config};
use crate::shape::{Expected, fits};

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
        }
    }
}

impl Error for CheckpointError {}

/// The types that the reference reads for a tensor.
#[derive(Debug, Clone, Copy)]
enum Kind {
    /// BF16 or F32, read as f32.
    Float,
    /// I64.
    Int,
}

impl Kind {
    fn admits(self, dtype: Dtype) -> bool {
        match self {
            Self::Float => matches!(dtype, Dtype::BF16 | Dtype::F32),
            Self::Int => dtype == Dtype::I64,
        }
    }

    fn names(self) -> &'static str {
        match self {
            Self::Float => "BF16 or F32",
            Self::Int => "I64",
        }
    }
}

/// A tensor that the configuration gives.
struct Tensor {
    name: String,
    kind: Kind,
    shape: Vec<Option<usize>>,
}

/// The tensors of the text model, in the order of the model, with their parts of the n-gram tables apart.
struct Tensors {
    list: Vec<Tensor>,
    /// For each layer with an n-gram embedding: the prefix of its table's parts and the size of a row.
    tables: Vec<(String, usize)>,
}

impl Tensors {
    fn new(config: &Config) -> Self {
        let mut tensors = Self {
            list: Vec::new(),
            tables: Vec::new(),
        };
        let hidden = config.hidden;
        tensors.float(format!("{TEXT}embed_tokens.weight"), &[config.vocabulary, hidden]);
        for (index, layer) in config.layers.iter().enumerate() {
            let prefix = format!("{TEXT}layers.{index}.");
            if layer.ngram {
                tensors.ngram(config, &format!("{prefix}ple."));
            }
            tensors.gated_residual(config, &format!("{prefix}attn_hyper_connection."), true);
            match layer.attention {
                AttentionKind::GatedDeltaNet => tensors.gated_delta_net(config, &format!("{prefix}linear_attn.")),
                AttentionKind::Sparse => tensors.sparse_attention(config, &format!("{prefix}self_attn.")),
            }
            tensors.gated_residual(config, &format!("{prefix}mlp_hyper_connection."), true);
            tensors.moe(config, &format!("{prefix}mlp."));
        }
        tensors.gated_residual(config, &format!("{TEXT}hyper_connection_mixer."), false);
        if !config.tied_head {
            tensors.float(HEAD.to_owned(), &[config.vocabulary, hidden]);
        }
        tensors
    }

    fn push(&mut self, name: String, kind: Kind, shape: &[usize]) {
        let shape = shape.iter().copied().map(Some).collect();
        self.list.push(Tensor { name, kind, shape });
    }

    fn float(&mut self, name: String, shape: &[usize]) {
        self.push(name, Kind::Float, shape);
    }

    /// A gated residual, or with `inject` false the mixer after the last layer.
    fn gated_residual(&mut self, config: &Config, prefix: &str, inject: bool) {
        let width = config.branches.saturating_mul(config.hidden);
        self.float(format!("{prefix}hc_norm.weight"), &[width]);
        self.float(format!("{prefix}input_mix_weight_down.weight"), &[config.rank, width]);
        self.float(format!("{prefix}input_mix_weight_up.weight"), &[width, config.rank]);
        if inject {
            self.float(format!("{prefix}block_inject_weight.weight"), &[config.branches, width]);
        }
    }

    fn gated_delta_net(&mut self, config: &Config, prefix: &str) {
        let hidden = config.hidden;
        let heads = config.linear_value_heads;
        let key = config.linear_key_heads.saturating_mul(config.linear_key_head_dim);
        let value = heads.saturating_mul(config.linear_value_head_dim);
        let mixed = key.saturating_mul(2).saturating_add(value);
        self.float(format!("{prefix}in_proj_qkv.weight"), &[mixed, hidden]);
        self.float(format!("{prefix}conv1d.weight"), &[mixed, 1, config.linear_kernel]);
        self.float(format!("{prefix}in_proj_z.weight"), &[value, hidden]);
        self.float(format!("{prefix}in_proj_a.weight"), &[heads, hidden]);
        self.float(format!("{prefix}in_proj_b.weight"), &[heads, hidden]);
        self.float(format!("{prefix}A_log"), &[heads]);
        self.float(format!("{prefix}dt_bias"), &[heads]);
        self.float(format!("{prefix}norm.weight"), &[config.linear_value_head_dim]);
        self.float(format!("{prefix}out_proj.weight"), &[hidden, value]);
    }

    fn sparse_attention(&mut self, config: &Config, prefix: &str) {
        let (hidden, head_dim) = (config.hidden, config.head_dim);
        let queries = config.heads.saturating_mul(head_dim);
        let keys = config.key_heads.saturating_mul(head_dim);
        self.float(format!("{prefix}q_proj.weight"), &[queries.saturating_mul(2), hidden]);
        self.float(format!("{prefix}k_proj.weight"), &[keys, hidden]);
        self.float(format!("{prefix}v_proj.weight"), &[keys, hidden]);
        self.float(format!("{prefix}o_proj.weight"), &[hidden, queries]);
        self.float(format!("{prefix}q_norm.weight"), &[head_dim]);
        self.float(format!("{prefix}k_norm.weight"), &[head_dim]);
        // The indexer's queries and its one key head in one matrix.
        let indexer = config.indexer_head_dim;
        let rows = config.indexer_heads.saturating_add(1).saturating_mul(indexer);
        self.float(format!("{prefix}indexer.index_qk_proj.weight"), &[rows, hidden]);
        self.float(format!("{prefix}indexer.q_layernorm.weight"), &[indexer]);
        self.float(format!("{prefix}indexer.k_layernorm.weight"), &[indexer]);
    }

    fn moe(&mut self, config: &Config, prefix: &str) {
        let (hidden, experts) = (config.hidden, config.experts);
        let (intermediate, shared) = (config.expert_intermediate, config.shared_intermediate);
        self.float(format!("{prefix}gate.weight"), &[experts, hidden]);
        self.float(
            format!("{prefix}experts.gate_up_proj"),
            &[experts, intermediate.saturating_mul(2), hidden],
        );
        self.float(format!("{prefix}experts.down_proj"), &[experts, hidden, intermediate]);
        self.float(format!("{prefix}shared_expert.gate_proj.weight"), &[shared, hidden]);
        self.float(format!("{prefix}shared_expert.up_proj.weight"), &[shared, hidden]);
        self.float(format!("{prefix}shared_expert.down_proj.weight"), &[hidden, shared]);
        self.float(format!("{prefix}shared_expert_gate.weight"), &[1, hidden]);
    }

    fn ngram(&mut self, config: &Config, prefix: &str) {
        let width = config.branches.saturating_mul(config.hidden);
        let embed = config.ngram_embed_dim;
        self.float(format!("{prefix}key_proj.weight"), &[width, embed]);
        self.float(format!("{prefix}value_proj.weight"), &[config.hidden, embed]);
        self.float(format!("{prefix}norm_key.weight"), &[width]);
        self.float(format!("{prefix}norm_query.weight"), &[width]);
        self.float(format!("{prefix}norm_conv.weight"), &[width]);
        self.float(format!("{prefix}conv1d.weight"), &[width, 1, config.ngram_kernel]);
        let hash = format!("{prefix}ple_embedding.");
        self.push(format!("{hash}layer_multipliers"), Kind::Int, &[config.ngram_size]);
        self.push(
            format!("{hash}ngram_heads_vocab_sizes"),
            Kind::Int,
            &[config.ngram_heads],
        );
        self.push(format!("{hash}ngram_heads_offsets"), Kind::Int, &[config.ngram_heads]);
        self.tables
            .push((format!("{hash}ngram_embedding.shard_"), embed / config.ngram_heads));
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
}

/// Checks the tensors of a checkpoint, given as their names, types and shapes, against `config`.
///
/// The tensors of the text model are checked in the order of the model, with the parts of the n-gram tables after
/// the others, and then the tensors that are left.
///
/// # Errors
///
/// Returns the first [`CheckpointError`]: a tensor of the text model that is missing or has another type or shape,
/// or else a tensor that is not one of the text model and is not skipped.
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
    let expected = Tensors::new(config);
    for tensor in &expected.list {
        left.take(&tensor.name, tensor.kind, &tensor.shape)?;
    }
    for (prefix, row) in &expected.tables {
        // The first part gives the number of rows of each part but the last, which has 1 to that number.
        let any = [None, Some(*row)];
        let first = left.take(&format!("{prefix}0.weight"), Kind::Float, &any)?;
        let full = [Some(first[0]), Some(*row)];
        for part in 1..config.ngram_parts {
            let name = format!("{prefix}{part}.weight");
            if part + 1 < config.ngram_parts {
                left.take(&name, Kind::Float, &full)?;
            } else {
                let last = left.take(&name, Kind::Float, &any)?;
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
