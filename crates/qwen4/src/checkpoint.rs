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
//!
//! # Reading the model
//!
//! [`CheckpointSource`] opens a model in a directory as the published one is, checks it, and gives its parts to
//! [`crate::model::logits_at`] one layer at a time. The embedding, the output head and each n-gram table are
//! [`CheckpointRows`]: matrices of which a pass reads only the rows that it needs. The values are converted to `f32`
//! as they are read, so the results are those of the same model in memory.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::path::Path;
use std::sync::Arc;

use inspiral_loader::{Checkpoint, Dtype, LoaderError, Pending, Span, SpanBytes, Tensor, f32s, i64s};
use ndarray::{Array, Array2, Array3, ArrayD, Axis, Dimension, IxDyn};

use crate::config::{AttentionKind, Config, ConfigError};
use crate::gated_delta_net::{GatedDeltaNet, GatedDeltaNetWeights};
use crate::gated_residual::{GatedResidual, Mixer, MixerWeights};
use crate::model::{Attention, Layer, LayerSource, ModelError};
use crate::moe::{Moe, MoeWeights};
use crate::ngram_embedding::{NgramEmbedding, NgramHash, NgramHashWeights, NgramLayerWeights};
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

/// The prefix of the names of the parts of the n-gram table of a layer, before the number of the part.
fn table_prefix(layer: &str) -> String {
    format!("{layer}ple.ple_embedding.ngram_embedding.shard_")
}

/// The tensors of the text model, in the order of the model, with their parts of the n-gram tables apart.
#[derive(Default)]
struct Tensors {
    list: Vec<Entry>,
    /// For each layer with an n-gram embedding: the prefix of its table's parts and the size of a row.
    tables: Vec<(String, usize)>,
}

impl Tensors {
    fn new(config: &Config) -> Self {
        let mut tensors = Self::default();
        let hidden = config.hidden;
        tensors.float(embedding_name(), &[config.vocabulary, hidden]);
        for index in 0..config.layers.len() {
            tensors.layer(config, index);
        }
        tensors.gated_residual(config, &mixer_prefix(), false);
        if !config.tied_head {
            tensors.float(HEAD.to_owned(), &[config.vocabulary, hidden]);
        }
        tensors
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

    /// The n-gram embedding of the layer whose names start with `layer`.
    fn ngram(&mut self, config: &Config, layer: &str) {
        let prefix = format!("{layer}ple.");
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
        self.tables.push((table_prefix(layer), embed / config.ngram_heads));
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
#[derive(Debug, Clone)]
pub struct CheckpointRows {
    checkpoint: Arc<Checkpoint>,
    parts: Vec<Tensor>,
    /// The number of rows of each part but the last, which may have fewer.
    part_rows: usize,
    rows: usize,
    width: usize,
}

impl CheckpointRows {
    /// The tensors `names` of `checkpoint`, which [`check`] took as a matrix or as the parts of a table.
    fn new(checkpoint: &Arc<Checkpoint>, names: &[String]) -> Self {
        let parts: Vec<Tensor> = names
            .iter()
            .map(|name| checkpoint.tensor(name).expect("the checkpoint was checked").clone())
            .collect();
        Self {
            checkpoint: Arc::clone(checkpoint),
            part_rows: parts[0].rows(),
            rows: parts.iter().map(Tensor::rows).sum(),
            width: parts[0].shape()[1],
            parts,
        }
    }
}

impl Rows for CheckpointRows {
    type Error = LoaderError;

    fn size(&self) -> (usize, usize) {
        (self.rows, self.width)
    }

    fn gather(&self, indices: &[usize]) -> Result<Array2<f32>, LoaderError> {
        // Runs of rows that follow one another in one part: (part, first row, rows).
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for &index in indices {
            assert!(
                index < self.rows,
                "the row {index} is not below the number of rows, {}",
                self.rows
            );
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
        let mut values = Vec::with_capacity(indices.len() * self.width);
        for (&(part, ..), bytes) in runs.iter().zip(bytes.iter()) {
            values.extend(f32s(self.parts[part].dtype(), bytes)?);
        }
        Ok(Array2::from_shape_vec((indices.len(), self.width), values).expect("each row has `width` values"))
    }
}

/// The name of the index of a checkpoint in shards.
const INDEX: &str = "model.safetensors.index.json";

/// The name of a checkpoint in one file.
const SINGLE: &str = "model.safetensors";

/// A model in a directory, as the published model is: `config.json`, and the checkpoint in shards with
/// `model.safetensors.index.json` or in one file `model.safetensors`. It gives the parts to [`crate::model::logits_at`]
/// one layer at a time.
///
/// A layer is read whole but for its n-gram table, from which a pass reads only the rows that its tokens name.
/// When [`LayerSource::layer`] gives layer `i`, the read of layer `i + 1` has started, so it goes on while the
/// caller computes with layer `i`. With `pread`, where io_uring cannot be used, the checkpoint reads one request at
/// a time, so the rows that the n-gram table of layer `i` gives wait until layer `i + 1` is read. The values are
/// converted to `f32` when the layer is made. The embedding and the output head are read by rows, and the mixer
/// after the last layer is read when the model opens.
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
        let checkpoint = Arc::new(Checkpoint::open(path)?);
        let tensors = checkpoint
            .tensors()
            .map(|(name, tensor)| (name, tensor.dtype(), tensor.shape()));
        check(&config, tensors)?;

        let embedding = CheckpointRows::new(&checkpoint, &[embedding_name()]);
        let head = if config.tied_head {
            embedding.clone()
        } else {
            CheckpointRows::new(&checkpoint, &[HEAD.to_owned()])
        };
        let mut tensors = Tensors::default();
        tensors.gated_residual(&config, &mixer_prefix(), false);
        let bytes = read(&checkpoint, &tensors.list)?.wait()?;
        let mut values = Values::new(&checkpoint, &tensors.list, &bytes)?;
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

    /// The tensors of layer `index` but the parts of its n-gram table.
    fn tensors(&self, index: usize) -> Tensors {
        let mut tensors = Tensors::default();
        tensors.layer(&self.config, index);
        tensors
    }

    /// Makes layer `index` from the bytes of its tensors.
    fn make(&self, index: usize, bytes: &SpanBytes) -> Result<Layer<CheckpointRows>, SourceError> {
        let config = &self.config;
        let tensors = self.tensors(index);
        let mut values = Values::new(&self.checkpoint, &tensors.list, bytes)?;
        let layer = layer_prefix(index);
        let kind = &config.layers[index];

        let ngram = if kind.ngram {
            let prefix = format!("{layer}ple.");
            let names: Vec<String> = (0..config.ngram_parts)
                .map(|part| format!("{}{part}.weight", table_prefix(&layer)))
                .collect();
            let hash = NgramHashWeights {
                multipliers: values.i64s(&format!("{prefix}ple_embedding.layer_multipliers")),
                sizes: values.i64s(&format!("{prefix}ple_embedding.ngram_heads_vocab_sizes")),
                offsets: values.i64s(&format!("{prefix}ple_embedding.ngram_heads_offsets")),
                table: CheckpointRows::new(&self.checkpoint, &names),
            };
            let hash = NgramHash::new(hash, config.end_of_sequence).map_err(|error| part(&prefix, error))?;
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
        let shared_scale: Array2<f32> = values.f32s(&format!("{prefix}shared_expert_gate.weight"));
        let weights = MoeWeights {
            router: values.f32s(&format!("{prefix}gate.weight")),
            gate_up: values.f32s(&format!("{prefix}experts.gate_up_proj")),
            down: values.f32s(&format!("{prefix}experts.down_proj")),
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

/// Starts to read the whole tensors `list` of `checkpoint`, in one request.
fn read(checkpoint: &Checkpoint, list: &[Entry]) -> Result<Pending, LoaderError> {
    let spans: Vec<Span> = list
        .iter()
        .map(|entry| Span::whole(checkpoint.tensor(&entry.name).expect("the checkpoint was checked")))
        .collect();
    checkpoint.read(&spans)
}

/// A tensor's values.
enum Value {
    F32(ArrayD<f32>),
    I64(ArrayD<i64>),
}

/// The values of the tensors that a read gave, by name. A part takes each tensor once.
struct Values(BTreeMap<String, Value>);

impl Values {
    /// The values of the tensors `list` of `checkpoint`, from `bytes`, the bytes that [`read`] gave for them.
    fn new(checkpoint: &Checkpoint, list: &[Entry], bytes: &SpanBytes) -> Result<Self, LoaderError> {
        let mut values = BTreeMap::new();
        for (entry, bytes) in list.iter().zip(bytes.iter()) {
            let tensor = checkpoint.tensor(&entry.name).expect("the checkpoint was checked");
            let shape = IxDyn(tensor.shape());
            let value = match entry.kind {
                Kind::Float => {
                    Value::F32(ArrayD::from_shape_vec(shape, f32s(tensor.dtype(), bytes)?).expect("checked"))
                }
                Kind::Int => Value::I64(ArrayD::from_shape_vec(shape, i64s(tensor.dtype(), bytes)?).expect("checked")),
            };
            values.insert(entry.name.clone(), value);
        }
        Ok(Self(values))
    }

    /// Takes the `f32` tensor `name`, with the number of dimensions that [`check`] checked.
    fn f32s<D: Dimension>(&mut self, name: &str) -> Array<f32, D> {
        match self.0.remove(name) {
            Some(Value::F32(values)) => values.into_dimensionality().expect("the checkpoint was checked"),
            _ => panic!("`{name}` is not an `f32` tensor of the read"),
        }
    }

    /// Takes the `i64` tensor `name`, with the number of dimensions that [`check`] checked.
    fn i64s<D: Dimension>(&mut self, name: &str) -> Array<i64, D> {
        match self.0.remove(name) {
            Some(Value::I64(values)) => values.into_dimensionality().expect("the checkpoint was checked"),
            _ => panic!("`{name}` is not an `i64` tensor of the read"),
        }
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
