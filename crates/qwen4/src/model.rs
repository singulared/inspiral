//! The whole model: the token embedding, the layers and the output head.
//!
//! For the tokens of one sequence:
//!
//! 1. The stream starts as the embedding of each token in every branch ([`spread`]).
//! 2. Each layer changes the stream in three steps:
//!    - if the layer has an n-gram embedding, its output is added to the stream;
//!    - the gated residual of the attention reads the stream, the attention (Gated DeltaNet, or the sparse
//!      attention with the choice of its indexer) computes its output from what the gated residual read, and
//!      the gated residual adds the output to the stream;
//!    - the same with the gated residual of the mixture of experts and the mixture of experts.
//! 3. After the last layer, a mixer gives one vector of the hidden size for each token, and the output head
//!    multiplies it by its matrix. The result is the logits: one number for each token of the vocabulary.
//!
//! The model has no normalisation outside the parts, and the output head has no bias. The published model's
//! head has its own matrix; a model whose configuration ties the head to the embedding (`tie_word_embeddings`)
//! gives the matrix of the embedding as the head.
//!
//! The reference computes one whole sequence with no cache, and does not have the model's MTP layer. The token at
//! place `t` has the position `t`; only the sparse attention uses positions. transformers refuses an n-gram
//! embedding in a layer with the sparse attention, and the reference accepts it.
//!
//! # One layer at a time
//!
//! [`Model`] holds every part in memory. The published model does not fit in memory as `f32`, so [`logits_at`] takes
//! its parts from a [`LayerSource`] one layer at a time: the whole sequence goes through a layer, and the layer is
//! dropped before the next one comes. The source can read the next layer while the sequence goes through this one.
//! [`logits_at`] reads only the rows of the embedding that the tokens name, and the output head in blocks of rows.
//! It gives the logits of the chosen places only, so that the head multiplies only their vectors. Its results are
//! those of [`Model`] with the same parts, bit for bit. The same code computes each layer, and what it computes with
//! dot products, as the norms, it takes in standard layout, with a copy if it is given in another. Without ndarray's
//! `blas` feature, which this crate does not turn on, ndarray multiplies `f32` matrices with matrixmultiply, which adds
//! the products of each value in the same order for any number of rows, block of columns and layout. For the same
//! reason the parts can compute blocks of tokens on all cores and give the same bits. With a BLAS the last bits can
//! differ.
//!
//! # Retry rows
//!
//! A model can have two sets of experts, one of them with fewer bits. [`vectors_with_retry`] answers a question about
//! every token of a sequence in one pass: what does the model compute for token `t` if this token uses the second set
//! of experts, and the tokens before it used the first set?
//!
//! Each layer computes two rows for each token. The main row is the row of a usual pass, with the first set. The retry
//! row has the vector of the token in its own stream, and it reads the state that the main rows of the tokens before it
//! left: the state and the convolution of Gated DeltaNet, the keys and values of the sparse attention, the keys of the
//! indexer's blocks, and the convolution of the n-gram embedding. No other row reads a retry row. So retry row `t` has
//! the bits that row `t` has in a pass in which only token `t` uses the second set.

use std::array;
use std::convert::Infallible;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array2, ArrayView2, Axis, Slice};

use crate::gated_delta_net::GatedDeltaNet;
use crate::gated_residual::{GatedResidual, Mixer, spread};
use crate::moe::Moe;
use crate::ngram_embedding::NgramEmbedding;
use crate::parallel::product;
use crate::rows::Rows;
use crate::sparse_attention::{Indexer, SparseAttention};

/// The attention of a layer.
#[derive(Debug, Clone)]
pub enum Attention {
    /// Gated DeltaNet (`linear_attention` in the configuration, `linear_attn` in the model's files).
    GatedDeltaNet(GatedDeltaNet),
    /// The sparse attention (`full_attention` in the configuration, `self_attn` in the model's files).
    Sparse {
        /// The indexer, which chooses the tokens that each token attends to.
        indexer: Indexer,
        /// The attention over the chosen tokens.
        attention: SparseAttention,
    },
}

impl Attention {
    /// The hidden size of each part of the attention, with the part's name for a [`ModelError`].
    fn hidden_sizes(&self) -> Vec<(&'static str, usize)> {
        match self {
            Self::GatedDeltaNet(layer) => vec![("Gated DeltaNet", layer.hidden())],
            Self::Sparse { indexer, attention } => {
                vec![("indexer", indexer.hidden()), ("sparse attention", attention.hidden())]
            }
        }
    }
}

/// One layer of the model. The names in the model's files are relative to `model.layers.N.`. `T` is the type of
/// the n-gram table: a matrix in memory, or any other [`Rows`].
#[derive(Debug, Clone)]
pub struct Layer<T = Array2<f32>> {
    /// `ple`: the n-gram embedding, in the layers that have one. The configuration counts these layers from 1
    /// (`ple_layer_ids`).
    pub ngram: Option<NgramEmbedding<T>>,
    /// `attn_hyper_connection`: the gated residual of the attention.
    pub attention_residual: GatedResidual,
    /// `linear_attn` or `self_attn`: the attention.
    pub attention: Attention,
    /// `mlp_hyper_connection`: the gated residual of the mixture of experts.
    pub moe_residual: GatedResidual,
    /// `mlp`: the mixture of experts.
    pub moe: Moe,
}

impl<T: Rows> Layer<T> {
    /// Checks that each part has the hidden size and the number of branches of the model. `index` is the place of
    /// the layer, for the error.
    fn check(&self, index: usize, hidden: usize, branches: usize) -> Result<(), ModelError> {
        let check_branches = |part, found| {
            if found == branches {
                Ok(())
            } else {
                Err(ModelError::Branches {
                    layer: index,
                    part,
                    expected: branches,
                    found,
                })
            }
        };
        let layer = Some(index);
        if let Some(ngram) = &self.ngram {
            check_hidden(layer, "n-gram embedding", hidden, ngram.hidden())?;
            check_branches("n-gram embedding", ngram.branches())?;
        }
        let attention_residual = &self.attention_residual;
        check_hidden(
            layer,
            "gated residual of the attention",
            hidden,
            attention_residual.hidden(),
        )?;
        check_branches("gated residual of the attention", attention_residual.branches())?;
        for (part, found) in self.attention.hidden_sizes() {
            check_hidden(layer, part, hidden, found)?;
        }
        let moe_residual = &self.moe_residual;
        check_hidden(
            layer,
            "gated residual of the mixture of experts",
            hidden,
            moe_residual.hidden(),
        )?;
        check_branches("gated residual of the mixture of experts", moe_residual.branches())?;
        check_hidden(layer, "mixture of experts", hidden, self.moe.hidden())
    }

    /// Adds what the layer computes to the streams of one sequence. `streams[0]` has the main rows, and each other stream
    /// has retry rows. `experts` computes the output of the mixture of experts for each stream, from the number of the
    /// stream and the input.
    fn forward<const N: usize, E: From<T::Error>>(
        &self,
        streams: &mut [Array2<f32>; N],
        tokens: &[i64],
        mut experts: impl FnMut(usize, ArrayView2<'_, f32>) -> Result<Array2<f32>, E>,
    ) -> Result<(), E> {
        if let Some(ngram) = &self.ngram {
            let outputs = ngram.run(streams.each_ref().map(|stream| stream.view()), tokens)?;
            for (stream, output) in streams.iter_mut().zip(&outputs) {
                *stream += output;
            }
        }

        let reads = streams
            .each_ref()
            .map(|stream| self.attention_residual.read(stream.view()));
        let inputs = reads.each_ref().map(|read| read.input.view());
        let outputs = match &self.attention {
            Attention::GatedDeltaNet(attention) => attention.run(inputs),
            Attention::Sparse { indexer, attention } => {
                let selections = indexer.run(inputs);
                attention.run(inputs, selections.each_ref())
            }
        };
        for ((stream, read), output) in streams.iter_mut().zip(&reads).zip(&outputs) {
            read.add_output(stream, output.view());
        }

        for (number, stream) in streams.iter_mut().enumerate() {
            let read = self.moe_residual.read(stream.view());
            let output = experts(number, read.input.view())?;
            read.add_output(stream, output.view());
        }
        Ok(())
    }
}

/// The parts of a model.
#[derive(Debug, Clone)]
pub struct ModelParts {
    /// `model.embed_tokens.weight`, shape `[vocabulary, hidden]`.
    pub embedding: Array2<f32>,
    /// `model.layers`: the layers, in their order.
    pub layers: Vec<Layer>,
    /// `model.hyper_connection_mixer`: the mixer after the last layer.
    pub mixer: Mixer,
    /// `lm_head.weight`, shape `[outputs, hidden]`. In the model, `outputs` is the size of the vocabulary; the
    /// reference does not require it.
    pub head: Array2<f32>,
}

/// The reason why [`Model::new`] refused its parts.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ModelError {
    /// `embedding` has no rows or no columns.
    NoEmbedding,
    /// A part does not have the hidden size of `embedding`.
    Hidden {
        /// The layer of the part, or `None` for a part outside the layers.
        layer: Option<usize>,
        /// The part.
        part: &'static str,
        /// The number of columns of `embedding`.
        expected: usize,
        /// The hidden size of the part.
        found: usize,
    },
    /// A part does not have the number of branches of `mixer`.
    Branches {
        /// The layer of the part.
        layer: usize,
        /// The part.
        part: &'static str,
        /// The number of branches of `mixer`.
        expected: usize,
        /// The number of branches of the part.
        found: usize,
    },
}

impl Display for ModelError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let place = |layer: &Option<usize>| match layer {
            Some(layer) => format!(" of layer {layer}"),
            None => String::new(),
        };
        match self {
            Self::NoEmbedding => write!(f, "`embedding` has no rows or no columns"),
            Self::Hidden {
                layer,
                part,
                expected,
                found,
            } => write!(
                f,
                "the {part}{} has the hidden size {found}, expected {expected}",
                place(layer)
            ),
            Self::Branches {
                layer,
                part,
                expected,
                found,
            } => write!(
                f,
                "the {part} of layer {layer} has {found} branches, expected {expected}"
            ),
        }
    }
}

impl Error for ModelError {}

/// Checks that a part has the hidden size `expected`.
fn check_hidden(layer: Option<usize>, part: &'static str, expected: usize, found: usize) -> Result<(), ModelError> {
    if found == expected {
        Ok(())
    } else {
        Err(ModelError::Hidden {
            layer,
            part,
            expected,
            found,
        })
    }
}

/// The rows of the embedding of `tokens`.
///
/// # Panics
///
/// Panics if `tokens` is empty, or if a token is not in the vocabulary.
fn token_rows(tokens: &[i64], vocabulary: usize) -> Vec<usize> {
    assert!(!tokens.is_empty(), "a sequence has at least one token");
    tokens
        .iter()
        .map(|&token| {
            usize::try_from(token)
                .ok()
                .filter(|&row| row < vocabulary)
                .unwrap_or_else(|| panic!("the token {token} is not in the vocabulary"))
        })
        .collect()
}

/// The whole model.
#[derive(Debug, Clone)]
pub struct Model {
    parts: ModelParts,
}

impl Model {
    /// Checks that the parts have one hidden size and one number of branches.
    ///
    /// # Errors
    ///
    /// Returns a [`ModelError`] that names the part that does not fit.
    pub fn new(parts: ModelParts) -> Result<Self, ModelError> {
        let (vocabulary, hidden) = parts.embedding.dim();
        if vocabulary == 0 || hidden == 0 {
            return Err(ModelError::NoEmbedding);
        }
        check_hidden(None, "mixer", hidden, parts.mixer.hidden())?;
        check_hidden(None, "output head", hidden, parts.head.ncols())?;
        let branches = parts.mixer.branches();
        for (index, layer) in parts.layers.iter().enumerate() {
            layer.check(index, hidden, branches)?;
        }
        Ok(Self { parts })
    }

    /// The number of tokens of the vocabulary of the input.
    pub fn vocabulary(&self) -> usize {
        self.parts.embedding.nrows()
    }

    /// The hidden size.
    pub fn hidden(&self) -> usize {
        self.parts.embedding.ncols()
    }

    /// The number of branches of the stream.
    pub fn branches(&self) -> usize {
        self.parts.mixer.branches()
    }

    /// The layers.
    pub fn layers(&self) -> &[Layer] {
        &self.parts.layers
    }

    /// The stream before the first layer and after each layer, for the tokens of one sequence. Each stream has
    /// shape `[tokens, branches * hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if `tokens` is empty, or if a token is not in the vocabulary.
    pub fn streams(&self, tokens: &[i64]) -> Vec<Array2<f32>> {
        let mut streams = Vec::with_capacity(self.parts.layers.len() + 1);
        self.run(tokens, |stream| streams.push(stream.clone()));
        streams
    }

    /// What the mixer after the last layer gives to the output head, with shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if `tokens` is empty, or if a token is not in the vocabulary.
    pub fn mixed(&self, tokens: &[i64]) -> Array2<f32> {
        let stream = self.run(tokens, |_| ());
        self.parts.mixer.forward(stream.view())
    }

    /// The logits of each token, with shape `[tokens, rows of the output head]`.
    ///
    /// # Panics
    ///
    /// Panics if `tokens` is empty, or if a token is not in the vocabulary.
    pub fn logits(&self, tokens: &[i64]) -> Array2<f32> {
        product(self.mixed(tokens).view(), self.parts.head.view())
    }

    /// Computes the stream after the last layer. `each` sees the stream before the first layer and after each
    /// layer.
    fn run(&self, tokens: &[i64], mut each: impl FnMut(&Array2<f32>)) -> Array2<f32> {
        let rows = token_rows(tokens, self.vocabulary());
        let embedding = self.parts.embedding.select(Axis(0), &rows);
        let mut streams = [spread(embedding.view(), self.branches())];
        each(&streams[0]);
        for layer in &self.parts.layers {
            let Ok(()) = layer.forward(&mut streams, tokens, |_, x| Ok::<_, Infallible>(layer.moe.forward(x)));
            each(&streams[0]);
        }
        let [stream] = streams;
        stream
    }
}

/// The parts of a model for [`logits_at`] and [`vectors`], which take the layers one at a time.
pub trait LayerSource {
    /// The matrices of which a pass reads some rows: the embedding, the output head and the n-gram tables.
    type Rows: Rows;
    /// The error of a read, or of a part that does not fit the others.
    type Error: From<<Self::Rows as Rows>::Error> + From<ModelError>;

    /// `model.embed_tokens.weight`, shape `[vocabulary, hidden]`.
    fn embedding(&self) -> &Self::Rows;

    /// The number of layers.
    fn layers(&self) -> usize;

    /// Layer `index`, which is below [`LayerSource::layers`]. A pass asks for the layers in their order,
    /// each once, and drops a layer before it asks for the next one. So a source can start to read layer
    /// `index + 1` before it returns layer `index`.
    ///
    /// # Errors
    ///
    /// Returns the error of a read, or of a part that the source could not make from what it read.
    fn layer(&mut self, index: usize) -> Result<Layer<Self::Rows>, Self::Error>;

    /// `model.hyper_connection_mixer`: the mixer after the last layer.
    fn mixer(&self) -> &Mixer;

    /// `lm_head.weight`, shape `[outputs, hidden]`: the output head, or the embedding for a head tied to it.
    fn head(&self) -> &Self::Rows;
}

/// The number of rows of the output head that [`logits_at`] reads at a time: 64 MiB as `f32` at the published
/// hidden size.
const HEAD_BLOCK: usize = 8192;

/// The logits of the tokens of one sequence at the places `positions`, from parts that `source` gives one layer at
/// a time. Row `i` of the result, of shape `[positions.len(), rows of the output head]`, is the logits of the token
/// at place `positions[i]`; `positions` may name a place more than once, in any order. The result is that of
/// [`Model::logits`] with the same parts, at the same places, bit for bit without a BLAS (see
/// [One layer at a time](self#one-layer-at-a-time)).
///
/// # Errors
///
/// Returns the first error of `source`, or a [`ModelError`] for a part that does not have the hidden size of the
/// embedding or the number of branches of the mixer.
///
/// # Panics
///
/// Panics if `tokens` is empty, if a token is not in the vocabulary, or if a position is not below the number of
/// tokens.
pub fn logits_at<S: LayerSource>(source: &mut S, tokens: &[i64], positions: &[usize]) -> Result<Array2<f32>, S::Error> {
    if let Some(&position) = positions.iter().find(|&&position| position >= tokens.len()) {
        panic!(
            "the position {position} is not below the number of tokens, {}",
            tokens.len()
        );
    }

    let mut streams = streams(source, &[tokens], |_, layer, x| Ok(layer.moe.forward(x)))?;
    let [stream] = streams.remove(0);
    // The mixer mixes the branches of each token apart from the others, so it needs only the chosen tokens.
    let stream = stream.select(Axis(0), positions);
    let mixed = source.mixer().forward(stream.view());
    Ok(head_logits(mixed.view(), source.head(), HEAD_BLOCK)?)
}

/// The place of a mixture of experts in a pass of [`vectors`] or [`vectors_with_retry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    /// The layer.
    pub layer: usize,
    /// The sequence, as its place in the list of sequences.
    pub sequence: usize,
    /// Whether the rows are retry rows.
    pub retry: bool,
}

/// For each of `sequences`, the vectors that the output head reads: one row of the hidden size for each token. The
/// logits of a token are the output head times its vector.
///
/// All the sequences go through a layer before `source` gives the next one, so a layer is read once for all of them.
/// The streams of all of them are in memory. `experts` computes the output of each mixture of experts, of shape
/// `[tokens, hidden]`, from the layer and the input. With `|_, layer, x| Ok(layer.moe.forward(x))` the vectors are
/// those of the model, and a caller can also compute with other experts, or keep what the router chose.
///
/// # Errors
///
/// Returns the first error of `source` or of `experts`, or a [`ModelError`] as [`logits_at`] does.
///
/// # Panics
///
/// Panics if a sequence is empty, if a token is not in the vocabulary, or if `experts` gives another shape.
pub fn vectors<S: LayerSource>(
    source: &mut S,
    sequences: &[&[i64]],
    experts: impl FnMut(Place, &Layer<S::Rows>, ArrayView2<'_, f32>) -> Result<Array2<f32>, S::Error>,
) -> Result<Vec<Array2<f32>>, S::Error> {
    let vectors = run(source, sequences, experts)?;
    Ok(vectors.into_iter().map(|[vectors]| vectors).collect())
}

/// As [`vectors`], with a second array for each sequence: the vectors of its retry rows. Retry row `t` is the vector
/// that token `t` has if `experts` computes the retry rows for that token only, and the main rows for the tokens before
/// it (see [the module](self)). `experts` is called for the main rows of a sequence, and then for its retry rows.
///
/// # Errors
///
/// Returns the errors of [`vectors`].
///
/// # Panics
///
/// Panics as [`vectors`] does.
pub fn vectors_with_retry<S: LayerSource>(
    source: &mut S,
    sequences: &[&[i64]],
    experts: impl FnMut(Place, &Layer<S::Rows>, ArrayView2<'_, f32>) -> Result<Array2<f32>, S::Error>,
) -> Result<Vec<[Array2<f32>; 2]>, S::Error> {
    run(source, sequences, experts)
}

/// The vectors of the main rows of each of `sequences`, and `N - 1` times those of its retry rows.
fn run<S: LayerSource, const N: usize>(
    source: &mut S,
    sequences: &[&[i64]],
    experts: impl FnMut(Place, &Layer<S::Rows>, ArrayView2<'_, f32>) -> Result<Array2<f32>, S::Error>,
) -> Result<Vec<[Array2<f32>; N]>, S::Error> {
    let streams = streams(source, sequences, experts)?;
    let mixer = source.mixer();
    Ok(streams
        .into_iter()
        .map(|streams: [_; N]| streams.map(|stream| mixer.forward(stream.view())))
        .collect())
}

/// The streams of each of `sequences` after the last layer: the main rows, and `N - 1` times the retry rows.
fn streams<S: LayerSource, const N: usize>(
    source: &mut S,
    sequences: &[&[i64]],
    mut experts: impl FnMut(Place, &Layer<S::Rows>, ArrayView2<'_, f32>) -> Result<Array2<f32>, S::Error>,
) -> Result<Vec<[Array2<f32>; N]>, S::Error> {
    let (vocabulary, hidden) = source.embedding().size();
    if vocabulary == 0 || hidden == 0 {
        return Err(ModelError::NoEmbedding.into());
    }
    let branches = source.mixer().branches();
    check_hidden(None, "mixer", hidden, source.mixer().hidden())?;
    check_hidden(None, "output head", hidden, source.head().size().1)?;
    let mut all = Vec::with_capacity(sequences.len());
    for tokens in sequences {
        let embedding = source.embedding().gather(&token_rows(tokens, vocabulary))?;
        let stream = spread(embedding.view(), branches);
        all.push(array::from_fn(|_| stream.clone()));
    }
    for index in 0..source.layers() {
        let layer = source.layer(index)?;
        layer.check(index, hidden, branches)?;
        for (sequence, (streams, tokens)) in all.iter_mut().zip(sequences).enumerate() {
            layer.forward(streams, tokens, |number, x| {
                let place = Place {
                    layer: index,
                    sequence,
                    retry: number > 0,
                };
                experts(place, &layer, x)
            })?;
        }
    }
    Ok(all)
}

/// `mixed` times the transpose of `head`, which [`Rows`] gives `block` rows at a time.
fn head_logits<H: Rows>(mixed: ArrayView2<'_, f32>, head: &H, block: usize) -> Result<Array2<f32>, H::Error> {
    let outputs = head.size().0;
    let mut logits = Array2::<f32>::zeros((mixed.nrows(), outputs));
    for first in (0..outputs).step_by(block) {
        let end = outputs.min(first + block);
        let indices: Vec<usize> = (first..end).collect();
        let rows = head.gather(&indices)?;
        logits
            .slice_axis_mut(Axis(1), Slice::from(first..end))
            .assign(&product(mixed, rows.view()));
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, Axis, Slice};

    use super::head_logits;

    #[test]
    fn the_head_in_blocks_gives_the_product_with_the_whole_head() {
        // 300 values a row, more than one block of matrixmultiply's depth, so a sum whose order changed with the
        // blocks or with the number of rows would round differently.
        let value =
            |seed: usize| move |(row, column): (usize, usize)| ((row * 301 + column + seed) as f32 * 0.37).sin();
        let mixed = Array2::from_shape_fn((3, 300), value(0));
        let head = Array2::from_shape_fn((7, 300), value(1));
        let whole = mixed.dot(&head.t());
        for block in [1, 3, 7, 8] {
            let Ok(logits) = head_logits(mixed.view(), &head, block);
            assert_eq!(logits, whole, "blocks of {block} rows");
        }
        for (row, whole) in whole.rows().into_iter().enumerate() {
            let Ok(logits) = head_logits(mixed.slice_axis(Axis(0), Slice::from(row..row + 1)), &head, 3);
            assert_eq!(logits.row(0), whole, "row {row} alone");
        }
    }
}
