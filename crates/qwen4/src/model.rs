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

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array2, Axis};

use crate::gated_delta_net::GatedDeltaNet;
use crate::gated_residual::{GatedResidual, Mixer, spread};
use crate::moe::Moe;
use crate::ngram_embedding::NgramEmbedding;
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

/// One layer of the model. The names in the model's files are relative to `model.layers.N.`.
#[derive(Debug, Clone)]
pub struct Layer {
    /// `ple`: the n-gram embedding, in the layers that have one. The configuration counts these layers from 1
    /// (`ple_layer_ids`).
    pub ngram: Option<NgramEmbedding>,
    /// `attn_hyper_connection`: the gated residual of the attention.
    pub attention_residual: GatedResidual,
    /// `linear_attn` or `self_attn`: the attention.
    pub attention: Attention,
    /// `mlp_hyper_connection`: the gated residual of the mixture of experts.
    pub moe_residual: GatedResidual,
    /// `mlp`: the mixture of experts.
    pub moe: Moe,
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
        let check_hidden = |layer, part, found| {
            if found == hidden {
                Ok(())
            } else {
                Err(ModelError::Hidden {
                    layer,
                    part,
                    expected: hidden,
                    found,
                })
            }
        };
        check_hidden(None, "mixer", parts.mixer.hidden())?;
        check_hidden(None, "output head", parts.head.ncols())?;

        let branches = parts.mixer.branches();
        let check_branches = |layer, part, found| {
            if found == branches {
                Ok(())
            } else {
                Err(ModelError::Branches {
                    layer,
                    part,
                    expected: branches,
                    found,
                })
            }
        };
        for (index, layer) in parts.layers.iter().enumerate() {
            let attention_residual = &layer.attention_residual;
            let moe_residual = &layer.moe_residual;
            if let Some(ngram) = &layer.ngram {
                check_hidden(Some(index), "n-gram embedding", ngram.hidden())?;
                check_branches(index, "n-gram embedding", ngram.branches())?;
            }
            check_hidden(
                Some(index),
                "gated residual of the attention",
                attention_residual.hidden(),
            )?;
            check_branches(index, "gated residual of the attention", attention_residual.branches())?;
            for (part, found) in layer.attention.hidden_sizes() {
                check_hidden(Some(index), part, found)?;
            }
            check_hidden(
                Some(index),
                "gated residual of the mixture of experts",
                moe_residual.hidden(),
            )?;
            check_branches(
                index,
                "gated residual of the mixture of experts",
                moe_residual.branches(),
            )?;
            check_hidden(Some(index), "mixture of experts", layer.moe.hidden())?;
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
        self.mixed(tokens).dot(&self.parts.head.t())
    }

    /// Computes the stream after the last layer. `each` sees the stream before the first layer and after each
    /// layer.
    fn run(&self, tokens: &[i64], mut each: impl FnMut(&Array2<f32>)) -> Array2<f32> {
        assert!(!tokens.is_empty(), "a sequence has at least one token");
        let rows: Vec<usize> = tokens
            .iter()
            .map(|&token| {
                usize::try_from(token)
                    .ok()
                    .filter(|&row| row < self.vocabulary())
                    .unwrap_or_else(|| panic!("the token {token} is not in the vocabulary"))
            })
            .collect();
        let embedding = self.parts.embedding.select(Axis(0), &rows);
        let mut stream = spread(embedding.view(), self.branches());
        each(&stream);

        for layer in &self.parts.layers {
            if let Some(ngram) = &layer.ngram {
                stream += &ngram.forward(stream.view(), tokens);
            }

            let read = layer.attention_residual.read(stream.view());
            let output = match &layer.attention {
                Attention::GatedDeltaNet(attention) => attention.forward(read.input.view()),
                Attention::Sparse { indexer, attention } => {
                    let selection = indexer.select(read.input.view());
                    attention.forward(read.input.view(), &selection)
                }
            };
            read.add_output(&mut stream, output.view());

            let read = layer.moe_residual.read(stream.view());
            let output = layer.moe.forward(read.input.view());
            read.add_output(&mut stream, output.view());

            each(&stream);
        }
        stream
    }
}
