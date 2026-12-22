//! The sparse attention of every fourth layer, and the indexer that chooses what each token attends to.
//!
//! # The indexer
//!
//! The sequence is cut into blocks of `block` tokens, from its start. For a token `t`, the candidates are the
//! complete blocks that end at `t` or before it.
//!
//! 1. `qk · x` holds the queries of the indexer's heads and then one key, for each token.
//! 2. The key of a block is the mean of the keys of its tokens.
//! 3. Each query and each block key is normalised and then rotated ([`Rope`]): a query at the position of its
//!    token, a block key at the position of the block's first token.
//! 4. The score of a block for a token is the sum over the heads of `max(0, query · block key)`.
//! 5. The token attends to the `budget / block` candidates with the largest scores, or to all candidates if they
//!    are fewer. It also attends to the tokens after the last complete block, up to itself.
//!
//! So a token that ends a block attends to itself only if its own block is chosen.
//!
//! A score is exactly 0 when no head has a product above 0; with random parameters that is about one candidate in
//! `2^heads`. When such candidates are at the edge of the choice, transformers gives no fixed order for them, and
//! the reference takes the lower block numbers. The two can then choose different blocks.
//!
//! # The attention
//!
//! 1. `q · x` holds, for each head, a query and then an output gate of the same size. `k · x` and `v · x` hold the
//!    keys and the values of the key heads. The query heads are split evenly between the key heads: head `h` reads
//!    key head `h / (heads / key_heads)`.
//! 2. Each query and each key is normalised and then rotated at the position of its token.
//! 3. The weights of a head are the softmax of `query · key / sqrt(head_dim)` over the tokens that the indexer
//!    chose. The head's result is the weighted sum of their values, multiplied by `sigmoid(gate)`.
//! 4. The results of all heads go through `o`.
//!
//! A normalisation here divides a vector by `sqrt(mean of squares + norm_eps)` and multiplies it by `1 + weight`.
//!
//! The reference computes one whole sequence of text tokens with no tokens before it. It has no cache for a
//! sequence that is given in parts and no attention mask. All arithmetic is in `f32`.

use std::array;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis, Slice};

use crate::parallel::{in_parallel, product};
use crate::rope::Rope;
use crate::shape::{Expected, fits};

/// The reason why [`Indexer::new`] or [`SparseAttention::new`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseAttentionError {
    /// A parameter does not have the shape that the other parameters require.
    Shape {
        /// The field of [`IndexerWeights`] or [`SparseAttentionWeights`].
        name: &'static str,
        /// The shape that the other parameters require. `None` stands for a size that this parameter itself gives.
        expected: Vec<Option<usize>>,
        /// The shape of the parameter.
        found: Vec<usize>,
    },
    /// The head size, which is the length of `q_norm`, is 0.
    NoHeadSize,
    /// The rows of a parameter are not a positive multiple of the size that one head needs, or `qk` has the rows
    /// of its key only.
    Rows {
        /// The field of [`IndexerWeights`] or [`SparseAttentionWeights`].
        name: &'static str,
        /// The number of rows of the parameter.
        rows: usize,
        /// The number of rows of one head.
        of_one_head: usize,
    },
    /// The number of heads is not a multiple of the number of key heads.
    KeyHeads {
        /// The number of heads, from the shape of `q`.
        heads: usize,
        /// The number of key heads, from the shape of `k`.
        key_heads: usize,
    },
    /// `block` is 0, or `budget` is not a positive multiple of `block`.
    Budget {
        /// The block size given.
        block: usize,
        /// The budget given.
        budget: usize,
    },
    /// `norm_eps` is not a finite number above 0.
    NormEps,
    /// The rotation needs more values than a head has.
    Rope {
        /// The number of values that rotate.
        dims: usize,
        /// The head size.
        head_dim: usize,
    },
}

impl Display for SparseAttentionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { name, expected, found } => {
                write!(f, "`{name}` has shape {found:?}, expected {}", Expected(expected))
            }
            Self::NoHeadSize => write!(f, "`q_norm` has a length of 0"),
            Self::Rows {
                name,
                rows,
                of_one_head,
            } => write!(
                f,
                "`{name}` has {rows} rows, expected a positive multiple of {of_one_head}"
            ),
            Self::KeyHeads { heads, key_heads } => {
                write!(f, "{heads} heads are not a multiple of {key_heads} key heads")
            }
            Self::Budget { block, budget } => {
                write!(
                    f,
                    "the budget {budget} is not a positive multiple of the block size {block}"
                )
            }
            Self::NormEps => write!(f, "norm_eps is not a finite number above 0"),
            Self::Rope { dims, head_dim } => write!(f, "{dims} values rotate, but a head has {head_dim}"),
        }
    }
}

impl Error for SparseAttentionError {}

fn check_shape(name: &'static str, found: &[usize], expected: &[Option<usize>]) -> Result<(), SparseAttentionError> {
    if fits(found, expected) {
        Ok(())
    } else {
        Err(SparseAttentionError::Shape {
            name,
            expected: expected.to_vec(),
            found: found.to_vec(),
        })
    }
}

/// The number of heads in a parameter with `rows` rows, where one head has `of_one_head` rows.
fn heads_in(name: &'static str, rows: usize, of_one_head: usize) -> Result<usize, SparseAttentionError> {
    if rows == 0 || !rows.is_multiple_of(of_one_head) {
        return Err(SparseAttentionError::Rows {
            name,
            rows,
            of_one_head,
        });
    }
    Ok(rows / of_one_head)
}

fn check_common(norm_eps: f32, rope: &Rope, head_dim: usize) -> Result<(), SparseAttentionError> {
    if !(norm_eps.is_finite() && norm_eps > 0.0) {
        return Err(SparseAttentionError::NormEps);
    }
    if rope.dims() > head_dim {
        return Err(SparseAttentionError::Rope {
            dims: rope.dims(),
            head_dim,
        });
    }
    Ok(())
}

/// The parameters of one indexer. The names in the model's files are relative to the indexer
/// (`…layers.N.self_attn.indexer.`).
#[derive(Debug, Clone)]
pub struct IndexerWeights {
    /// `index_qk_proj.weight`, shape `[(heads + 1) * head_dim, hidden]`.
    pub qk: Array2<f32>,
    /// `q_layernorm.weight`, shape `[head_dim]`.
    pub q_norm: Array1<f32>,
    /// `k_layernorm.weight`, shape `[head_dim]`.
    pub k_norm: Array1<f32>,
}

/// The values of the configuration that the shapes of the indexer's parameters do not give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexerConfig {
    /// The number of tokens in a block (`indexer_compress_ratio`).
    pub block: usize,
    /// The number of tokens in the blocks that a token may choose (`indexer_budget`). It must be a multiple of
    /// `block`.
    pub budget: usize,
    /// The epsilon of the normalisations (`rms_norm_eps`). It must be finite and above 0.
    pub norm_eps: f32,
}

/// The tokens that each token of a sequence attends to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    /// For each token, the tokens that it attends to.
    ///
    /// [`Indexer::select`] gives the tokens of the chosen blocks, largest score first, and then the tokens after
    /// the last complete block. It orders equal scores by block number. This rule is the reference's own:
    /// transformers gives no fixed order for equal scores.
    pub tokens: Vec<Vec<usize>>,
}

/// The indexer of one sparse attention layer.
#[derive(Debug, Clone)]
pub struct Indexer {
    weights: IndexerWeights,
    config: IndexerConfig,
    rope: Rope,
    heads: usize,
}

impl Indexer {
    /// Makes an indexer from its parameters, its configuration and the rotation of the layer's attention.
    pub fn new(weights: IndexerWeights, config: IndexerConfig, rope: Rope) -> Result<Self, SparseAttentionError> {
        let head_dim = weights.q_norm.len();
        if head_dim == 0 {
            return Err(SparseAttentionError::NoHeadSize);
        }
        check_shape("k_norm", weights.k_norm.shape(), &[Some(head_dim)])?;
        // One of the heads in `qk` is the key, so the parameter must have two heads or more.
        let heads = heads_in("qk", weights.qk.nrows(), head_dim)? - 1;
        if heads == 0 {
            return Err(SparseAttentionError::Rows {
                name: "qk",
                rows: head_dim,
                of_one_head: head_dim,
            });
        }
        let IndexerConfig {
            block,
            budget,
            norm_eps,
        } = config;
        if block == 0 || budget == 0 || !budget.is_multiple_of(block) {
            return Err(SparseAttentionError::Budget { block, budget });
        }
        check_common(norm_eps, &rope, head_dim)?;
        Ok(Self {
            weights,
            config,
            rope,
            heads,
        })
    }

    /// The size of the hidden state.
    pub fn hidden(&self) -> usize {
        self.weights.qk.ncols()
    }

    /// Chooses the tokens that each token attends to. `x` has shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size.
    pub fn select(&self, x: ArrayView2<'_, f32>) -> Selection {
        let [selection] = self.run([x]);
        selection
    }

    /// The choice for the vectors `xs[0]`, and for each other array the choices of its rows as retry rows: a token has
    /// its vector from that array, and the tokens before it have theirs from `xs[0]` (see [`crate::model`]).
    pub(crate) fn run<const N: usize>(&self, xs: [ArrayView2<'_, f32>; N]) -> [Selection; N] {
        let tokens = xs[0].nrows();
        for x in &xs {
            assert_eq!(x.ncols(), self.hidden(), "the hidden size of `x`");
            assert_eq!(x.nrows(), tokens, "the tokens of the retry rows");
        }
        let IndexerConfig {
            block,
            budget,
            norm_eps,
        } = self.config;
        let weights = &self.weights;
        let head_dim = weights.q_norm.len();
        let split = self.heads * head_dim;

        let projected = xs.map(|x| product(x, weights.qk.view()));
        // The key of a block: the mean of its tokens' keys, with the key of its last token from `own`.
        let keys = projected[0].slice_axis(Axis(1), Slice::from(split..));
        let mean = |number: usize, own: ArrayView1<'_, f32>, index: usize| {
            let before = number * block..(number + 1) * block - 1;
            let of_block = before.map(|token| keys[[token, index]]).chain([own[index]]);
            of_block.fold(0.0, |sum, key| sum + key) / block as f32
        };
        let block_keys = Array2::from_shape_fn((tokens / block, head_dim), |(number, index)| {
            mean(number, keys.row((number + 1) * block - 1), index)
        });
        let block_keys = prepared(block_keys.view(), 1, &weights.k_norm, norm_eps, &self.rope, |number| {
            number * block
        });

        array::from_fn(|which| {
            let (queries, own_keys) = projected[which].view().split_at(Axis(1), split);
            let queries = prepared(queries, self.heads, &weights.q_norm, norm_eps, &self.rope, |token| {
                token
            });
            let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); tokens];
            in_parallel(chosen.iter_mut().enumerate().collect(), |(token, chosen)| {
                let candidates = (token + 1) / block;
                // The last token of a block is in the block's key, so a retry row has a key of its own for that block.
                let own_block = (which > 0 && (token + 1).is_multiple_of(block)).then(|| {
                    let number = candidates - 1;
                    let key =
                        Array2::from_shape_fn((1, head_dim), |(_, index)| mean(number, own_keys.row(token), index));
                    prepared(key.view(), 1, &weights.k_norm, norm_eps, &self.rope, |_| number * block)
                });
                let scores: Vec<f32> = (0..candidates)
                    .map(|number| {
                        let key = match &own_block {
                            Some(key) if number + 1 == candidates => key.index_axis(Axis(0), 0),
                            _ => block_keys.index_axis(Axis(0), number),
                        };
                        let of_heads = queries.index_axis(Axis(0), token).dot(&key.index_axis(Axis(0), 0));
                        of_heads.iter().map(|score| score.max(0.0)).sum()
                    })
                    .collect();
                let mut order: Vec<usize> = (0..candidates).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                order.truncate(budget / block);
                let of_blocks = order
                    .into_iter()
                    .flat_map(|number| number * block..(number + 1) * block);
                *chosen = of_blocks.chain(candidates * block..=token).collect();
            });
            Selection { tokens: chosen }
        })
    }
}

/// The parameters of one attention. The names in the model's files are relative to the attention
/// (`…layers.N.self_attn.`).
#[derive(Debug, Clone)]
pub struct SparseAttentionWeights {
    /// `q_proj.weight`, shape `[heads * 2 * head_dim, hidden]`.
    pub q: Array2<f32>,
    /// `k_proj.weight`, shape `[key_heads * head_dim, hidden]`.
    pub k: Array2<f32>,
    /// `v_proj.weight`, shape `[key_heads * head_dim, hidden]`.
    pub v: Array2<f32>,
    /// `o_proj.weight`, shape `[hidden, heads * head_dim]`.
    pub o: Array2<f32>,
    /// `q_norm.weight`, shape `[head_dim]`.
    pub q_norm: Array1<f32>,
    /// `k_norm.weight`, shape `[head_dim]`.
    pub k_norm: Array1<f32>,
}

/// One sparse attention, without its indexer.
#[derive(Debug, Clone)]
pub struct SparseAttention {
    weights: SparseAttentionWeights,
    norm_eps: f32,
    rope: Rope,
    heads: usize,
    key_heads: usize,
}

impl SparseAttention {
    /// Makes an attention from its parameters, the epsilon of its normalisations (`rms_norm_eps`, finite and above
    /// 0) and its rotation.
    pub fn new(weights: SparseAttentionWeights, norm_eps: f32, rope: Rope) -> Result<Self, SparseAttentionError> {
        let head_dim = weights.q_norm.len();
        if head_dim == 0 {
            return Err(SparseAttentionError::NoHeadSize);
        }
        let hidden = weights.q.ncols();
        check_shape("k_norm", weights.k_norm.shape(), &[Some(head_dim)])?;
        let heads = heads_in("q", weights.q.nrows(), 2 * head_dim)?;
        check_shape("k", weights.k.shape(), &[None, Some(hidden)])?;
        let key_heads = heads_in("k", weights.k.nrows(), head_dim)?;
        check_shape("v", weights.v.shape(), &[Some(key_heads * head_dim), Some(hidden)])?;
        check_shape("o", weights.o.shape(), &[Some(hidden), Some(heads * head_dim)])?;
        if !heads.is_multiple_of(key_heads) {
            return Err(SparseAttentionError::KeyHeads { heads, key_heads });
        }
        check_common(norm_eps, &rope, head_dim)?;
        Ok(Self {
            weights,
            norm_eps,
            rope,
            heads,
            key_heads,
        })
    }

    /// The size of the hidden state.
    pub fn hidden(&self) -> usize {
        self.weights.q.ncols()
    }

    /// Computes the attention's output for the tokens of one sequence. `x` and the result have shape
    /// `[tokens, hidden]`. `selection` gives the tokens that each token attends to; their order changes only the
    /// rounding of the result. A token that attends to no token gets an output of zero.
    ///
    /// The function does not require that a token attends only to itself and to tokens before it. A token that
    /// is named twice counts twice.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size, if `selection` does not have one entry for
    /// each token, or if it names a token that the sequence does not have.
    pub fn forward(&self, x: ArrayView2<'_, f32>, selection: &Selection) -> Array2<f32> {
        let [output] = self.run([x], [selection]);
        output
    }

    /// The output for the vectors `xs[0]`, and for each other array the outputs of its rows as retry rows: a token has
    /// its vector from that array, and the other tokens have theirs from `xs[0]` (see [`crate::model`]). Each array
    /// has its own selection.
    pub(crate) fn run<const N: usize>(
        &self,
        xs: [ArrayView2<'_, f32>; N],
        selections: [&Selection; N],
    ) -> [Array2<f32>; N] {
        let tokens = xs[0].nrows();
        for (x, selection) in xs.iter().zip(selections) {
            assert_eq!(x.ncols(), self.hidden(), "the hidden size of `x`");
            assert_eq!(x.nrows(), tokens, "the tokens of the retry rows");
            assert_eq!(
                selection.tokens.len(),
                tokens,
                "the selection's entries and the tokens of `x`"
            );
            if let Some(token) = selection.tokens.iter().flatten().find(|&&token| token >= tokens) {
                panic!("the selection names token {token}, but the sequence has {tokens} tokens");
            }
        }
        let weights = &self.weights;
        let head_dim = weights.q_norm.len();
        let heads_per_key_head = self.heads / self.key_heads;

        let keys = xs.map(|x| {
            let keys = product(x, weights.k.view());
            prepared(
                keys.view(),
                self.key_heads,
                &weights.k_norm,
                self.norm_eps,
                &self.rope,
                |token| token,
            )
        });
        let values = xs.map(|x| product(x, weights.v.view()));

        array::from_fn(|which| {
            let queries_and_gates = product(xs[which], weights.q.view());
            let mut gated = Array2::<f32>::zeros((tokens, self.heads * head_dim));
            let rows = gated.outer_iter_mut().zip(&selections[which].tokens).enumerate();
            in_parallel(rows.collect(), |(token, (mut gated, attended))| {
                if attended.is_empty() {
                    return;
                }
                // The array that has the key and the value of a token.
                let source = |other: usize| if other == token { which } else { 0 };
                for head in 0..self.heads {
                    let key_head = head / heads_per_key_head;
                    let row = queries_and_gates.row(token);
                    let query_and_gate =
                        row.slice_axis(Axis(0), Slice::from(head * 2 * head_dim..(head + 1) * 2 * head_dim));
                    let (query, gate) = query_and_gate.split_at(Axis(0), head_dim);
                    let mut query = normalised(query, &weights.q_norm, self.norm_eps);
                    self.rope
                        .rotate(query.as_slice_mut().expect("a new array is contiguous"), token);

                    let scores: Vec<f32> = attended
                        .iter()
                        .map(|&other| {
                            let keys = keys[source(other)].index_axis(Axis(0), other);
                            query.dot(&keys.index_axis(Axis(0), key_head))
                        })
                        .map(|score| score / (head_dim as f32).sqrt())
                        .collect();
                    // The softmax of the scores. No exponent is above 0.
                    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|score| (score - largest).exp()).collect();
                    let sum: f32 = exps.iter().sum();

                    let mut result = Array1::<f32>::zeros(head_dim);
                    for (&other, exp) in attended.iter().zip(exps) {
                        let value = values[source(other)].row(other);
                        let value =
                            value.slice_axis(Axis(0), Slice::from(key_head * head_dim..(key_head + 1) * head_dim));
                        result.scaled_add(exp / sum, &value);
                    }
                    let start = head * head_dim;
                    for (index, (&result, &gate)) in result.iter().zip(&gate).enumerate() {
                        gated[start + index] = result * sigmoid(gate);
                    }
                }
            });
            product(gated.view(), weights.o.view())
        })
    }
}

/// Splits each row of `rows` into `heads` vectors, normalises each vector and rotates it at the position that
/// `position` gives for the row. The result has shape `[rows, heads, head_dim]`.
fn prepared(
    rows: ArrayView2<'_, f32>,
    heads: usize,
    weight: &Array1<f32>,
    norm_eps: f32,
    rope: &Rope,
    position: impl Fn(usize) -> usize,
) -> Array3<f32> {
    let head_dim = weight.len();
    let mut out = Array3::zeros((rows.nrows(), heads, head_dim));
    for (number, row) in rows.outer_iter().enumerate() {
        for head in 0..heads {
            let vector = row.slice_axis(Axis(0), Slice::from(head * head_dim..(head + 1) * head_dim));
            let mut vector = normalised(vector, weight, norm_eps);
            rope.rotate(
                vector.as_slice_mut().expect("a new array is contiguous"),
                position(number),
            );
            out.index_axis_mut(Axis(0), number).row_mut(head).assign(&vector);
        }
    }
    out
}

/// `v` divided by `sqrt(mean of squares + norm_eps)` and multiplied by `1 + weight`.
fn normalised(v: ArrayView1<'_, f32>, weight: &Array1<f32>, norm_eps: f32) -> Array1<f32> {
    let scale = 1.0 / (v.dot(&v) / v.len() as f32 + norm_eps).sqrt();
    (&v * scale) * (weight + 1.0)
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, array};

    use super::{
        Indexer, IndexerConfig, IndexerWeights, Selection, SparseAttention, SparseAttentionError,
        SparseAttentionWeights, sigmoid,
    };
    use crate::rope::Rope;

    /// One head of size 1 and hidden size 2: the query of a token is the sign of `x[0]`, its key is `x[1]`.
    fn indexer(budget: usize) -> Indexer {
        let weights = IndexerWeights {
            qk: array![[1.0, 0.0], [0.0, 1.0]],
            q_norm: Array1::zeros(1),
            k_norm: Array1::zeros(1),
        };
        let config = IndexerConfig {
            block: 2,
            budget,
            norm_eps: 1e-6,
        };
        Indexer::new(weights, config, Rope::new(0, 10000.0)).unwrap()
    }

    /// Three blocks of two tokens. The keys of the blocks have the signs +, - and +.
    fn sequence() -> Array2<f32> {
        array![
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0]
        ]
    }

    #[test]
    fn a_token_attends_to_the_best_block_and_to_the_tokens_after_the_last_block() {
        let chosen = indexer(2).select(sequence().view());
        // Token 3 ends block 1, but block 0 has the larger score, so token 3 does not attend to itself.
        // Token 5 has a negative query, so only block 1 has a score above 0.
        let expected: [&[usize]; 6] = [&[0], &[0, 1], &[0, 1, 2], &[0, 1], &[0, 1, 4], &[2, 3]];
        assert_eq!(chosen.tokens, expected);
    }

    #[test]
    fn equal_scores_are_ordered_by_block_number() {
        let chosen = indexer(4).select(sequence().view());
        // For token 5, blocks 0 and 2 have a score of 0.
        assert_eq!(chosen.tokens[5], [2, 3, 0, 1]);
        assert_eq!(chosen.tokens[3], [0, 1, 2, 3]);
    }

    /// One head of size 1 and hidden size 3: the query and the key are the sign of `x[0]`, the value is `x[1]`
    /// and the gate is `x[2]`.
    fn weights() -> SparseAttentionWeights {
        SparseAttentionWeights {
            q: array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            k: array![[1.0, 0.0, 0.0]],
            v: array![[0.0, 1.0, 0.0]],
            o: array![[1.0], [0.0], [0.0]],
            q_norm: Array1::zeros(1),
            k_norm: Array1::zeros(1),
        }
    }

    fn attention() -> SparseAttention {
        SparseAttention::new(weights(), 1e-6, Rope::new(0, 10000.0)).unwrap()
    }

    #[test]
    fn the_output_is_the_gated_mean_of_the_chosen_values() {
        let x = array![[-1.0, 2.0, 0.0], [1.0, 4.0, 1.0]];
        let selection = |tokens: [&[usize]; 2]| Selection {
            tokens: tokens.iter().map(|row| row.to_vec()).collect(),
        };
        let y = attention().forward(x.view(), &selection([&[0], &[0, 1]]));
        // Token 0 reads its own value. Token 1 has the scores -1 and 1 for the two keys.
        let weight = 1.0 / (1.0 + (-2.0f32).exp());
        assert!((y[[0, 0]] - 2.0 * sigmoid(0.0)).abs() < 1e-5, "{y}");
        assert!(
            (y[[1, 0]] - (2.0 * (1.0 - weight) + 4.0 * weight) * sigmoid(1.0)).abs() < 1e-5,
            "{y}"
        );
        assert_eq!(y.column(1), array![0.0, 0.0]);

        // The order of the chosen tokens does not change the result, and no chosen token gives zero.
        let other = attention().forward(x.view(), &selection([&[], &[1, 0]]));
        assert_eq!(other[[0, 0]], 0.0);
        assert!((other[[1, 0]] - y[[1, 0]]).abs() < 1e-6);
    }

    #[test]
    fn refuses_wrong_shapes_and_values() {
        let refused = |change: fn(&mut SparseAttentionWeights), expected: SparseAttentionError| {
            let mut wrong = weights();
            change(&mut wrong);
            let error = SparseAttention::new(wrong, 1e-6, Rope::new(0, 10000.0)).unwrap_err();
            assert_eq!(error, expected);
        };
        let shape = |name, expected: &[Option<usize>], found: &[usize]| SparseAttentionError::Shape {
            name,
            expected: expected.to_vec(),
            found: found.to_vec(),
        };
        refused(|w| w.q_norm = Array1::zeros(0), SparseAttentionError::NoHeadSize);
        refused(|w| w.k_norm = Array1::zeros(2), shape("k_norm", &[Some(1)], &[2]));
        refused(
            |w| w.q = Array2::zeros((3, 3)),
            SparseAttentionError::Rows {
                name: "q",
                rows: 3,
                of_one_head: 2,
            },
        );
        refused(|w| w.k = Array2::zeros((1, 2)), shape("k", &[None, Some(3)], &[1, 2]));
        refused(
            |w| w.v = Array2::zeros((2, 3)),
            shape("v", &[Some(1), Some(3)], &[2, 3]),
        );
        refused(
            |w| w.v = Array2::zeros((1, 2)),
            shape("v", &[Some(1), Some(3)], &[1, 2]),
        );
        refused(
            |w| w.o = Array2::zeros((3, 2)),
            shape("o", &[Some(3), Some(1)], &[3, 2]),
        );
        refused(
            |w| w.o = Array2::zeros((2, 1)),
            shape("o", &[Some(3), Some(1)], &[2, 1]),
        );
        // A hidden size of 0 read from `q` is still the size the others must have.
        refused(|w| w.q = Array2::zeros((2, 0)), shape("k", &[None, Some(0)], &[1, 3]));
        let wrong = SparseAttentionWeights {
            k: Array2::zeros((1, 2)),
            ..weights()
        };
        assert_eq!(
            SparseAttention::new(wrong, 1e-6, Rope::new(0, 10000.0))
                .unwrap_err()
                .to_string(),
            "`k` has shape [1, 2], expected [_, 3]"
        );
        refused(
            |w| {
                w.q = Array2::zeros((6, 3));
                w.k = Array2::zeros((2, 3));
                w.v = Array2::zeros((2, 3));
                w.o = Array2::zeros((3, 3));
            },
            SparseAttentionError::KeyHeads { heads: 3, key_heads: 2 },
        );
        for norm_eps in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let error = SparseAttention::new(weights(), norm_eps, Rope::new(0, 10000.0)).unwrap_err();
            assert_eq!(error, SparseAttentionError::NormEps);
        }
        assert_eq!(
            SparseAttention::new(weights(), 1e-6, Rope::new(1, 10000.0)).unwrap_err(),
            SparseAttentionError::Rope { dims: 2, head_dim: 1 }
        );
    }

    #[test]
    fn the_indexer_refuses_wrong_shapes_and_budgets() {
        let weights = || IndexerWeights {
            qk: array![[1.0, 0.0], [0.0, 1.0]],
            q_norm: Array1::zeros(1),
            k_norm: Array1::zeros(1),
        };
        let config = |block, budget| IndexerConfig {
            block,
            budget,
            norm_eps: 1e-6,
        };
        let rope = || Rope::new(0, 10000.0);
        for (block, budget) in [(0, 4), (2, 0), (2, 3)] {
            assert_eq!(
                Indexer::new(weights(), config(block, budget), rope()).unwrap_err(),
                SparseAttentionError::Budget { block, budget }
            );
        }
        let mut only_a_key = weights();
        only_a_key.qk = Array2::zeros((1, 2));
        assert_eq!(
            Indexer::new(only_a_key, config(2, 2), rope()).unwrap_err(),
            SparseAttentionError::Rows {
                name: "qk",
                rows: 1,
                of_one_head: 1
            }
        );
        let mut wrong_k_norm = weights();
        wrong_k_norm.k_norm = Array1::zeros(2);
        assert_eq!(
            Indexer::new(wrong_k_norm, config(2, 2), rope()).unwrap_err(),
            SparseAttentionError::Shape {
                name: "k_norm",
                expected: vec![Some(1)],
                found: vec![2]
            }
        );
        let mut no_head_size = weights();
        no_head_size.q_norm = Array1::zeros(0);
        assert_eq!(
            Indexer::new(no_head_size, config(2, 2), rope()).unwrap_err(),
            SparseAttentionError::NoHeadSize
        );
    }

    #[test]
    fn no_tokens_give_no_output() {
        let chosen = indexer(2).select(Array2::zeros((0, 2)).view());
        assert!(chosen.tokens.is_empty());
        assert_eq!(attention().forward(Array2::zeros((0, 3)).view(), &chosen).dim(), (0, 3));
    }

    #[test]
    #[should_panic(expected = "the selection's entries and the tokens")]
    fn forward_refuses_a_selection_with_too_few_entries() {
        attention().forward(Array2::zeros((1, 3)).view(), &Selection { tokens: Vec::new() });
    }

    #[test]
    #[should_panic(expected = "names token 1")]
    fn forward_refuses_an_unknown_token() {
        let selection = Selection { tokens: vec![vec![1]] };
        attention().forward(Array2::zeros((1, 3)).view(), &selection);
    }
}
