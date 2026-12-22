//! The n-gram embedding: a layer that adds to the stream what a hash of the last few token ids selects from a
//! table. The model's files call it `ple`.
//!
//! The configuration names the layers that have it, counted from 1 (`ple_layer_ids`): the published model's `[2]`
//! is `layers.1`. It runs first in its layer, before the gated residual of the attention, and its output is added
//! to the stream ([`crate::gated_residual`]) as it is.
//!
//! # The hash
//!
//! An n-gram of size `s` at token `t` is the tokens `t`, `t - 1`, … `t - s + 1`. A token before the start of the
//! sequence counts as the padding token, which is the end-of-sequence token of the configuration. An n-gram also
//! does not reach across an end of a sequence inside the input: when one of its tokens before `t` is the
//! end-of-sequence token, every token before that one counts as the padding token too. The token `t` itself may
//! be the end-of-sequence token and still has the tokens before it.
//!
//! 1. The hash of the n-gram is the exclusive or of `token[t - j] * multipliers[j]` for `j` below `s`. The
//!    products are in 64 bits with a sign and keep their low bits when they are too large. The model's
//!    multipliers are small enough that no product of a token of its vocabulary is too large.
//! 2. The sizes are 2 to `ngram_size`, and each size has the same number of heads. Head `h` has its own part of
//!    the table, with `sizes[h]` rows from row `offsets[h]`. It takes the row `offsets[h] + hash mod sizes[h]`
//!    of the n-gram of its size, where `mod` gives a result that is not negative.
//! 3. The embedding of the token is the rows of all heads, one after the other.
//!
//! # The layer
//!
//! With `e` the embedding of a token, and the stream of `branches` vectors of the hidden size:
//!
//! 1. `q` is the stream, normalised. `k` is `key · e`, which has the width of the stream, normalised.
//! 2. For each branch, `d = q · k / sqrt(hidden)` over the values of the branch, and
//!    `gate = sigmoid(sign(d) * sqrt(|d|))`.
//! 3. `x` holds `gate * (value · e)` in each branch, with the gate of that branch.
//! 4. `n` is `x`, normalised. A causal convolution over the tokens, with one filter for each value and no mixing
//!    between the values, reads `n` at the token itself and at every `ngram_size`-th token before it:
//!    `c[t] = Σ conv[kernel - 1 - j] * n[t - j * ngram_size]` for `j` below `kernel`. Tokens before the start
//!    count as zero.
//! 5. The output is `x + silu(c)`.
//!
//! A normalisation here divides each branch by `sqrt(mean of its squares + norm_eps)` and multiplies the whole by
//! `1 + weight`.
//!
//! The reference computes one whole sequence with no tokens before it and has no cache. It has no mask for
//! padding tokens either: every token of the input is a token of the sequence. All arithmetic of the layer is in
//! `f32`.
//!
//! # The table
//!
//! The layer reads only the rows of the table that the hash names, so the table is any [`Rows`]: a matrix in
//! memory, which is the default, or the table of a checkpoint ([`crate::checkpoint::CheckpointRows`]), which the
//! published files hold in parts (`shard_N`). With a table that reads from files, [`NgramHash::embed`] and
//! [`NgramEmbedding::forward`] return the error of a read; with a matrix in memory they cannot fail.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array1, Array2, ArrayView2, Axis, Zip};

use crate::parallel::{ROWS, in_parallel, product};
use crate::rows::Rows;

/// The reason why [`NgramHash::new`] or [`NgramEmbedding::new`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NgramEmbeddingError {
    /// A parameter does not have the shape that the other parameters require.
    Shape {
        /// The field of [`NgramHashWeights`] or [`NgramLayerWeights`].
        name: &'static str,
        /// The shape that the other parameters require.
        expected: Vec<usize>,
        /// The shape of the parameter.
        found: Vec<usize>,
    },
    /// There are fewer than 2 multipliers, so there is no n-gram size.
    NgramSize {
        /// The number of multipliers.
        multipliers: usize,
    },
    /// The number of heads is not a positive multiple of the number of n-gram sizes.
    Heads {
        /// The number of heads, from the length of `sizes`.
        heads: usize,
        /// The number of n-gram sizes, which is the number of multipliers less 1.
        ngram_sizes: usize,
    },
    /// The part of the table that a head names is empty or is not inside the table.
    Part {
        /// The head.
        head: usize,
        /// The first row of its part.
        offset: i64,
        /// The number of rows of its part.
        size: i64,
        /// The number of rows of the table.
        rows: usize,
    },
    /// A size of the layer is 0: `table` has no columns, or `conv` has no taps.
    Empty {
        /// The field of [`NgramHashWeights`] or [`NgramLayerWeights`].
        name: &'static str,
    },
    /// The length of `query_norm` is not a positive multiple of the number of branches, or there are no branches.
    Branches {
        /// The length of `query_norm`.
        width: usize,
        /// The number of branches given.
        branches: usize,
    },
    /// `norm_eps` is not a finite number above 0.
    NormEps,
}

impl Display for NgramEmbeddingError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { name, expected, found } => write!(f, "`{name}` has shape {found:?}, expected {expected:?}"),
            Self::NgramSize { multipliers } => write!(f, "{multipliers} multipliers, expected 2 or more"),
            Self::Heads { heads, ngram_sizes } => write!(
                f,
                "{heads} heads are not a positive multiple of {ngram_sizes} n-gram sizes"
            ),
            Self::Part {
                head,
                offset,
                size,
                rows,
            } => write!(
                f,
                "head {head} has {size} rows from row {offset}, which is not a part of a table of {rows} rows"
            ),
            Self::Empty { name } => write!(f, "`{name}` has a size of 0"),
            Self::Branches { width, branches } => write!(
                f,
                "the length {width} of `query_norm` is not a positive multiple of {branches} branches"
            ),
            Self::NormEps => write!(f, "norm_eps is not a finite number above 0"),
        }
    }
}

impl Error for NgramEmbeddingError {}

fn check_shape(name: &'static str, found: &[usize], expected: &[usize]) -> Result<(), NgramEmbeddingError> {
    if found == expected {
        Ok(())
    } else {
        Err(NgramEmbeddingError::Shape {
            name,
            expected: expected.to_vec(),
            found: found.to_vec(),
        })
    }
}

/// The table of the n-gram embedding and the integers of its hash. The names in the model's files are relative
/// to `…layers.N.ple.ple_embedding.`.
#[derive(Debug, Clone)]
pub struct NgramHashWeights<T = Array2<f32>> {
    /// `layer_multipliers`, shape `[ngram_size]`.
    pub multipliers: Array1<i64>,
    /// `ngram_heads_vocab_sizes`, shape `[heads]`: the number of rows of each head's part of the table.
    pub sizes: Array1<i64>,
    /// `ngram_heads_offsets`, shape `[heads]`: the first row of each head's part of the table.
    pub offsets: Array1<i64>,
    /// `ngram_embedding.weight`, shape `[rows, head_dim]`. The published files hold it in parts
    /// (`ngram_embedding.shard_N.weight`). It may have more rows than the parts of the heads use.
    pub table: T,
}

/// The hash of the n-gram embedding, with its table.
#[derive(Debug, Clone)]
pub struct NgramHash<T = Array2<f32>> {
    weights: NgramHashWeights<T>,
    padding: i64,
    heads_per_size: usize,
}

impl<T: Rows> NgramHash<T> {
    /// Checks the parameters against each other. `padding` is the end-of-sequence token (`eos_token_id`): it
    /// stands for the tokens before the start of a sequence, and it ends a sequence inside the input.
    ///
    /// # Errors
    ///
    /// Returns a [`NgramEmbeddingError`] that names what does not fit.
    pub fn new(weights: NgramHashWeights<T>, padding: i64) -> Result<Self, NgramEmbeddingError> {
        let multipliers = weights.multipliers.len();
        if multipliers < 2 {
            return Err(NgramEmbeddingError::NgramSize { multipliers });
        }
        let ngram_sizes = multipliers - 1;
        let heads = weights.sizes.len();
        if heads == 0 || !heads.is_multiple_of(ngram_sizes) {
            return Err(NgramEmbeddingError::Heads { heads, ngram_sizes });
        }
        check_shape("offsets", weights.offsets.shape(), &[heads])?;
        let (rows, head_dim) = weights.table.size();
        if head_dim == 0 {
            return Err(NgramEmbeddingError::Empty { name: "table" });
        }
        for (head, (&offset, &size)) in weights.offsets.iter().zip(&weights.sizes).enumerate() {
            let inside = offset >= 0
                && size > 0
                && offset
                    .checked_add(size)
                    .is_some_and(|end| usize::try_from(end).is_ok_and(|end| end <= rows));
            if !inside {
                return Err(NgramEmbeddingError::Part {
                    head,
                    offset,
                    size,
                    rows,
                });
            }
        }
        Ok(Self {
            weights,
            padding,
            heads_per_size: heads / ngram_sizes,
        })
    }

    /// The largest size of an n-gram.
    pub fn ngram_size(&self) -> usize {
        self.weights.multipliers.len()
    }

    /// The number of heads.
    pub fn heads(&self) -> usize {
        self.weights.sizes.len()
    }

    /// The table.
    pub fn table(&self) -> &T {
        &self.weights.table
    }

    /// The size of the embedding of a token: the number of heads times the number of columns of the table.
    pub fn embed_dim(&self) -> usize {
        self.heads() * self.weights.table.size().1
    }

    /// The rows of the table that each head takes for each token. The result has shape `[tokens, heads]`.
    pub fn rows(&self, tokens: &[i64]) -> Array2<usize> {
        let weights = &self.weights;
        let mut rows = Array2::<usize>::zeros((tokens.len(), self.heads()));
        for (token, mut rows) in rows.rows_mut().into_iter().enumerate() {
            // After step `j`, `hash` is the hash of the n-gram of size `j + 1`.
            let mut hash = 0_i64;
            // Whether the n-gram reached the start of the sequence, or the end of a sequence before this one.
            let mut padded = false;
            for (j, &multiplier) in weights.multipliers.iter().enumerate() {
                padded |= j > token;
                let id = if padded { self.padding } else { tokens[token - j] };
                padded |= j > 0 && id == self.padding;
                hash ^= id.wrapping_mul(multiplier);
                if j == 0 {
                    continue;
                }
                let first = (j - 1) * self.heads_per_size;
                for head in first..first + self.heads_per_size {
                    // `new` checked that the part of the head is inside the table, so the row fits a `usize`.
                    let row = weights.offsets[head] + hash.rem_euclid(weights.sizes[head]);
                    rows[head] = usize::try_from(row).expect("the row is inside the table");
                }
            }
        }
        rows
    }

    /// The embedding of each token. The result has shape `[tokens, embed_dim]`: the rows of the heads of each
    /// token, one after the other.
    ///
    /// # Errors
    ///
    /// Returns the error of the table's read.
    pub fn embed(&self, tokens: &[i64]) -> Result<Array2<f32>, T::Error> {
        let rows = self.rows(tokens);
        // `rows` is in standard layout, so its values are the heads of each token in turn.
        let rows: Vec<usize> = rows.iter().copied().collect();
        let embedding = self.weights.table.gather(&rows)?;
        let embedding = embedding
            .into_shape_clone((tokens.len(), self.embed_dim()))
            .expect("the table gives one row of `head_dim` values for each head of each token");
        Ok(embedding)
    }
}

/// The parameters of the layer, without the hash. The names in the model's files are relative to
/// `…layers.N.ple.`. `width` is `branches * hidden`, and `embed` is [`NgramHash::embed_dim`].
#[derive(Debug, Clone)]
pub struct NgramLayerWeights {
    /// `key_proj.weight`, shape `[width, embed]`.
    pub key: Array2<f32>,
    /// `value_proj.weight`, shape `[hidden, embed]`.
    pub value: Array2<f32>,
    /// `norm_key.weight`, shape `[width]`.
    pub key_norm: Array1<f32>,
    /// `norm_query.weight`, shape `[width]`.
    pub query_norm: Array1<f32>,
    /// `norm_conv.weight`, shape `[width]`.
    pub conv_norm: Array1<f32>,
    /// `conv1d.weight` without its middle dimension of size 1, shape `[width, kernel]`. The last tap is for the
    /// token itself.
    pub conv: Array2<f32>,
}

/// The values of the configuration that the layer needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgramEmbeddingConfig {
    /// The number of branches of the stream (`hc_count`). The shapes of the parameters must agree with it.
    /// transformers refuses 1; the reference accepts it.
    pub branches: usize,
    /// The epsilon of the normalisations (`rms_norm_eps`). It must be finite and above 0.
    pub norm_eps: f32,
}

/// The n-gram embedding of one layer.
#[derive(Debug, Clone)]
pub struct NgramEmbedding<T = Array2<f32>> {
    hash: NgramHash<T>,
    weights: NgramLayerWeights,
    config: NgramEmbeddingConfig,
}

impl<T: Rows> NgramEmbedding<T> {
    /// Checks the shapes of the parameters against each other, against the hash and against the configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`NgramEmbeddingError`] that names what does not fit.
    pub fn new(
        hash: NgramHash<T>,
        weights: NgramLayerWeights,
        config: NgramEmbeddingConfig,
    ) -> Result<Self, NgramEmbeddingError> {
        let width = weights.query_norm.len();
        let branches = config.branches;
        if branches == 0 || width == 0 || !width.is_multiple_of(branches) {
            return Err(NgramEmbeddingError::Branches { width, branches });
        }
        if !(config.norm_eps.is_finite() && config.norm_eps > 0.0) {
            return Err(NgramEmbeddingError::NormEps);
        }
        let embed = hash.embed_dim();
        check_shape("key", weights.key.shape(), &[width, embed])?;
        check_shape("value", weights.value.shape(), &[width / branches, embed])?;
        check_shape("key_norm", weights.key_norm.shape(), &[width])?;
        check_shape("conv_norm", weights.conv_norm.shape(), &[width])?;
        // `conv` gives the size of the kernel itself, so only its first size can be wrong.
        let kernel = weights.conv.ncols();
        check_shape("conv", weights.conv.shape(), &[width, kernel])?;
        if kernel == 0 {
            return Err(NgramEmbeddingError::Empty { name: "conv" });
        }
        Ok(Self { hash, weights, config })
    }

    /// The hash of the layer.
    pub fn hash(&self) -> &NgramHash<T> {
        &self.hash
    }

    /// The number of branches of the stream.
    pub fn branches(&self) -> usize {
        self.config.branches
    }

    /// The hidden size.
    pub fn hidden(&self) -> usize {
        self.weights.query_norm.len() / self.config.branches
    }

    /// Computes what the layer adds to the stream, for the tokens of one sequence. `stream` and the result have
    /// shape `[tokens, branches * hidden]`, and `tokens` holds the token ids of the same sequence. The stream
    /// does not change; the caller adds the result to it.
    ///
    /// # Errors
    ///
    /// Returns the error of the table's read.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `stream` is not `branches * hidden`, or if `stream` and `tokens` do not
    /// have the same number of tokens.
    pub fn forward(&self, stream: ArrayView2<'_, f32>, tokens: &[i64]) -> Result<Array2<f32>, T::Error> {
        let [output] = self.run([stream], tokens)?;
        Ok(output)
    }

    /// The output for the stream `streams[0]`, and for each other stream the outputs of its rows as retry rows: a token
    /// has its row from that stream, and the tokens before it have theirs from `streams[0]` (see [`crate::model`]).
    pub(crate) fn run<const N: usize>(
        &self,
        streams: [ArrayView2<'_, f32>; N],
        tokens: &[i64],
    ) -> Result<[Array2<f32>; N], T::Error> {
        let weights = &self.weights;
        for stream in &streams {
            assert_eq!(stream.ncols(), weights.query_norm.len(), "the width of `stream`");
            assert_eq!(stream.nrows(), tokens.len(), "the tokens of `stream` and of `tokens`");
        }
        let embedding = self.hash.embed(tokens)?;
        let keys = product(embedding.view(), weights.key.view());
        let values = product(embedding.view(), weights.value.view());
        let gated = streams.map(|stream| self.gated(stream, &keys, &values));
        // The convolution reads the tokens before a token from the main stream.
        let past = gated[0][1].clone();
        Ok(gated.map(|[x, n]| self.convolved(x, &past, &n)))
    }

    /// Steps 1 to 3, and the normalisation of step 4: the value of each token in each branch, multiplied by the gate of
    /// the branch, and the same normalised.
    fn gated(&self, stream: ArrayView2<'_, f32>, keys: &Array2<f32>, values: &Array2<f32>) -> [Array2<f32>; 2] {
        let weights = &self.weights;
        let hidden = self.hidden();
        let mut x = Array2::<f32>::zeros(stream.dim());
        let mut n = Array2::<f32>::zeros(stream.dim());
        let blocks = stream
            .axis_chunks_iter(Axis(0), ROWS)
            .zip(keys.axis_chunks_iter(Axis(0), ROWS))
            .zip(values.axis_chunks_iter(Axis(0), ROWS))
            .zip(x.axis_chunks_iter_mut(Axis(0), ROWS))
            .zip(n.axis_chunks_iter_mut(Axis(0), ROWS));
        let norm_eps = self.config.norm_eps;
        let normalised = |values, weight| normalised(values, weight, hidden, norm_eps);
        in_parallel(blocks.collect(), |((((stream, keys), values), mut x), mut n)| {
            // In standard layout, as in `Mixer::normalised`, so that the rounding does not depend on the layout of
            // `stream`.
            let queries = normalised(stream.as_standard_layout().into_owned(), &weights.query_norm);
            let keys = normalised(keys.to_owned(), &weights.key_norm);
            let products = Zip::from(&queries).and(&keys).map_collect(|&query, &key| query * key);
            for ((mut x, products), value) in x.rows_mut().into_iter().zip(products.rows()).zip(values.rows()) {
                let branches = x
                    .exact_chunks_mut(hidden)
                    .into_iter()
                    .zip(products.exact_chunks(hidden));
                for (mut branch, products) in branches {
                    let d = products.sum() / (hidden as f32).sqrt();
                    let gate = sigmoid(d.signum() * d.abs().sqrt());
                    branch.assign(&(&value * gate));
                }
            }
            n.assign(&normalised(x.to_owned(), &weights.conv_norm));
        });
        [x, n]
    }

    /// The rest of step 4, and step 5. A token has its own row from `n`, and those of the tokens before it from `past`.
    fn convolved(&self, x: Array2<f32>, past: &Array2<f32>, n: &Array2<f32>) -> Array2<f32> {
        let weights = &self.weights;
        let kernel = weights.conv.ncols();
        let step = self.hash.ngram_size();
        let mut output = x;
        let blocks = output.axis_chunks_iter_mut(Axis(0), ROWS).enumerate().collect();
        in_parallel(blocks, |(block, mut rows)| {
            for (token, mut output) in (block * ROWS..).zip(rows.rows_mut()) {
                let mut c = Array1::<f32>::zeros(n.ncols());
                for j in (0..kernel).take_while(|j| j * step <= token) {
                    let rows = if j == 0 { n } else { past };
                    c += &(&weights.conv.column(kernel - 1 - j) * &rows.row(token - j * step));
                }
                output += &c.mapv(silu);
            }
        });
        output
    }
}

/// Each branch of `hidden` values divided by `sqrt(mean of its squares + norm_eps)`, the whole multiplied by
/// `1 + weight`.
fn normalised(mut values: Array2<f32>, weight: &Array1<f32>, hidden: usize, norm_eps: f32) -> Array2<f32> {
    let weight = weight + 1.0;
    for mut token in values.rows_mut() {
        for mut branch in token.exact_chunks_mut(hidden) {
            let scale = 1.0 / (branch.dot(&branch) / hidden as f32 + norm_eps).sqrt();
            branch *= scale;
        }
        token *= &weight;
    }
    values
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, Axis, ShapeBuilder, Slice, array};

    use super::{
        NgramEmbedding, NgramEmbeddingConfig, NgramEmbeddingError, NgramHash, NgramHashWeights, NgramLayerWeights,
    };
    use crate::parallel::ROWS;

    /// One head for 2-grams with 7 rows, then one head for 3-grams with 5 rows. Row `r` of the table holds `r`.
    fn hash_weights() -> NgramHashWeights {
        NgramHashWeights {
            multipliers: array![3, 5, 11],
            sizes: array![7, 5],
            offsets: array![0, 7],
            table: Array2::from_shape_fn((12, 1), |(row, _)| row as f32),
        }
    }

    #[test]
    fn a_head_takes_the_row_of_the_hash_of_its_n_gram() {
        let hash = NgramHash::new(hash_weights(), 1).unwrap();
        // With `^` for the exclusive or, and the padding 1 before token 0:
        // token 0: 2 * 3 ^ 1 * 5 = 3, and 3 ^ 1 * 11 = 8, which is 3 modulo 5;
        // token 1: 4 * 3 ^ 2 * 5 = 6, and 6 ^ 1 * 11 = 13, which is 3 modulo 5;
        // token 2: 6 * 3 ^ 4 * 5 = 6, and 6 ^ 2 * 11 = 16, which is 1 modulo 5.
        assert_eq!(hash.rows(&[2, 4, 6]), array![[3, 10], [6, 10], [6, 8]]);
        let Ok(embedding) = hash.embed(&[2, 4, 6]);
        assert_eq!(embedding, array![[3.0, 10.0], [6.0, 10.0], [6.0, 8.0]]);
        assert_eq!((hash.ngram_size(), hash.heads(), hash.embed_dim()), (3, 2, 2));
    }

    #[test]
    fn the_padding_token_changes_the_first_tokens_only() {
        let rows = |padding| NgramHash::new(hash_weights(), padding).unwrap().rows(&[2, 4, 6]);
        // With the padding 0, token 0 has the hash 6 for both sizes, and token 1 has the hash 6 for its 3-gram.
        // Token 2 has no padding in its n-grams.
        assert_eq!(rows(1), array![[3, 10], [6, 10], [6, 8]]);
        assert_eq!(rows(0), array![[6, 8], [6, 8], [6, 8]]);
    }

    #[test]
    fn an_n_gram_does_not_reach_across_the_end_of_a_sequence() {
        let rows = |tokens: &[i64]| NgramHash::new(hash_weights(), 4).unwrap().rows(tokens);
        // Token 1 is the end-of-sequence token 4. As the token itself it still has token 0 before it. For
        // token 2 it hides token 0, so the 3-gram of token 2 is the same as with a 4 for token 0.
        let hidden = rows(&[2, 4, 6]);
        assert_eq!(hidden.row(2), rows(&[4, 4, 6]).row(2));
        assert_ne!(hidden.row(1), rows(&[4, 4, 6]).row(1));
        // Token 2: 6 * 3 ^ 4 * 5 = 6, and 6 ^ 4 * 11 = 42, which is 2 modulo 5. With token 0 it would be
        // 6 ^ 2 * 11 = 16, which is 1 modulo 5.
        assert_eq!(hidden, array![[4, 9], [6, 9], [6, 9]]);
    }

    #[test]
    fn a_product_keeps_its_low_bits_and_a_negative_hash_gives_a_row_inside_the_part() {
        let mut weights = hash_weights();
        weights.multipliers = array![i64::MAX, 0, 0];
        let hash = NgramHash::new(weights, 0).unwrap();
        // 2 * (2^63 - 1) keeps the low 64 bits, which are -2. -2 mod 7 is 5, and -2 mod 5 is 3.
        assert_eq!(hash.rows(&[2]), array![[5, 10]]);
    }

    #[test]
    fn a_sequence_with_no_tokens_gives_no_tokens() {
        let hash = NgramHash::new(hash_weights(), 1).unwrap();
        assert_eq!(hash.rows(&[]).dim(), (0, 2));
        let Ok(embedding) = hash.embed(&[]);
        assert_eq!(embedding.dim(), (0, 2));
    }

    #[test]
    fn a_wrong_hash_is_refused() {
        let with = |change: fn(&mut NgramHashWeights)| {
            let mut weights = hash_weights();
            change(&mut weights);
            NgramHash::new(weights, 1).map(|_| ()).unwrap_err()
        };
        assert_eq!(
            with(|weights| weights.multipliers = array![3]),
            NgramEmbeddingError::NgramSize { multipliers: 1 }
        );
        assert_eq!(
            with(|weights| weights.multipliers = array![3, 5, 11, 13]),
            NgramEmbeddingError::Heads {
                heads: 2,
                ngram_sizes: 3
            }
        );
        assert_eq!(
            with(|weights| weights.offsets = array![0]),
            NgramEmbeddingError::Shape {
                name: "offsets",
                expected: vec![2],
                found: vec![1],
            }
        );
        assert_eq!(
            with(|weights| weights.table = Array2::zeros((12, 0))),
            NgramEmbeddingError::Empty { name: "table" }
        );
        let part = |offset, size| NgramEmbeddingError::Part {
            head: 1,
            offset,
            size,
            rows: 12,
        };
        assert_eq!(with(|weights| weights.offsets = array![0, 8]), part(8, 5));
        assert_eq!(with(|weights| weights.offsets = array![0, -1]), part(-1, 5));
        assert_eq!(with(|weights| weights.sizes = array![7, 0]), part(7, 0));
        assert_eq!(with(|weights| weights.sizes = array![7, i64::MAX]), part(7, i64::MAX));
        assert_eq!(
            part(8, 5).to_string(),
            "head 1 has 5 rows from row 8, which is not a part of a table of 12 rows"
        );
    }

    /// One head for 2-grams whose row is the token id modulo 2; the rows hold 1 and -3. One branch of hidden
    /// size 1, so a normalised value is its sign.
    fn layer(key: f32, conv: Array2<f32>) -> NgramEmbedding {
        let hash = NgramHashWeights {
            multipliers: array![1, 0],
            sizes: array![2],
            offsets: array![0],
            table: array![[1.0], [-3.0]],
        };
        let weights = NgramLayerWeights {
            key: array![[key]],
            value: array![[1.0]],
            key_norm: Array1::zeros(1),
            query_norm: Array1::zeros(1),
            conv_norm: Array1::zeros(1),
            conv,
        };
        let config = NgramEmbeddingConfig {
            branches: 1,
            norm_eps: 1e-12,
        };
        NgramEmbedding::new(NgramHash::new(hash, 0).unwrap(), weights, config).unwrap()
    }

    /// A layer of 2 branches of 20 values, long enough for the layout of a branch to change the order of a sum.
    fn wide_layer(hash: NgramHashWeights) -> NgramEmbedding {
        let vector = |seed: usize| Array1::from_shape_fn(40, |index| value(seed)((0, index)));
        let hash = NgramHash::new(hash, 1).unwrap();
        let embed = hash.embed_dim();
        let weights = NgramLayerWeights {
            key: Array2::from_shape_fn((40, embed), value(0)),
            value: Array2::from_shape_fn((20, embed), value(1)),
            key_norm: vector(2),
            query_norm: vector(3),
            conv_norm: vector(4),
            conv: Array2::from_shape_fn((40, 4), value(5)),
        };
        let config = NgramEmbeddingConfig {
            branches: 2,
            norm_eps: 1e-6,
        };
        NgramEmbedding::new(hash, weights, config).unwrap()
    }

    fn value(seed: usize) -> impl Fn((usize, usize)) -> f32 {
        move |(row, column)| ((row * 31 + column + seed) as f32 * 0.37).sin()
    }

    #[test]
    fn a_token_needs_only_the_few_tokens_before_it_also_across_blocks() {
        let layer = wide_layer(hash_weights());
        let count = 2 * ROWS + 1;
        let stream = Array2::from_shape_fn((count, 40), value(6));
        let tokens: Vec<i64> = (0..count as i64).map(|token| 2 + token * token % 23).collect();
        let Ok(output) = layer.forward(stream.view(), &tokens);
        // The convolution reads 3, 6 and 9 tokens back, and the 3-gram of the last of them 2 more.
        for token in 11..count {
            let first = token - 11;
            let window = Slice::from(first..token + 1);
            let Ok(of_window) = layer.forward(stream.slice_axis(Axis(0), window), &tokens[first..=token]);
            assert_eq!(of_window.row(11), output.row(token), "token {token}");
        }
    }

    #[test]
    fn the_first_token_has_the_bits_that_it_has_alone() {
        // `dot` gives the product with a vector of one value in another layout than the others.
        let one_value = NgramHashWeights {
            multipliers: array![3, 5],
            sizes: array![101],
            offsets: array![0],
            table: Array2::from_shape_fn((101, 1), value(7)),
        };
        for hash in [hash_weights(), one_value] {
            let layer = wide_layer(hash);
            for token in 0..100 {
                let stream = Array2::from_shape_fn((2, 40), value(token));
                let tokens = [token as i64, 1];
                let Ok(both) = layer.forward(stream.view(), &tokens);
                let Ok(alone) = layer.forward(stream.slice_axis(Axis(0), Slice::from(..1)), &tokens[..1]);
                assert_eq!(alone.row(0), both.row(0), "token {token}");
            }
        }
    }

    fn assert_close(found: &Array2<f32>, expected: &Array2<f32>) {
        assert_eq!(found.dim(), expected.dim());
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() <= 1e-6, "{found} is not {expected}");
        }
    }

    #[test]
    fn a_zero_key_gives_half_of_the_value() {
        let layer = layer(0.0, array![[0.0]]);
        let Ok(output) = layer.forward(array![[5.0], [5.0]].view(), &[0, 1]);
        assert_close(&output, &array![[0.5], [-1.5]]);
    }

    #[test]
    fn the_gate_is_the_sigmoid_of_the_signed_root_of_the_product() {
        // The normalised query is the sign of the stream, and the normalised key is the sign of the embedding
        // times the key. So the product is 1 for the first token and -1 for the others.
        let layer = layer(2.0, array![[0.0]]);
        let Ok(output) = layer.forward(array![[5.0], [5.0], [-5.0]].view(), &[0, 1, 0]);
        assert_close(
            &output,
            // sigmoid(1) is 0.7310586 and sigmoid(-1) is 0.26894143.
            &array![[0.731_058_6], [-0.806_824_3], [0.268_941_43]],
        );
    }

    #[test]
    fn the_convolution_reads_every_second_token_for_2_grams() {
        // The first tap reads the token 2 before, the last tap the token itself. With a zero key every gate is
        // a half, and the normalised values are the signs 1, -1, 1, 1, -1.
        let layer = layer(0.0, array![[2.0, 0.5]]);
        let Ok(output) = layer.forward(Array2::ones((5, 1)).view(), &[0, 1, 0, 0, 1]);
        let expected = array![
            // 0.5 + silu(0.5), -1.5 + silu(-0.5), 0.5 + silu(2.5), 0.5 + silu(-1.5), -1.5 + silu(1.5).
            [0.811_229_7],
            [-1.688_770_3],
            [2.810_354_5],
            [0.226_361_72],
            [-0.273_638_3]
        ];
        assert_close(&output, &expected);
    }

    #[test]
    fn the_layout_of_the_stream_does_not_change_the_rounding() {
        let value =
            |seed: usize| move |(row, column): (usize, usize)| ((row * 131 + column * 7 + seed) as f32 * 0.37).sin();
        let hash = NgramHashWeights {
            multipliers: array![1, 0],
            sizes: array![2],
            offsets: array![0],
            table: Array2::from_shape_fn((2, 8), value(1)),
        };
        let weights = NgramLayerWeights {
            key: Array2::from_shape_fn((128, 8), value(2)),
            value: Array2::from_shape_fn((64, 8), value(3)),
            key_norm: Array1::zeros(128),
            query_norm: Array1::zeros(128),
            conv_norm: Array1::zeros(128),
            conv: Array2::zeros((128, 1)),
        };
        let config = NgramEmbeddingConfig {
            branches: 2,
            norm_eps: 1e-6,
        };
        let layer = NgramEmbedding::new(NgramHash::new(hash, 0).unwrap(), weights, config).unwrap();
        let stream = |(token, column): (usize, usize)| ((token * 128 + column) as f32 * 0.7).sin() * 3.0 + 0.1;
        let standard = Array2::from_shape_fn((3, 128), stream);
        let fortran = Array2::from_shape_fn((3, 128).f(), stream);
        assert!(!fortran.is_standard_layout());
        let Ok(found) = layer.forward(fortran.view(), &[0, 1, 0]);
        let Ok(expected) = layer.forward(standard.view(), &[0, 1, 0]);
        assert_eq!(found, expected);
    }

    #[test]
    fn a_wrong_layer_is_refused() {
        let hash = || NgramHash::new(hash_weights(), 1).unwrap();
        // Two branches of hidden size 2, an embedding of size 2 and a kernel of 3.
        let weights = || NgramLayerWeights {
            key: Array2::zeros((4, 2)),
            value: Array2::zeros((2, 2)),
            key_norm: Array1::zeros(4),
            query_norm: Array1::zeros(4),
            conv_norm: Array1::zeros(4),
            conv: Array2::zeros((4, 3)),
        };
        let config = |branches, norm_eps| NgramEmbeddingConfig { branches, norm_eps };
        let with = |change: fn(&mut NgramLayerWeights)| {
            let mut weights = weights();
            change(&mut weights);
            NgramEmbedding::new(hash(), weights, config(2, 1e-6))
                .map(|_| ())
                .unwrap_err()
        };
        assert!(NgramEmbedding::new(hash(), weights(), config(2, 1e-6)).is_ok());
        assert_eq!(
            NgramEmbedding::new(hash(), weights(), config(3, 1e-6)).map(|_| ()),
            Err(NgramEmbeddingError::Branches { width: 4, branches: 3 })
        );
        assert_eq!(
            NgramEmbedding::new(hash(), weights(), config(0, 1e-6)).map(|_| ()),
            Err(NgramEmbeddingError::Branches { width: 4, branches: 0 })
        );
        for norm_eps in [0.0, -1e-6, f32::NAN, f32::INFINITY] {
            assert_eq!(
                NgramEmbedding::new(hash(), weights(), config(2, norm_eps)).map(|_| ()),
                Err(NgramEmbeddingError::NormEps)
            );
        }
        let shape = |name, expected: [usize; 2], found: [usize; 2]| NgramEmbeddingError::Shape {
            name,
            expected: expected.to_vec(),
            found: found.to_vec(),
        };
        assert_eq!(
            with(|weights| weights.key = Array2::zeros((4, 3))),
            shape("key", [4, 2], [4, 3])
        );
        assert_eq!(
            with(|weights| weights.value = Array2::zeros((4, 2))),
            shape("value", [2, 2], [4, 2])
        );
        assert_eq!(
            with(|weights| weights.conv = Array2::zeros((2, 3))),
            shape("conv", [4, 3], [2, 3])
        );
        assert_eq!(
            with(|weights| weights.conv = Array2::zeros((4, 0))),
            NgramEmbeddingError::Empty { name: "conv" }
        );
        assert_eq!(
            with(|weights| weights.conv_norm = Array1::zeros(2)).to_string(),
            "`conv_norm` has shape [2], expected [4]"
        );
    }
}
