//! The gated residual: the stream between the layers, and how each block reads from it and writes to it. The
//! model's files call it a hyper connection (`attn_hyper_connection`, `mlp_hyper_connection`,
//! `hyper_connection_mixer`, and the `hc_` values of the configuration).
//!
//! The model has no single residual vector for a token. Its stream holds `branches` vectors of the hidden size for
//! each token (`hc_count`, 4 in the published model), one after the other, so its width is `branches * hidden`.
//! The stream starts as the token's embedding in every branch ([`spread`]).
//!
//! Each layer has two blocks, the attention (Gated DeltaNet or the sparse attention) and the mixture of experts,
//! and each block has its own gated residual. Its parameters are `norm` of shape `[width]`, `down` of shape
//! `[rank, width]`, `up` of shape `[width, rank]` and `inject_weight` of shape `[branches, width]`. For one token:
//!
//! 1. Each branch of the stream is divided by `sqrt(mean of its squares + norm_eps)`, and the whole is multiplied
//!    by `1 + norm`. This gives `n`.
//! 2. `gates = up · silu(down · n / branches)`, one gate for each value of `n`.
//! 3. The block's input is the mean over the branches of `sigmoid(gates) * n`.
//! 4. `scales = 2 * sigmoid(inject_weight · n / branches)`, one number for each branch.
//! 5. After the block, each branch of the stream grows by its number of `scales` times the block's output
//!    ([`BlockInput::add_output`]).
//!
//! Steps 1 to 3 are a [`Mixer`]; a [`GatedResidual`] is a mixer with the parameter of step 4. The blocks have no
//! other normalisation of their input. After the last layer, one more mixer without step 4 gives the vector that
//! the output head reads; the model has no normalisation after it.
//!
//! With `inject_weight` at zero, every branch grows by exactly the block's output, as in a plain residual
//! connection.
//!
//! All arithmetic is in `f32`.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array1, Array2, ArrayView2, Axis, Zip, concatenate};

use crate::parallel::{ROWS, in_parallel};

/// The reason why [`Mixer::new`] or [`GatedResidual::new`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GatedResidualError {
    /// A parameter does not have the shape that the other parameters require.
    Shape {
        /// The field of [`MixerWeights`], or `inject_weight`.
        name: &'static str,
        /// The shape that the other parameters require.
        expected: Vec<usize>,
        /// The shape of the parameter.
        found: Vec<usize>,
    },
    /// The length of `norm` is not a positive multiple of the number of branches, or there are no branches.
    Branches {
        /// The length of `norm`.
        width: usize,
        /// The number of branches given.
        branches: usize,
    },
    /// `down` has no rows.
    NoRank,
    /// `norm_eps` is not a finite number above 0.
    NormEps,
}

impl Display for GatedResidualError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { name, expected, found } => write!(f, "`{name}` has shape {found:?}, expected {expected:?}"),
            Self::Branches { width, branches } => write!(
                f,
                "the length {width} of `norm` is not a positive multiple of {branches} branches"
            ),
            Self::NoRank => write!(f, "`down` has no rows"),
            Self::NormEps => write!(f, "norm_eps is not a finite number above 0"),
        }
    }
}

impl Error for GatedResidualError {}

fn check_shape(name: &'static str, found: &[usize], expected: &[usize]) -> Result<(), GatedResidualError> {
    if found == expected {
        Ok(())
    } else {
        Err(GatedResidualError::Shape {
            name,
            expected: expected.to_vec(),
            found: found.to_vec(),
        })
    }
}

/// The parameters of one mixer. The names in the model's files are relative to a gated residual
/// (`…layers.N.attn_hyper_connection.`, `…layers.N.mlp_hyper_connection.` or `…hyper_connection_mixer.`).
/// `width` is `branches * hidden`.
#[derive(Debug, Clone)]
pub struct MixerWeights {
    /// `hc_norm.weight`, shape `[width]`.
    pub norm: Array1<f32>,
    /// `input_mix_weight_down.weight`, shape `[rank, width]`.
    pub down: Array2<f32>,
    /// `input_mix_weight_up.weight`, shape `[width, rank]`.
    pub up: Array2<f32>,
}

/// The values of the configuration that the shapes of the parameters do not give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedResidualConfig {
    /// The number of branches of the stream (`hc_count`). transformers refuses 1; the reference accepts it.
    pub branches: usize,
    /// The epsilon of the normalisation (`rms_norm_eps`). It must be finite and above 0.
    pub norm_eps: f32,
}

/// The part of a gated residual that turns the stream into one vector for each token.
#[derive(Debug, Clone)]
pub struct Mixer {
    weights: MixerWeights,
    config: GatedResidualConfig,
}

impl Mixer {
    /// Checks the shapes of the parameters against each other and against the configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`GatedResidualError`] that names what does not fit.
    pub fn new(weights: MixerWeights, config: GatedResidualConfig) -> Result<Self, GatedResidualError> {
        let width = weights.norm.len();
        let branches = config.branches;
        if branches == 0 || width == 0 || !width.is_multiple_of(branches) {
            return Err(GatedResidualError::Branches { width, branches });
        }
        if !(config.norm_eps.is_finite() && config.norm_eps > 0.0) {
            return Err(GatedResidualError::NormEps);
        }
        // `down` gives the rank itself, so only its second size can be wrong.
        let rank = weights.down.nrows();
        check_shape("down", weights.down.shape(), &[rank, width])?;
        if rank == 0 {
            return Err(GatedResidualError::NoRank);
        }
        check_shape("up", weights.up.shape(), &[width, rank])?;
        Ok(Self { weights, config })
    }

    /// The number of branches of the stream.
    pub fn branches(&self) -> usize {
        self.config.branches
    }

    /// The hidden size: the size of one branch, and of the vector that the mixer gives for a token.
    pub fn hidden(&self) -> usize {
        self.weights.norm.len() / self.config.branches
    }

    /// Mixes the branches of each token into one vector. `stream` has shape `[tokens, branches * hidden]`, the
    /// result `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `stream` is not `branches * hidden`.
    pub fn forward(&self, stream: ArrayView2<'_, f32>) -> Array2<f32> {
        self.check_width(stream);
        let mut mixed = Array2::zeros((stream.nrows(), self.hidden()));
        let blocks = stream
            .axis_chunks_iter(Axis(0), ROWS)
            .zip(mixed.axis_chunks_iter_mut(Axis(0), ROWS));
        in_parallel(blocks.collect(), |(stream, mut mixed)| {
            mixed.assign(&self.mix(self.normalised(stream).view()));
        });
        mixed
    }

    fn check_width(&self, stream: ArrayView2<'_, f32>) {
        assert_eq!(stream.ncols(), self.weights.norm.len(), "the width of `stream`");
    }

    /// Step 1: each branch divided by `sqrt(mean of its squares + norm_eps)`, the whole multiplied by `1 + norm`.
    fn normalised(&self, stream: ArrayView2<'_, f32>) -> Array2<f32> {
        let hidden = self.hidden();
        let weight = &self.weights.norm + 1.0;
        // A copy in standard layout makes each branch a contiguous slice. `dot` adds a contiguous slice in another
        // order than a strided one, so a plain copy would make the rounding depend on the layout of `stream`.
        let mut normalised = stream.as_standard_layout().into_owned();
        for mut token in normalised.rows_mut() {
            for mut branch in token.exact_chunks_mut(hidden) {
                let scale = 1.0 / (branch.dot(&branch) / hidden as f32 + self.config.norm_eps).sqrt();
                branch *= scale;
            }
            token *= &weight;
        }
        normalised
    }

    /// Steps 2 and 3, for a stream that step 1 normalised.
    fn mix(&self, normalised: ArrayView2<'_, f32>) -> Array2<f32> {
        let branches = self.config.branches;
        let hidden = self.hidden();
        let low = (normalised.dot(&self.weights.down.t()) / branches as f32).mapv(silu);
        let gates = low.dot(&self.weights.up.t());
        let gated = Zip::from(&gates)
            .and(normalised)
            .map_collect(|&gate, &n| sigmoid(gate) * n);
        let mut mixed = Array2::<f32>::zeros((normalised.nrows(), hidden));
        for (mut mean, gated) in mixed.rows_mut().into_iter().zip(gated.rows()) {
            for branch in gated.exact_chunks(hidden) {
                mean += &branch;
            }
            mean /= branches as f32;
        }
        mixed
    }
}

/// What a block needs from the stream: its input, and the numbers that scale its output.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockInput {
    /// The block's input, shape `[tokens, hidden]`.
    pub input: Array2<f32>,
    /// For each token and each branch, the number that multiplies the block's output in
    /// [`add_output`](Self::add_output). Shape `[tokens, branches]`, each value between 0 and 2.
    pub scales: Array2<f32>,
}

impl BlockInput {
    /// Adds the output of the block to the stream: branch `b` of a token grows by `scales[b]` times the token's
    /// output. `stream` has shape `[tokens, branches * hidden]` and `output` has shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes of `stream`, `scales` and `output` do not fit each other.
    pub fn add_output(&self, stream: &mut Array2<f32>, output: ArrayView2<'_, f32>) {
        let (tokens, hidden) = output.dim();
        assert_eq!(self.scales.nrows(), tokens, "the tokens of `scales` and of `output`");
        assert_eq!(
            stream.dim(),
            (tokens, self.scales.ncols() * hidden),
            "the shape of `stream`"
        );
        if hidden == 0 {
            return;
        }
        let blocks = stream
            .axis_chunks_iter_mut(Axis(0), ROWS)
            .zip(self.scales.axis_chunks_iter(Axis(0), ROWS))
            .zip(output.axis_chunks_iter(Axis(0), ROWS));
        in_parallel(blocks.collect(), |((mut stream, scales), output)| {
            let rows = stream.rows_mut().into_iter().zip(scales.rows()).zip(output.rows());
            for ((mut token, scales), output) in rows {
                for (mut branch, &scale) in token.exact_chunks_mut(hidden).into_iter().zip(scales) {
                    branch.scaled_add(scale, &output);
                }
            }
        });
    }
}

/// The gated residual of one block.
#[derive(Debug, Clone)]
pub struct GatedResidual {
    mixer: Mixer,
    inject_weight: Array2<f32>,
}

impl GatedResidual {
    /// Checks the shapes of the parameters against each other and against the configuration. `inject_weight` is
    /// `block_inject_weight.weight`, shape `[branches, branches * hidden]`.
    ///
    /// # Errors
    ///
    /// Returns a [`GatedResidualError`] that names what does not fit.
    pub fn new(
        weights: MixerWeights,
        inject_weight: Array2<f32>,
        config: GatedResidualConfig,
    ) -> Result<Self, GatedResidualError> {
        let mixer = Mixer::new(weights, config)?;
        check_shape(
            "inject_weight",
            inject_weight.shape(),
            &[config.branches, mixer.branches() * mixer.hidden()],
        )?;
        Ok(Self { mixer, inject_weight })
    }

    /// The number of branches of the stream.
    pub fn branches(&self) -> usize {
        self.mixer.branches()
    }

    /// The hidden size.
    pub fn hidden(&self) -> usize {
        self.mixer.hidden()
    }

    /// Reads the stream before the block. `stream` has shape `[tokens, branches * hidden]` and does not change;
    /// [`BlockInput::add_output`] changes it after the block.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `stream` is not `branches * hidden`.
    pub fn read(&self, stream: ArrayView2<'_, f32>) -> BlockInput {
        self.mixer.check_width(stream);
        let mut input = Array2::zeros((stream.nrows(), self.hidden()));
        let mut scales = Array2::zeros((stream.nrows(), self.branches()));
        let blocks = stream
            .axis_chunks_iter(Axis(0), ROWS)
            .zip(input.axis_chunks_iter_mut(Axis(0), ROWS))
            .zip(scales.axis_chunks_iter_mut(Axis(0), ROWS));
        in_parallel(blocks.collect(), |((stream, mut input), mut scales)| {
            let normalised = self.mixer.normalised(stream);
            let raw = normalised.dot(&self.inject_weight.t()) / self.branches() as f32;
            scales.assign(&raw.mapv(|v| 2.0 * sigmoid(v)));
            input.assign(&self.mixer.mix(normalised.view()));
        });
        BlockInput { input, scales }
    }
}

/// The stream before the first layer: the embedding of each token in every branch. `embedding` has shape
/// `[tokens, hidden]`, the result `[tokens, branches * hidden]`.
///
/// # Panics
///
/// Panics if `branches` is 0.
pub fn spread(embedding: ArrayView2<'_, f32>, branches: usize) -> Array2<f32> {
    assert!(branches > 0, "a stream has at least one branch");
    let copies = vec![embedding; branches];
    let stream = concatenate(Axis(1), &copies).expect("the copies have one shape");
    // `concatenate` puts the values of a column together. Every step reads the stream token by token.
    stream.as_standard_layout().into_owned()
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
        BlockInput, GatedResidual, GatedResidualConfig, GatedResidualError, Mixer, MixerWeights, sigmoid, spread,
    };
    use crate::parallel::ROWS;

    /// Two branches of hidden size 2 and rank 1, with every parameter at zero.
    fn zeros() -> MixerWeights {
        MixerWeights {
            norm: Array1::zeros(4),
            down: Array2::zeros((1, 4)),
            up: Array2::zeros((4, 1)),
        }
    }

    /// An epsilon so small that a normalised branch has a mean square of 1 within the rounding.
    fn config() -> GatedResidualConfig {
        GatedResidualConfig {
            branches: 2,
            norm_eps: 1e-12,
        }
    }

    fn assert_close(found: &Array2<f32>, expected: &Array2<f32>) {
        assert_eq!(found.dim(), expected.dim());
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() <= 1e-6, "{found} is not {expected}");
        }
    }

    #[test]
    fn the_stream_starts_as_the_embedding_in_every_branch() {
        let stream = spread(array![[1.0, 2.0], [3.0, 4.0]].view(), 3);
        assert_eq!(
            stream,
            array![[1.0, 2.0, 1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 3.0, 4.0, 3.0, 4.0]]
        );
    }

    #[test]
    fn each_branch_grows_by_its_own_number_times_the_output() {
        let mut stream = array![[1.0, 2.0, 3.0, 4.0]];
        let read = BlockInput {
            input: Array2::zeros((1, 2)),
            scales: array![[2.0, -1.0]],
        };
        read.add_output(&mut stream, array![[10.0, 100.0]].view());
        assert_eq!(stream, array![[21.0, 202.0, -7.0, -96.0]]);
    }

    #[test]
    fn a_token_in_any_block_has_the_bits_that_it_has_alone() {
        let value = |seed: usize| move |(row, column): (usize, usize)| ((row * 31 + column + seed) as f32 * 0.37).sin();
        let weights = MixerWeights {
            norm: Array1::from_shape_fn(24, |index| value(0)((0, index))),
            down: Array2::from_shape_fn((5, 24), value(1)),
            up: Array2::from_shape_fn((24, 5), value(2)),
        };
        let mixer = Mixer::new(weights.clone(), config()).unwrap();
        let residual = GatedResidual::new(weights, Array2::from_shape_fn((2, 24), value(3)), config()).unwrap();
        let tokens = 2 * ROWS + 3;
        let stream = Array2::from_shape_fn((tokens, 24), value(4));
        let output = Array2::from_shape_fn((tokens, 12), value(5));

        let mixed = mixer.forward(stream.view());
        let read = residual.read(stream.view());
        let mut after = stream.clone();
        read.add_output(&mut after, output.view());
        for token in 0..tokens {
            let row = Slice::from(token..token + 1);
            let alone = stream.slice_axis(Axis(0), row);
            assert_eq!(mixer.forward(alone), mixed.slice_axis(Axis(0), row), "token {token}");
            let read_alone = residual.read(alone);
            assert_eq!(read_alone.input, read.input.slice_axis(Axis(0), row), "token {token}");
            assert_eq!(read_alone.scales, read.scales.slice_axis(Axis(0), row), "token {token}");
            let mut after_alone = alone.to_owned();
            read_alone.add_output(&mut after_alone, output.slice_axis(Axis(0), row));
            assert_eq!(after_alone, after.slice_axis(Axis(0), row), "token {token}");
        }
    }

    #[test]
    fn each_branch_is_normalised_alone_and_zero_gates_pass_half() {
        // The branches have very different sizes. After the normalisation they are [1, 1] and [1, -1], so with
        // all gates at sigmoid(0) the result is half of their mean.
        let mixer = Mixer::new(zeros(), config()).unwrap();
        let mixed = mixer.forward(array![[3.0, 3.0, 500.0, -500.0]].view());
        assert_close(&mixed, &array![[0.5, 0.0]]);
    }

    #[test]
    fn the_norm_weight_multiplies_by_one_plus_itself() {
        let mut weights = zeros();
        weights.norm = array![1.0, -1.0, 0.0, 3.0];
        let mixer = Mixer::new(weights, config()).unwrap();
        // The normalised branches [1, 1] and [1, -1] become [2, 0] and [1, -4].
        let mixed = mixer.forward(array![[3.0, 3.0, 500.0, -500.0]].view());
        assert_close(&mixed, &array![[0.75, -1.0]]);
    }

    #[test]
    fn the_gates_come_through_the_low_rank_from_the_normalised_stream() {
        let mut weights = zeros();
        // `down` reads the first value of the first branch; `up` gives the result to the first value of the
        // second branch.
        weights.down = array![[4.0, 0.0, 0.0, 0.0]];
        weights.up = array![[0.0], [0.0], [1.0], [0.0]];
        let mixer = Mixer::new(weights, config()).unwrap();
        // down · n / branches is 4 * 1 / 2 = 2, and silu(2) is the gate of that one value.
        let gate = sigmoid(2.0 * sigmoid(2.0));
        let mixed = mixer.forward(array![[3.0, 3.0, 500.0, -500.0]].view());
        assert_close(&mixed, &array![[(0.5 + gate) / 2.0, 0.0]]);
    }

    #[test]
    fn zero_inject_parameters_give_a_plain_residual_connection() {
        let residual = GatedResidual::new(zeros(), Array2::zeros((2, 4)), config()).unwrap();
        let read = residual.read(array![[3.0, 3.0, 500.0, -500.0]].view());
        assert_eq!(read.scales, array![[1.0, 1.0]]);
        assert_close(&read.input, &array![[0.5, 0.0]]);
    }

    #[test]
    fn the_inject_numbers_come_from_the_normalised_stream() {
        // Branch 0 reads the first value of the second branch, which is 1 after the normalisation and not 500.
        let inject_weight = array![[0.0, 0.0, 6.0, 0.0], [0.0, -6.0, 0.0, 0.0]];
        let residual = GatedResidual::new(zeros(), inject_weight, config()).unwrap();
        let read = residual.read(array![[3.0, 3.0, 500.0, -500.0]].view());
        assert_close(&read.scales, &array![[2.0 * sigmoid(3.0), 2.0 * sigmoid(-3.0)]]);
    }

    #[test]
    fn the_layout_of_the_stream_does_not_change_the_rounding() {
        let config = GatedResidualConfig {
            branches: 2,
            norm_eps: 1e-6,
        };
        let weights = MixerWeights {
            norm: Array1::zeros(128),
            down: Array2::zeros((1, 128)),
            up: Array2::zeros((128, 1)),
        };
        let mixer = Mixer::new(weights.clone(), config).unwrap();
        let residual = GatedResidual::new(weights, Array2::zeros((2, 128)), config).unwrap();
        let value = |(token, column): (usize, usize)| ((token * 128 + column) as f32 * 0.7).sin() * 3.0 + 0.1;
        let standard = Array2::from_shape_fn((3, 128), value);
        let fortran = Array2::from_shape_fn((3, 128).f(), value);
        assert!(!fortran.is_standard_layout());
        assert_eq!(mixer.forward(fortran.view()), mixer.forward(standard.view()));
        assert_eq!(residual.read(fortran.view()), residual.read(standard.view()));
    }

    #[test]
    fn a_sequence_with_no_tokens_gives_no_tokens() {
        let residual = GatedResidual::new(zeros(), Array2::zeros((2, 4)), config()).unwrap();
        let read = residual.read(Array2::zeros((0, 4)).view());
        assert_eq!(read.input.dim(), (0, 2));
        assert_eq!(read.scales.dim(), (0, 2));

        let mut stream = Array2::zeros((0, 4));
        read.add_output(&mut stream, Array2::zeros((0, 2)).view());
        assert_eq!(stream.dim(), (0, 4));
    }

    #[test]
    #[should_panic(expected = "at least one branch")]
    fn a_stream_with_no_branches_is_refused() {
        spread(array![[1.0, 2.0]].view(), 0);
    }

    #[test]
    fn wrong_arguments_are_refused() {
        let with = |branches, norm_eps| Mixer::new(zeros(), GatedResidualConfig { branches, norm_eps }).map(|_| ());
        assert_eq!(
            with(3, 1e-6),
            Err(GatedResidualError::Branches { width: 4, branches: 3 })
        );
        assert_eq!(
            with(0, 1e-6),
            Err(GatedResidualError::Branches { width: 4, branches: 0 })
        );
        assert_eq!(with(2, 0.0), Err(GatedResidualError::NormEps));
        assert_eq!(with(2, -1e-6), Err(GatedResidualError::NormEps));
        assert_eq!(with(2, f32::NAN), Err(GatedResidualError::NormEps));
        assert_eq!(with(2, f32::INFINITY), Err(GatedResidualError::NormEps));

        let mut weights = zeros();
        weights.norm = Array1::zeros(0);
        assert_eq!(
            Mixer::new(weights, config()).map(|_| ()),
            Err(GatedResidualError::Branches { width: 0, branches: 2 })
        );

        let mut weights = zeros();
        weights.down = Array2::zeros((3, 5));
        let error = Mixer::new(weights, config()).map(|_| ()).unwrap_err();
        assert_eq!(error.to_string(), "`down` has shape [3, 5], expected [3, 4]");

        let mut weights = zeros();
        weights.down = Array2::zeros((0, 4));
        assert_eq!(
            Mixer::new(weights, config()).map(|_| ()),
            Err(GatedResidualError::NoRank)
        );

        let mut weights = zeros();
        weights.up = Array2::zeros((4, 2));
        let error = Mixer::new(weights, config()).map(|_| ()).unwrap_err();
        assert_eq!(
            error,
            GatedResidualError::Shape {
                name: "up",
                expected: vec![4, 1],
                found: vec![4, 2],
            }
        );
        assert_eq!(error.to_string(), "`up` has shape [4, 2], expected [4, 1]");

        let error = GatedResidual::new(zeros(), Array2::zeros((4, 4)), config())
            .map(|_| ())
            .unwrap_err();
        assert_eq!(
            error,
            GatedResidualError::Shape {
                name: "inject_weight",
                expected: vec![2, 4],
                found: vec![4, 4],
            }
        );
        let error = GatedResidual::new(zeros(), Array2::zeros((2, 2)), config())
            .map(|_| ())
            .unwrap_err();
        assert_eq!(error.to_string(), "`inject_weight` has shape [2, 2], expected [2, 4]");
    }
}
