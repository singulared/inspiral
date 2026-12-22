//! Gated DeltaNet, the linear attention of three layers in every four.
//!
//! Each value head keeps a state matrix `S` of shape `[key_head_dim, value_head_dim]`, which starts at zero. The
//! value heads are split evenly between the key heads: value head `h` reads the query and the key of key head
//! `h / (value_heads / key_heads)`.
//!
//! For the tokens of one sequence, in order:
//!
//! 1. `qkv · x` goes through a causal depthwise convolution along the sequence: each channel of a token is a
//!    weighted sum of the same channel in this token and in the `kernel - 1` tokens before it, where the last tap
//!    of the kernel is the token itself. Then `silu` is applied. The result is split into the queries, the keys and
//!    the values of the heads, in this order.
//! 2. The query and the key of each key head are divided by `sqrt(sum of squares + 1e-6)`. The query is also
//!    divided by `sqrt(key_head_dim)`.
//! 3. Each value head has two gates: `beta = sigmoid(b · x)` and
//!    `alpha = exp(-exp(a_log) * softplus(a · x + dt_bias))`.
//! 4. The state decays, `S = alpha * S`. Then it learns the part of the value that it does not predict from the
//!    key: `S = S + k ⊗ (beta * (v - Sᵀ k))`.
//! 5. The head's output is `Sᵀ q`, read from the state after its update. It is divided by
//!    `sqrt(mean of squares + norm_eps)`, where the mean is over the values of this one head. Then it is multiplied
//!    by `norm` and by the output gate of the head's part of `z · x`. The heads have the same order in `z · x` as
//!    in the values.
//! 6. The outputs of all heads go through `out`.
//!
//! The `silu` of step 1 is the configuration's `hidden_act`. It is `silu` in the published model, and the reference
//! has no other function there.
//!
//! The reference computes one whole sequence from a state of zero, with no tokens before it. It has no cache for
//! a sequence that is given in parts, and no attention mask: it agrees with transformers when no token is masked.
//! Its input is the layer's input as given; the normalisation before the layer and the residual around it are not
//! part of it. All arithmetic is in `f32`.

use std::array;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis};

use crate::parallel::{ROWS, in_parallel, product};
use crate::shape::{Expected, fits};

/// The epsilon in the normalisation of the queries and the keys. It is not a value of the configuration.
const UNIT_EPS: f32 = 1e-6;

/// The parameters of one layer. The names in the model's files are relative to the layer
/// (`…layers.N.linear_attn.`).
///
/// With `key = key_heads * key_head_dim` and `value = value_heads * value_head_dim`, the channels of the
/// convolution are `2 * key + value`.
#[derive(Debug, Clone)]
pub struct GatedDeltaNetWeights {
    /// `in_proj_qkv.weight`, shape `[2 * key + value, hidden]`.
    pub qkv: Array2<f32>,
    /// `conv1d.weight` without its second dimension, shape `[2 * key + value, kernel]`.
    pub conv: Array2<f32>,
    /// `in_proj_z.weight`, shape `[value, hidden]`.
    pub z: Array2<f32>,
    /// `in_proj_a.weight`, shape `[value_heads, hidden]`.
    pub a: Array2<f32>,
    /// `in_proj_b.weight`, shape `[value_heads, hidden]`.
    pub b: Array2<f32>,
    /// `A_log`, shape `[value_heads]`.
    pub a_log: Array1<f32>,
    /// `dt_bias`, shape `[value_heads]`.
    pub dt_bias: Array1<f32>,
    /// `norm.weight`, shape `[value_head_dim]`.
    pub norm: Array1<f32>,
    /// `out_proj.weight`, shape `[hidden, value]`.
    pub out: Array2<f32>,
}

/// The function that makes the output gate from `z · x`. The configuration names it in `output_gate_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGate {
    /// `silu`, which the configuration gives when it does not name a gate.
    Silu,
    /// `sigmoid`, which the published model's configuration names.
    Sigmoid,
}

/// The values of the configuration that the shapes of the parameters do not give.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    /// The number of key heads (`linear_num_key_heads`).
    pub key_heads: usize,
    /// The epsilon of the output's normalisation (`rms_norm_eps`). It must be finite and above 0.
    pub norm_eps: f32,
    /// The output gate (`output_gate_type`).
    pub output_gate: OutputGate,
}

/// The reason why [`GatedDeltaNet::new`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GatedDeltaNetError {
    /// A parameter does not have the shape that the other parameters require.
    Shape {
        /// The field of [`GatedDeltaNetWeights`].
        name: &'static str,
        /// The shape that the other parameters require. `None` stands for a size that this parameter itself gives.
        expected: Vec<Option<usize>>,
        /// The shape of the parameter.
        found: Vec<usize>,
    },
    /// A parameter has a size of 0 where the layer needs at least 1: the kernel of `conv`, the value heads of `a`
    /// or the head size of `norm`.
    Empty {
        /// The field of [`GatedDeltaNetWeights`].
        name: &'static str,
    },
    /// `norm_eps` is not a finite number above 0.
    NormEps,
    /// The channels of `qkv` that are left after the values are not two equal parts of a positive size.
    Channels {
        /// The number of rows of `qkv`.
        channels: usize,
        /// `value_heads * value_head_dim`.
        value: usize,
    },
    /// `key_heads` is 0, or it does not divide the number of value heads and the size of the keys.
    KeyHeads {
        /// The value given.
        key_heads: usize,
        /// The number of value heads.
        value_heads: usize,
        /// `key_heads * key_head_dim`, from the shape of `qkv`.
        key: usize,
    },
}

impl Display for GatedDeltaNetError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { name, expected, found } => {
                write!(f, "`{name}` has shape {found:?}, expected {}", Expected(expected))
            }
            Self::Empty { name } => write!(f, "`{name}` has a size of 0"),
            Self::NormEps => write!(f, "norm_eps is not a finite number above 0"),
            Self::Channels { channels, value } => write!(
                f,
                "`qkv` has {channels} rows, expected {value} for the values and two equal parts for the queries \
                 and the keys"
            ),
            Self::KeyHeads {
                key_heads,
                value_heads,
                key,
            } => write!(
                f,
                "key_heads is {key_heads}, expected a divisor of {value_heads} value heads and of the key size {key}"
            ),
        }
    }
}

impl Error for GatedDeltaNetError {}

/// One Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct GatedDeltaNet {
    weights: GatedDeltaNetWeights,
    config: GatedDeltaNetConfig,
    key: usize,
}

impl GatedDeltaNet {
    /// Makes a layer from its parameters and its configuration.
    ///
    /// The value head size comes from `norm`, so a `norm` of a wrong length is reported as a wrong `z` or `out`.
    pub fn new(weights: GatedDeltaNetWeights, config: GatedDeltaNetConfig) -> Result<Self, GatedDeltaNetError> {
        let (channels, hidden) = weights.qkv.dim();
        let check = |name, found: &[usize], expected: &[Option<usize>]| {
            if fits(found, expected) {
                Ok(())
            } else {
                Err(GatedDeltaNetError::Shape {
                    name,
                    expected: expected.to_vec(),
                    found: found.to_vec(),
                })
            }
        };
        let filled = |name, size: usize| {
            if size == 0 {
                Err(GatedDeltaNetError::Empty { name })
            } else {
                Ok(())
            }
        };
        check("conv", weights.conv.shape(), &[Some(channels), None])?;
        filled("conv", weights.conv.ncols())?;
        check("a", weights.a.shape(), &[None, Some(hidden)])?;
        filled("a", weights.a.nrows())?;
        filled("norm", weights.norm.len())?;
        let value_heads = weights.a.nrows();
        check("b", weights.b.shape(), &[Some(value_heads), Some(hidden)])?;
        check("a_log", weights.a_log.shape(), &[Some(value_heads)])?;
        check("dt_bias", weights.dt_bias.shape(), &[Some(value_heads)])?;
        let value = value_heads * weights.norm.len();
        check("z", weights.z.shape(), &[Some(value), Some(hidden)])?;
        check("out", weights.out.shape(), &[Some(hidden), Some(value)])?;
        if channels <= value || !(channels - value).is_multiple_of(2) {
            return Err(GatedDeltaNetError::Channels { channels, value });
        }
        let key = (channels - value) / 2;
        let key_heads = config.key_heads;
        if key_heads == 0 || !value_heads.is_multiple_of(key_heads) || !key.is_multiple_of(key_heads) {
            return Err(GatedDeltaNetError::KeyHeads {
                key_heads,
                value_heads,
                key,
            });
        }
        if !(config.norm_eps.is_finite() && config.norm_eps > 0.0) {
            return Err(GatedDeltaNetError::NormEps);
        }
        Ok(Self { weights, config, key })
    }

    /// The size of the hidden state.
    pub fn hidden(&self) -> usize {
        self.weights.qkv.ncols()
    }

    /// Computes the layer's output for the tokens of one sequence, from a state of zero. `x` and the result have
    /// shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size.
    pub fn forward(&self, x: ArrayView2<'_, f32>) -> Array2<f32> {
        let [output] = self.run([x]);
        output
    }

    /// The output for the vectors `xs[0]`, and for each other array the outputs of its rows as retry rows: row `t` is
    /// the output of token `t` with its vector from that array, after the tokens before it with their vectors from
    /// `xs[0]` (see [`crate::model`]).
    pub(crate) fn run<const N: usize>(&self, xs: [ArrayView2<'_, f32>; N]) -> [Array2<f32>; N] {
        let tokens = xs[0].nrows();
        for x in &xs {
            assert_eq!(x.ncols(), self.hidden(), "the hidden size of `x`");
            assert_eq!(x.nrows(), tokens, "the tokens of the retry rows");
        }
        let weights = &self.weights;
        let value_head_dim = weights.norm.len();
        let projected = xs.map(|x| product(x, weights.qkv.view()));
        let inputs: [Inputs; N] = array::from_fn(|index| self.inputs(xs[index], &projected[0], &projected[index]));

        let mut gated = xs.map(|_| Array2::<f32>::zeros((tokens, weights.z.nrows())));
        // A head needs the tokens in their order, and nothing of the other heads.
        let mut heads: Vec<_> = (0..weights.a.nrows()).map(|head| (head, Vec::new())).collect();
        for gated in &mut gated {
            for ((_, parts), part) in heads
                .iter_mut()
                .zip(gated.axis_chunks_iter_mut(Axis(1), value_head_dim))
            {
                parts.push(part);
            }
        }
        in_parallel(heads, |(head, mut gated)| {
            let mut state = Array2::<f32>::zeros((self.key / self.config.key_heads, value_head_dim));
            for token in 0..tokens {
                let mut rows = inputs.iter().zip(&mut gated);
                let (main, main_gated) = rows.next().expect("the main rows are the first");
                // A retry row starts from the state that the tokens before it left, and leaves none itself.
                for (inputs, gated) in rows {
                    self.step(&mut state.clone(), inputs, token, head, gated.row_mut(token));
                }
                self.step(&mut state, main, token, head, main_gated.row_mut(token));
            }
        });
        gated.map(|gated| product(gated.view(), weights.out.view()))
    }

    /// What the heads read of the tokens `x`, whose projection is `projected`. The convolution reads the tokens before
    /// a token from `past`.
    fn inputs(&self, x: ArrayView2<'_, f32>, past: &Array2<f32>, projected: &Array2<f32>) -> Inputs {
        let weights = &self.weights;
        let rate = weights.a_log.mapv(f32::exp);
        let alpha = (x.dot(&weights.a.t()) + &weights.dt_bias).mapv(softplus) * &rate;
        Inputs {
            qkv: self.convolved(past, projected),
            z: product(x, weights.z.view()),
            alpha: alpha.mapv(|decay| (-decay).exp()),
            beta: x.dot(&weights.b.t()).mapv(sigmoid),
        }
    }

    /// Changes the state of `head` with one token, and writes what the head then reads to `gated`.
    fn step(
        &self,
        state: &mut Array2<f32>,
        inputs: &Inputs,
        token: usize,
        head: usize,
        mut gated: ArrayViewMut1<'_, f32>,
    ) {
        let weights = &self.weights;
        let (key_head_dim, value_head_dim) = state.dim();
        let value_heads_per_key_head = weights.a.nrows() / self.config.key_heads;
        let gate = match self.config.output_gate {
            OutputGate::Silu => silu,
            OutputGate::Sigmoid => sigmoid,
        };

        let key_head = head / value_heads_per_key_head;
        let row = inputs.qkv.row(token);
        let (queries, rest) = row.split_at(Axis(0), self.key);
        let (keys, values) = rest.split_at(Axis(0), self.key);
        let (_, query) = queries.split_at(Axis(0), key_head * key_head_dim);
        let (query, _) = query.split_at(Axis(0), key_head_dim);
        let (_, key) = keys.split_at(Axis(0), key_head * key_head_dim);
        let (key, _) = key.split_at(Axis(0), key_head_dim);
        let (_, value) = values.split_at(Axis(0), head * value_head_dim);
        let (value, _) = value.split_at(Axis(0), value_head_dim);
        let query = unit(query) / (key_head_dim as f32).sqrt();
        let key = unit(key);

        *state *= inputs.alpha[[token, head]];
        let unpredicted = (&value - &key.dot(state)) * inputs.beta[[token, head]];
        for (mut state_row, &key_value) in state.rows_mut().into_iter().zip(&key) {
            state_row.scaled_add(key_value, &unpredicted);
        }
        let read = query.dot(state);

        let mean_square = read.dot(&read) / value_head_dim as f32;
        let scale = 1.0 / (mean_square + self.config.norm_eps).sqrt();
        let start = head * value_head_dim;
        for (index, (&read, &norm)) in read.iter().zip(&weights.norm).enumerate() {
            gated[index] = read * scale * norm * gate(inputs.z[[token, start + index]]);
        }
    }

    /// The causal depthwise convolution along the tokens, and `silu`. `past` and `projected` have shape
    /// `[tokens, channels]`. A token has its own row from `projected`, and those of the tokens before it from `past`.
    fn convolved(&self, past: &Array2<f32>, projected: &Array2<f32>) -> Array2<f32> {
        let conv = &self.weights.conv;
        let kernel = conv.ncols();
        let mut out = Array2::zeros(projected.raw_dim());
        let blocks = out.axis_chunks_iter_mut(Axis(0), ROWS).enumerate().collect();
        in_parallel(blocks, |(block, mut rows)| {
            for (token, mut out) in (block * ROWS..).zip(rows.rows_mut()) {
                for tap in 0..kernel {
                    // The last tap reads the token itself. A tap before the first token reads zeros.
                    let Some(source) = (token + tap + 1).checked_sub(kernel) else {
                        continue;
                    };
                    let rows = if source == token { projected } else { past };
                    let product = &rows.row(source) * &conv.column(tap);
                    out.scaled_add(1.0, &product);
                }
                out.mapv_inplace(silu);
            }
        });
        out
    }
}

/// What the heads read of the tokens of one array.
struct Inputs {
    /// The queries, keys and values after the convolution, of shape `[tokens, channels]`.
    qkv: Array2<f32>,
    /// The output gates before their function, of shape `[tokens, value heads * value head size]`.
    z: Array2<f32>,
    /// The part of the state that is left, of shape `[tokens, value heads]`.
    alpha: Array2<f32>,
    /// The part of the difference that goes into the state, of shape `[tokens, value heads]`.
    beta: Array2<f32>,
}

/// `v` divided by `sqrt(sum of squares + UNIT_EPS)`.
fn unit(v: ArrayView1<'_, f32>) -> Array1<f32> {
    let scale = 1.0 / (v.dot(&v) + UNIT_EPS).sqrt();
    v.mapv(|value| value * scale)
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// `ln(1 + exp(v))`, without an overflow for a large `v`.
fn softplus(v: f32) -> f32 {
    v.max(0.0) + (-v.abs()).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, array};

    use super::{
        GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetError, GatedDeltaNetWeights, OutputGate, sigmoid, silu,
        softplus,
    };
    use crate::parallel::ROWS;

    /// One key head and one value head of size 1, hidden size 3, a kernel of one tap that copies its input.
    /// The hidden state gives the query and the key (`x[0]`), the value (`x[1]`) and all gates (`x[2]`).
    fn weights() -> GatedDeltaNetWeights {
        GatedDeltaNetWeights {
            qkv: array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            conv: array![[1.0], [1.0], [1.0]],
            z: array![[0.0, 0.0, 1.0]],
            a: array![[0.0, 0.0, 1.0]],
            b: array![[0.0, 0.0, 1.0]],
            a_log: array![0.0],
            dt_bias: array![0.0],
            norm: array![1.0],
            out: array![[1.0], [0.0], [0.0]],
        }
    }

    fn config() -> GatedDeltaNetConfig {
        GatedDeltaNetConfig {
            key_heads: 1,
            norm_eps: 1e-6,
            output_gate: OutputGate::Sigmoid,
        }
    }

    #[test]
    fn the_convolution_reads_the_tokens_of_the_block_before() {
        // The taps read 3, 2, 1 and 0 tokens back.
        let conv = Array2::from_shape_fn((3, 4), |(channel, tap)| {
            [1.0, 10.0, 100.0, 1000.0][tap] + channel as f32
        });
        let layer = GatedDeltaNet::new(GatedDeltaNetWeights { conv, ..weights() }, config()).unwrap();
        let tokens = 2 * ROWS + 3;
        let projected = Array2::from_shape_fn((tokens, 3), |(token, channel)| (token * 3 + channel) as f32 * 1e-3);
        let convolved = layer.convolved(&projected, &projected);
        for ((token, channel), &found) in convolved.indexed_iter() {
            let mut sum = 0.0;
            for (tap, back) in (0..4).zip([3, 2, 1, 0]) {
                if back <= token {
                    sum += projected[[token - back, channel]] * layer.weights.conv[[channel, tap]];
                }
            }
            assert_eq!(found, silu(sum), "token {token}, channel {channel}");
        }
    }

    #[test]
    fn two_tokens_follow_the_delta_rule() {
        // With an epsilon of 1, the normalisation keeps the size of the state: s / sqrt(s² + 1).
        let config = GatedDeltaNetConfig {
            norm_eps: 1.0,
            ..config()
        };
        let layer = GatedDeltaNet::new(weights(), config).unwrap();
        let y = layer.forward(array![[50.0, 3.0, 0.5], [80.0, -2.0, 1.5]].view());
        // The query and the key are large, so they are 1 after silu and the normalisation.
        // Token 0: the state is beta * v. Token 1: the state decays, then it moves towards the new value.
        let state_0 = sigmoid(0.5) * silu(3.0);
        let alpha_1 = (-softplus(1.5)).exp();
        let state_1 = alpha_1 * state_0 + sigmoid(1.5) * (silu(-2.0) - alpha_1 * state_0);
        let normalised = |state: f32| state / (state * state + 1.0).sqrt();
        assert!((y[[0, 0]] - normalised(state_0) * sigmoid(0.5)).abs() < 1e-6, "{y}");
        assert!((y[[1, 0]] - normalised(state_1) * sigmoid(1.5)).abs() < 1e-6, "{y}");
        assert_eq!(y.column(1), array![0.0, 0.0]);
    }

    #[test]
    fn two_value_heads_share_a_key_head_and_the_query_is_scaled() {
        // One key head of size 4 and two value heads of size 1. The query and the key are 1 in each of the four
        // places, so both are 0.5 after the normalisation, and the query is 0.25 after its scale.
        let weights = GatedDeltaNetWeights {
            qkv: Array2::from_shape_fn((10, 3), |(row, column)| match (row, column) {
                (0..8, 0) => 1.0,
                (8, 1) => 1.0,
                (9, 1) => -2.0,
                _ => 0.0,
            }),
            conv: Array2::ones((10, 1)),
            z: Array2::zeros((2, 3)),
            a: Array2::zeros((2, 3)),
            b: Array2::zeros((2, 3)),
            a_log: Array1::zeros(2),
            dt_bias: Array1::zeros(2),
            norm: array![3.0],
            out: array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        };
        let config = GatedDeltaNetConfig {
            norm_eps: 1.0,
            ..config()
        };
        let y = GatedDeltaNet::new(weights, config)
            .unwrap()
            .forward(array![[50.0, 3.0, 0.0]].view());
        // The state of a head is k * beta * v in each place, with beta = 0.5. The read is their sum times 0.25.
        for (head, value) in [silu(3.0), silu(-6.0)].into_iter().enumerate() {
            let read = 4.0 * 0.25 * 0.5 * 0.5 * value;
            let expected = read / (read * read + 1.0).sqrt() * 3.0 * sigmoid(0.0);
            assert!((y[[0, head]] - expected).abs() < 1e-6, "{y}");
        }
    }

    #[test]
    fn the_convolution_reads_earlier_tokens_only() {
        let mut two_taps = weights();
        // The value is the value of the token before; the query and the key stay those of the token itself.
        two_taps.conv = array![[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]];
        let layer = GatedDeltaNet::new(two_taps, config()).unwrap();
        let y = layer.forward(array![[50.0, 3.0, 0.0], [50.0, -3.0, 0.0]].view());
        // Token 0 reads a value of zero, so its output is zero. Token 1 reads the value 3 of token 0.
        assert_eq!(y[[0, 0]], 0.0);
        assert!((y[[1, 0]] - 0.5).abs() < 1e-5, "{y}");
    }

    #[test]
    fn the_output_gate_follows_the_configuration() {
        let silu_gate = GatedDeltaNetConfig {
            output_gate: OutputGate::Silu,
            ..config()
        };
        let layer = GatedDeltaNet::new(weights(), silu_gate).unwrap();
        let y = layer.forward(array![[50.0, 3.0, 0.5]].view());
        assert!((y[[0, 0]] - silu(0.5)).abs() < 1e-5, "{y}");
    }

    #[test]
    fn refuses_wrong_shapes_and_key_heads() {
        let refused = |change: fn(&mut GatedDeltaNetWeights), name: &str| {
            let mut wrong = weights();
            change(&mut wrong);
            assert!(
                matches!(
                    GatedDeltaNet::new(wrong, config()),
                    Err(GatedDeltaNetError::Shape { name: found, .. }) if found == name
                ),
                "{name}"
            );
        };
        refused(|w| w.conv = Array2::zeros((4, 1)), "conv");
        refused(|w| w.a = Array2::zeros((1, 4)), "a");
        refused(|w| w.b = Array2::zeros((2, 3)), "b");
        refused(|w| w.b = Array2::zeros((1, 4)), "b");
        refused(|w| w.a_log = Array1::zeros(2), "a_log");
        refused(|w| w.dt_bias = Array1::zeros(2), "dt_bias");
        refused(|w| w.z = Array2::zeros((2, 3)), "z");
        refused(|w| w.z = Array2::zeros((1, 4)), "z");
        refused(|w| w.out = Array2::zeros((3, 2)), "out");
        refused(|w| w.out = Array2::zeros((4, 1)), "out");
        // A hidden size of 0 read from `qkv` is still the size the others must have.
        refused(|w| w.qkv = Array2::zeros((w.qkv.nrows(), 0)), "a");
        let wrong = GatedDeltaNetWeights {
            conv: Array2::zeros((4, 1)),
            ..weights()
        };
        assert_eq!(
            GatedDeltaNet::new(wrong, config()).unwrap_err().to_string(),
            "`conv` has shape [4, 1], expected [3, _]"
        );

        let mut odd = weights();
        odd.qkv = Array2::zeros((4, 3));
        odd.conv = Array2::zeros((4, 1));
        assert_eq!(
            GatedDeltaNet::new(odd, config()).unwrap_err(),
            GatedDeltaNetError::Channels { channels: 4, value: 1 }
        );
        let empty = |change: fn(&mut GatedDeltaNetWeights), name: &'static str| {
            let mut wrong = weights();
            change(&mut wrong);
            assert_eq!(
                GatedDeltaNet::new(wrong, config()).unwrap_err(),
                GatedDeltaNetError::Empty { name }
            );
        };
        empty(|w| w.conv = Array2::zeros((3, 0)), "conv");
        empty(|w| w.a = Array2::zeros((0, 3)), "a");
        empty(|w| w.norm = Array1::zeros(0), "norm");
        for norm_eps in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let wrong = GatedDeltaNetConfig { norm_eps, ..config() };
            assert_eq!(
                GatedDeltaNet::new(weights(), wrong).unwrap_err(),
                GatedDeltaNetError::NormEps
            );
        }
        for key_heads in [0, 2] {
            let wrong = GatedDeltaNetConfig { key_heads, ..config() };
            assert_eq!(
                GatedDeltaNet::new(weights(), wrong).unwrap_err(),
                GatedDeltaNetError::KeyHeads {
                    key_heads,
                    value_heads: 1,
                    key: 1
                }
            );
        }
    }

    #[test]
    fn no_tokens_give_no_output() {
        let layer = GatedDeltaNet::new(weights(), config()).unwrap();
        assert_eq!(layer.forward(Array2::zeros((0, 3)).view()).dim(), (0, 3));
    }

    #[test]
    #[should_panic(expected = "the hidden size of `x`")]
    fn forward_refuses_another_hidden_size() {
        let layer = GatedDeltaNet::new(weights(), config()).unwrap();
        layer.forward(Array2::zeros((1, 2)).view());
    }
}
