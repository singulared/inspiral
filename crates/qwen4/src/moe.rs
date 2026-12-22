//! The mixture-of-experts block that follows every attention layer.
//!
//! For one token with hidden state `x`:
//!
//! 1. The router gives one logit for each expert: `router · x`.
//! 2. The `top_k` experts with the largest logits are chosen. Their weights are the softmax of their own logits,
//!    so the weights of one token sum to 1.
//! 3. Each chosen expert `e` computes `down[e] · (silu(g) * u)`, where `g` is the first half and `u` is the second
//!    half of `gate_up[e] · x`.
//! 4. The shared expert computes `shared_down · (silu(shared_gate · x) * (shared_up · x))` for every token. Its
//!    result is scaled by `sigmoid(shared_scale · x)`.
//! 5. The output is the weighted sum of the chosen experts plus the scaled shared expert.
//!
//! This is the block with the configuration's `norm_topk_prob` on, which is its default and the published model's
//! value. All arithmetic is in `f32`. The published weights are `bf16`; a `bf16` evaluation of the same weights
//! rounds differently, and near a tie it can choose other experts.

use std::cmp::Reverse;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use ndarray::{Array1, Array2, Array3, ArrayView2, Axis};

use crate::parallel::{ROWS, in_parallel};
use crate::shape::{Expected, fits};

/// The parameters of one block. The names in the model's files are relative to the block (`…layers.N.mlp.`).
///
/// `router` gives the number of experts and the hidden size; the other shapes must agree with it.
#[derive(Debug, Clone)]
pub struct MoeWeights {
    /// `gate.weight`, shape `[experts, hidden]`.
    pub router: Array2<f32>,
    /// `experts.gate_up_proj`, shape `[experts, 2 * intermediate, hidden]`.
    pub gate_up: Array3<f32>,
    /// `experts.down_proj`, shape `[experts, hidden, intermediate]`.
    pub down: Array3<f32>,
    /// `shared_expert.gate_proj.weight`, shape `[shared_intermediate, hidden]`.
    pub shared_gate: Array2<f32>,
    /// `shared_expert.up_proj.weight`, shape `[shared_intermediate, hidden]`.
    pub shared_up: Array2<f32>,
    /// `shared_expert.down_proj.weight`, shape `[hidden, shared_intermediate]`.
    pub shared_down: Array2<f32>,
    /// `shared_expert_gate.weight` as a vector, shape `[hidden]`.
    pub shared_scale: Array1<f32>,
}

/// The reason why [`Moe::new`] refused its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MoeError {
    /// A parameter does not have the shape that the other parameters require.
    Shape {
        /// The field of [`MoeWeights`].
        name: &'static str,
        /// The shape that the other parameters require. `None` stands for a size that this parameter itself gives.
        expected: Vec<Option<usize>>,
        /// The shape of the parameter.
        found: Vec<usize>,
    },
    /// `top_k` is 0 or larger than the number of experts.
    TopK {
        /// The value given.
        top_k: usize,
        /// The number of experts.
        experts: usize,
    },
}

impl Display for MoeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { name, expected, found } => {
                write!(f, "`{name}` has shape {found:?}, expected {}", Expected(expected))
            }
            Self::TopK { top_k, experts } => write!(f, "top_k is {top_k}, expected 1 to {experts}"),
        }
    }
}

impl Error for MoeError {}

/// The router's choice for a sequence of tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// The chosen experts of each token, largest logit first, shape `[tokens, top_k]`.
    ///
    /// [`Moe::route`] orders equal logits by expert number (and `-0.0` after `0.0`). This rule is the reference's
    /// own: transformers gives no fixed order for equal logits.
    pub indices: Array2<usize>,
    /// The weights of the chosen experts, in the same order, shape `[tokens, top_k]`. Each row sums to 1.
    pub weights: Array2<f32>,
}

/// One mixture-of-experts block.
#[derive(Debug, Clone)]
pub struct Moe {
    weights: MoeWeights,
    top_k: usize,
}

impl Moe {
    /// Makes a block from its parameters and the number of experts that the router chooses for each token.
    pub fn new(weights: MoeWeights, top_k: usize) -> Result<Self, MoeError> {
        let (experts, hidden) = weights.router.dim();
        let check = |name, found: &[usize], expected: &[Option<usize>]| {
            if fits(found, expected) {
                Ok(())
            } else {
                Err(MoeError::Shape {
                    name,
                    expected: expected.to_vec(),
                    found: found.to_vec(),
                })
            }
        };
        check("down", weights.down.shape(), &[Some(experts), Some(hidden), None])?;
        let intermediate = weights.down.dim().2;
        check(
            "gate_up",
            weights.gate_up.shape(),
            &[Some(experts), Some(2 * intermediate), Some(hidden)],
        )?;
        check("shared_gate", weights.shared_gate.shape(), &[None, Some(hidden)])?;
        let shared = weights.shared_gate.nrows();
        check("shared_up", weights.shared_up.shape(), &[Some(shared), Some(hidden)])?;
        check(
            "shared_down",
            weights.shared_down.shape(),
            &[Some(hidden), Some(shared)],
        )?;
        check("shared_scale", weights.shared_scale.shape(), &[Some(hidden)])?;
        if top_k == 0 || top_k > experts {
            return Err(MoeError::TopK { top_k, experts });
        }
        Ok(Self { weights, top_k })
    }

    /// The number of experts.
    pub fn experts(&self) -> usize {
        self.weights.router.nrows()
    }

    /// The size of the hidden state.
    pub fn hidden(&self) -> usize {
        self.weights.router.ncols()
    }

    /// Chooses the experts of each token. `x` has shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size.
    pub fn route(&self, x: ArrayView2<'_, f32>) -> Routing {
        assert_eq!(x.ncols(), self.hidden(), "the hidden size of `x`");
        let logits = x.dot(&self.weights.router.t());
        let mut indices = Array2::zeros((x.nrows(), self.top_k));
        let mut weights = Array2::zeros((x.nrows(), self.top_k));
        for (token, row) in logits.outer_iter().enumerate() {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            order.truncate(self.top_k);
            // The softmax of the chosen logits. The largest is first, so no exponent is above 0.
            let exps: Vec<f32> = order
                .iter()
                .map(|&expert| (row[expert] - row[order[0]]).exp())
                .collect();
            let sum: f32 = exps.iter().sum();
            for (slot, (&expert, exp)) in order.iter().zip(exps).enumerate() {
                indices[[token, slot]] = expert;
                weights[[token, slot]] = exp / sum;
            }
        }
        Routing { indices, weights }
    }

    /// Computes the block's output for each token. `x` and the result have shape `[tokens, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size.
    pub fn forward(&self, x: ArrayView2<'_, f32>) -> Array2<f32> {
        self.forward_routed(x, &self.route(x))
    }

    /// As [`Moe::forward`], with a routing that the caller gives.
    ///
    /// # Panics
    ///
    /// Panics if the second dimension of `x` is not the hidden size, if `routing.indices` and `routing.weights`
    /// do not have the same shape with one row for each token, or if `routing` names an expert that the block does
    /// not have.
    pub fn forward_routed(&self, x: ArrayView2<'_, f32>, routing: &Routing) -> Array2<f32> {
        assert_eq!(x.ncols(), self.hidden(), "the hidden size of `x`");
        assert_eq!(
            routing.indices.dim(),
            routing.weights.dim(),
            "the shapes of the routing's indices and weights"
        );
        assert_eq!(
            routing.indices.nrows(),
            x.nrows(),
            "the routing's rows and the tokens of `x`"
        );
        if let Some(expert) = routing.indices.iter().find(|&&expert| expert >= self.experts()) {
            panic!(
                "the routing names expert {expert}, but the block has {} experts",
                self.experts()
            );
        }
        let weights = &self.weights;
        let intermediate = weights.down.dim().2;
        let mut out = Array2::zeros(x.raw_dim());

        // Each expert computes all of its tokens in one matrix product.
        let mut tokens_of: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.experts()];
        for (((token, _), &expert), &weight) in routing.indices.indexed_iter().zip(&routing.weights) {
            tokens_of[expert].push((token, weight));
        }
        let mut results: Vec<Array2<f32>> = vec![Array2::zeros((0, self.hidden())); self.experts()];
        let experts = results.iter_mut().zip(&tokens_of).enumerate();
        let mut experts: Vec<_> = experts.filter(|(_, (_, tokens))| !tokens.is_empty()).collect();
        // The experts with the most tokens first, so that no long job is left for the end.
        experts.sort_by_key(|(_, (_, tokens))| Reverse(tokens.len()));
        in_parallel(experts, |(expert, (result, tokens))| {
            let rows: Vec<usize> = tokens.iter().map(|&(token, _)| token).collect();
            let gate_up = x
                .select(Axis(0), &rows)
                .dot(&weights.gate_up.index_axis(Axis(0), expert).t());
            let (gate, up) = gate_up.view().split_at(Axis(1), intermediate);
            *result = (gate.mapv(silu) * up).dot(&weights.down.index_axis(Axis(0), expert).t());
        });
        // The sum of a token is in the order of the experts.
        for (tokens, result) in tokens_of.iter().zip(&results) {
            for (&(token, weight), result) in tokens.iter().zip(result.outer_iter()) {
                out.row_mut(token).scaled_add(weight, &result);
            }
        }

        let blocks = x
            .axis_chunks_iter(Axis(0), ROWS)
            .zip(out.axis_chunks_iter_mut(Axis(0), ROWS));
        in_parallel(blocks.collect(), |(x, mut out)| {
            let gated = x.dot(&weights.shared_gate.t()).mapv(silu) * x.dot(&weights.shared_up.t());
            let shared = gated.dot(&weights.shared_down.t());
            let scale = x.dot(&weights.shared_scale).mapv(sigmoid);
            out += &(shared * scale.insert_axis(Axis(1)));
        });
        out
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2, Array3, Axis, Slice, array};

    use super::{Moe, MoeError, MoeWeights, Routing};
    use crate::parallel::ROWS;

    /// Two experts, hidden size 2, intermediate size 1. The router's logits are the token's two values.
    fn weights() -> MoeWeights {
        MoeWeights {
            router: array![[1.0, 0.0], [0.0, 1.0]],
            gate_up: array![[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]],
            down: array![[[1.0], [0.0]], [[0.0], [1.0]]],
            shared_gate: Array2::zeros((1, 2)),
            shared_up: Array2::zeros((1, 2)),
            shared_down: Array2::zeros((2, 1)),
            shared_scale: Array1::zeros(2),
        }
    }

    #[test]
    fn routes_to_the_largest_logits_and_orders_ties_by_expert() {
        let moe = Moe::new(weights(), 2).unwrap();
        let routing = moe.route(array![[1.0, 3.0], [2.0, 2.0]].view());
        assert_eq!(routing.indices, array![[1, 0], [0, 1]]);
        let e2 = 2.0f32.exp();
        assert!((routing.weights[[0, 0]] - e2 / (1.0 + e2)).abs() < 1e-6);
        assert_eq!(routing.weights.row(1), array![0.5, 0.5]);
    }

    #[test]
    fn one_expert_computes_silu_gate_times_up() {
        let moe = Moe::new(weights(), 1).unwrap();
        let y = moe.forward(array![[2.0, 1.0]].view());
        // Expert 0 has gate = up = 2, and it writes to the first output: silu(2) * 2.
        let expected = 2.0 / (1.0 + (-2.0f32).exp()) * 2.0;
        assert!((y[[0, 0]] - expected).abs() < 1e-6);
        assert_eq!(y[[0, 1]], 0.0);
    }

    #[test]
    fn a_token_in_any_block_has_the_bits_that_it_has_alone() {
        let value = |seed: usize| move |(row, column): (usize, usize)| ((row * 31 + column + seed) as f32 * 0.37).sin();
        let experts = |seed: usize, rows, columns| {
            Array3::from_shape_fn((6, rows, columns), |(expert, row, column)| {
                value(seed + 7 * expert)((row, column))
            })
        };
        let weights = MoeWeights {
            router: Array2::from_shape_fn((6, 8), value(0)),
            gate_up: experts(1, 10, 8),
            down: experts(2, 8, 5),
            shared_gate: Array2::from_shape_fn((3, 8), value(3)),
            shared_up: Array2::from_shape_fn((3, 8), value(4)),
            shared_down: Array2::from_shape_fn((8, 3), value(5)),
            shared_scale: Array1::from_shape_fn(8, |index| value(6)((0, index))),
        };
        let moe = Moe::new(weights, 3).unwrap();
        let tokens = 2 * ROWS + 3;
        let x = Array2::from_shape_fn((tokens, 8), value(8));
        let output = moe.forward(x.view());
        for token in 0..tokens {
            let row = Slice::from(token..token + 1);
            let alone = moe.forward(x.slice_axis(Axis(0), row));
            assert_eq!(alone, output.slice_axis(Axis(0), row), "token {token}");
        }
    }

    #[test]
    fn refuses_wrong_shapes_and_top_k() {
        let refused = |change: fn(&mut MoeWeights), name: &str| {
            let mut wrong = weights();
            change(&mut wrong);
            assert!(
                matches!(Moe::new(wrong, 1), Err(MoeError::Shape { name: found, .. }) if found == name),
                "{name}"
            );
        };
        refused(|w| w.down = Array3::zeros((2, 3, 1)), "down");
        refused(|w| w.down = Array3::zeros((3, 2, 1)), "down");
        refused(|w| w.gate_up = Array3::zeros((2, 3, 2)), "gate_up");
        refused(|w| w.gate_up = Array3::zeros((3, 2, 2)), "gate_up");
        refused(|w| w.gate_up = Array3::zeros((2, 2, 3)), "gate_up");
        refused(|w| w.shared_gate = Array2::zeros((1, 3)), "shared_gate");
        refused(|w| w.shared_up = Array2::zeros((2, 2)), "shared_up");
        refused(|w| w.shared_up = Array2::zeros((1, 3)), "shared_up");
        refused(|w| w.shared_down = Array2::zeros((2, 2)), "shared_down");
        refused(|w| w.shared_down = Array2::zeros((3, 1)), "shared_down");
        refused(|w| w.shared_scale = Array1::zeros(3), "shared_scale");
        // A size of 0 read from one parameter is still a size the others must have.
        refused(|w| w.router = Array2::zeros((2, 0)), "down");
        refused(|w| w.down = Array3::zeros((2, 2, 0)), "gate_up");
        refused(|w| w.shared_gate = Array2::zeros((0, 2)), "shared_up");
        let wrong = MoeWeights {
            down: Array3::zeros((2, 3, 1)),
            ..weights()
        };
        assert_eq!(
            Moe::new(wrong, 1).unwrap_err().to_string(),
            "`down` has shape [2, 3, 1], expected [2, 2, _]"
        );
        assert_eq!(
            Moe::new(weights(), 3).unwrap_err(),
            MoeError::TopK { top_k: 3, experts: 2 }
        );
        assert_eq!(
            Moe::new(weights(), 0).unwrap_err(),
            MoeError::TopK { top_k: 0, experts: 2 }
        );
    }

    #[test]
    fn forward_routed_uses_the_routing_of_the_caller() {
        let moe = Moe::new(weights(), 1).unwrap();
        let routing = Routing {
            indices: array![[1]],
            weights: array![[0.5]],
        };
        let y = moe.forward_routed(array![[2.0, 1.0]].view(), &routing);
        // Expert 1 has gate = up = 1, and it writes to the second output: silu(1) * 1, with weight 0.5.
        let expected = 0.5 / (1.0 + (-1.0f32).exp());
        assert_eq!(y[[0, 0]], 0.0);
        assert!((y[[0, 1]] - expected).abs() < 1e-6);
    }

    #[test]
    fn no_tokens_give_no_output() {
        let moe = Moe::new(weights(), 2).unwrap();
        assert_eq!(moe.forward(Array2::zeros((0, 2)).view()).dim(), (0, 2));
    }

    #[test]
    #[should_panic(expected = "the routing's rows and the tokens")]
    fn forward_routed_refuses_a_routing_with_too_few_rows() {
        let moe = Moe::new(weights(), 1).unwrap();
        let routing = Routing {
            indices: array![[1]],
            weights: array![[1.0]],
        };
        moe.forward_routed(Array2::zeros((2, 2)).view(), &routing);
    }

    #[test]
    #[should_panic(expected = "names expert 2")]
    fn forward_routed_refuses_an_unknown_expert() {
        let moe = Moe::new(weights(), 1).unwrap();
        let routing = Routing {
            indices: array![[2]],
            weights: array![[1.0]],
        };
        moe.forward_routed(Array2::zeros((1, 2)).view(), &routing);
    }
}
