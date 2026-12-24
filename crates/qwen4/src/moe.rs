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

use ndarray::{Array1, Array2, Array3, ArrayView2, ArrayView3, Axis};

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

    /// The block with the matrices of its experts replaced. The router and the shared expert stay.
    ///
    /// # Errors
    ///
    /// Returns a [`MoeError`] if `gate_up` or `down` does not have the shape that the other parameters require.
    pub fn with_experts(&self, gate_up: Array3<f32>, down: Array3<f32>) -> Result<Self, MoeError> {
        let weights = &self.weights;
        let weights = MoeWeights {
            router: weights.router.clone(),
            gate_up,
            down,
            shared_gate: weights.shared_gate.clone(),
            shared_up: weights.shared_up.clone(),
            shared_down: weights.shared_down.clone(),
            shared_scale: weights.shared_scale.clone(),
        };
        Self::new(weights, self.top_k)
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
        self.combine(x, routing, self.expert_outputs(x, routing).view())
    }

    /// What each chosen expert computes for its token, without the routing's weight. The result has shape
    /// `[tokens, top_k, hidden]`, with the experts of a token in the order of `routing`.
    ///
    /// # Panics
    ///
    /// Panics as [`Moe::forward_routed`] does.
    pub fn expert_outputs(&self, x: ArrayView2<'_, f32>, routing: &Routing) -> Array3<f32> {
        self.check(x, routing);
        let weights = &self.weights;
        let intermediate = weights.down.dim().2;
        let (tokens, top_k) = routing.indices.dim();
        let mut outputs = Array3::zeros((tokens, top_k, self.hidden()));

        // Each expert computes all of its tokens in one matrix product.
        let mut jobs: Vec<_> = (0..self.experts())
            .map(|expert| (expert, Vec::new(), Vec::new()))
            .collect();
        for (((token, _), &expert), output) in routing.indices.indexed_iter().zip(outputs.lanes_mut(Axis(2))) {
            jobs[expert].1.push(token);
            jobs[expert].2.push(output);
        }
        jobs.retain(|(_, tokens, _)| !tokens.is_empty());
        // The experts with the most tokens first, so that no long job is left for the end.
        jobs.sort_by_key(|(_, tokens, _)| Reverse(tokens.len()));
        in_parallel(jobs, |(expert, tokens, outputs)| {
            let gate_up = x
                .select(Axis(0), &tokens)
                .dot(&weights.gate_up.index_axis(Axis(0), expert).t());
            let (gate, up) = gate_up.view().split_at(Axis(1), intermediate);
            let results = (gate.mapv(silu) * up).dot(&weights.down.index_axis(Axis(0), expert).t());
            for (mut output, result) in outputs.into_iter().zip(results.outer_iter()) {
                output.assign(&result);
            }
        });
        outputs
    }

    /// The block's output from the outputs of the chosen experts, which can come from another block with the same
    /// sizes: their sum with the routing's weights, plus the shared expert. `outputs` has the shape that
    /// [`Moe::expert_outputs`] gives.
    ///
    /// # Panics
    ///
    /// Panics as [`Moe::forward_routed`] does, or if `outputs` has another shape.
    pub fn combine(&self, x: ArrayView2<'_, f32>, routing: &Routing, outputs: ArrayView3<'_, f32>) -> Array2<f32> {
        self.check(x, routing);
        let (tokens, top_k) = routing.indices.dim();
        assert_eq!(
            outputs.dim(),
            (tokens, top_k, self.hidden()),
            "the shape of the experts' outputs"
        );
        let weights = &self.weights;
        // Both sides of this product are in standard layout, as in `Mixer::normalised`, so that the rounding does not
        // depend on their layout.
        let shared_scale = weights.shared_scale.as_standard_layout();
        let mut out = Array2::zeros((tokens, self.hidden()));
        let blocks = out
            .axis_chunks_iter_mut(Axis(0), ROWS)
            .zip(x.axis_chunks_iter(Axis(0), ROWS))
            .zip(outputs.axis_chunks_iter(Axis(0), ROWS))
            .enumerate();
        in_parallel(blocks.collect(), |(block, ((mut out, x), outputs))| {
            for (row, (mut out, outputs)) in out.rows_mut().into_iter().zip(outputs.outer_iter()).enumerate() {
                let token = block * ROWS + row;
                // The sum is in the order of the experts' numbers.
                let mut slots: Vec<usize> = (0..top_k).collect();
                slots.sort_by_key(|&slot| routing.indices[[token, slot]]);
                for slot in slots {
                    out.scaled_add(routing.weights[[token, slot]], &outputs.row(slot));
                }
            }
            let gated = x.dot(&weights.shared_gate.t()).mapv(silu) * x.dot(&weights.shared_up.t());
            let shared = gated.dot(&weights.shared_down.t());
            let scale = x.as_standard_layout().dot(&shared_scale).mapv(sigmoid);
            out += &(shared * scale.insert_axis(Axis(1)));
        });
        out
    }

    fn check(&self, x: ArrayView2<'_, f32>, routing: &Routing) {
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
    use ndarray::{Array1, Array2, Array3, Axis, ShapeBuilder, Slice, array};

    use super::{Moe, MoeError, MoeWeights, Routing, silu};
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
    fn the_layout_of_the_input_and_of_the_scale_does_not_change_the_bits() {
        // 300 values a row, and more than one block of rows: a sum in another order rounds some of them differently.
        let value =
            |seed: usize| move |(row, column): (usize, usize)| ((row * 301 + column * 17 + seed) as f32 * 0.7).sin();
        let experts = |rows, columns| {
            Array3::from_shape_fn((2, rows, columns), |(expert, row, column)| value(expert)((row, column)))
        };
        let weights = MoeWeights {
            router: Array2::from_shape_fn((2, 300), value(0)),
            gate_up: experts(6, 300),
            down: experts(300, 3),
            shared_gate: Array2::from_shape_fn((3, 300), value(1)),
            shared_up: Array2::from_shape_fn((3, 300), value(2)),
            shared_down: Array2::from_shape_fn((300, 3), value(3)),
            shared_scale: Array1::from_shape_fn(300, |index| value(4)((0, index))),
        };
        let mut reversed = weights.clone();
        reversed.shared_scale = Array1::from_shape_fn(300, |index| value(4)((0, 299 - index)));
        reversed.shared_scale.invert_axis(Axis(0));
        assert_eq!(reversed.shared_scale, weights.shared_scale);
        let moe = Moe::new(weights, 1).unwrap();
        let by_rows = Array2::from_shape_fn((ROWS + 9, 300), value(5));
        let by_columns = Array2::from_shape_fn((ROWS + 9, 300).f(), value(5));
        assert_eq!(by_rows, by_columns);
        let expected = moe.forward(by_rows.view());
        assert_eq!(moe.forward(by_columns.view()), expected);
        assert_eq!(Moe::new(reversed, 1).unwrap().forward(by_rows.view()), expected);
    }

    #[test]
    fn the_sum_is_in_the_order_of_the_experts_numbers() {
        let moe = Moe::new(
            MoeWeights {
                router: Array2::zeros((3, 2)),
                gate_up: Array3::zeros((3, 2, 2)),
                down: Array3::zeros((3, 2, 1)),
                ..weights()
            },
            3,
        )
        .unwrap();
        let routing = Routing {
            indices: array![[2, 0, 1]],
            weights: array![[1.0, 1.0, 1.0]],
        };
        // In the order of the routing, the 1 is lost in the first sum.
        let outputs = array![[[1.0, 1.0], [1e8, 1e8], [-1e8, -1e8]]];
        let sum = moe.combine(array![[2.0, 1.0]].view(), &routing, outputs.view());
        assert_eq!(sum, array![[1.0, 1.0]]);
    }

    #[test]
    fn a_token_that_names_an_expert_twice_counts_it_twice() {
        let moe = Moe::new(weights(), 1).unwrap();
        let x = array![[2.0, 1.0]];
        let twice = Routing {
            indices: array![[0, 0]],
            weights: array![[0.25, 0.5]],
        };
        let one = moe.forward(x.view());
        assert_eq!(moe.forward_routed(x.view(), &twice), one * 0.75);
    }

    #[test]
    fn other_experts_keep_the_router_and_the_shared_expert() {
        let shared = MoeWeights {
            shared_gate: array![[1.0, 0.0]],
            shared_up: array![[1.0, 0.0]],
            shared_down: array![[1.0], [1.0]],
            ..weights()
        };
        let moe = Moe::new(shared, 1).unwrap();
        let x = array![[2.0, 1.0]];
        let silent = moe
            .with_experts(Array3::zeros((2, 2, 2)), Array3::zeros((2, 2, 1)))
            .unwrap();
        // The router chooses expert 0, which writes to the first output only. Half of the shared expert is left.
        assert_eq!(silent.route(x.view()), moe.route(x.view()));
        let half = silu(2.0) * 2.0 * 0.5;
        assert_eq!(silent.forward(x.view()), array![[half, half]]);
        assert_eq!(moe.forward(x.view()), array![[silu(2.0) * 2.0 + half, half]]);

        let wrong = moe.with_experts(Array3::zeros((1, 2, 2)), Array3::zeros((2, 2, 1)));
        assert!(matches!(wrong, Err(MoeError::Shape { name: "gate_up", .. })));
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
