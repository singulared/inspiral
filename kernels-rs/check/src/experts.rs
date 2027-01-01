//! Qwen4's mixture of experts: the router's choice held to its formula, the sum of the experts' outputs to the last
//! bit, and a whole block to the CPU reference (`inspiral-qwen4`).
//!
//! The products with the block's matrices are not part of this check: they are computed here, on the CPU.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use inspiral_kernel_abi::k::{moe_combine_gated, softmax_router};
use inspiral_kernel_abi::{self as abi, In, KernelId, Out};
use inspiral_qwen4::moe::{Moe, MoeWeights, Routing};
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, s};

use crate::cases::{Random, furthest, packed, relative};
use crate::hip::{Device, Launch};
use crate::{Outcome, floats, read};

/// The most that a weight may differ from the formula, relative to itself. The exponential is good to 1e-7. Each step
/// of the sum of up to 32 of them is off by 6e-8 at most, which could come to 2e-6 if all went one way, but they do
/// not.
const WEIGHT_TOLERANCE: f64 = 1e-6;

/// The most that a value of the sum with the shared expert may differ from the formula, relative to the sum of its
/// products without their signs.
const SUM_TOLERANCE: f64 = 1e-6;

/// The most that a row of the block's output may differ from the reference, relative to its length. The reference adds
/// the experts in the order of their numbers, the kernel in the order of their weights.
const BLOCK_TOLERANCE: f64 = 2e-6;

const EXPERTS: usize = abi::softmax_router::EXPERTS as usize;

/// The values of a row of the product with the router's matrix, whose last row is the shared expert's.
const ROW: usize = EXPERTS + 1;

/// The experts of a token in Qwen4.
const USED: usize = 8;

/// A fault that the comparison with the reference must see.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Equal logits go to the higher expert.
    Ties,
    /// The weights are those of a softmax over all experts.
    Softmax,
    /// Each expert has the weight of the one before it.
    Slots,
    /// Each token has the gate of the token before it.
    Gate,
}

/// All checks of the mixture of experts.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    for (used, row) in [(1, EXPERTS), (USED, EXPERTS), (USED, ROW), (32, EXPERTS + 7)] {
        let (others, worst) = check_router(device, used, row)?;
        let what = format!("softmax_router, {used} experts a token, rows of {row}");
        let detail = format!("{others} tokens with another choice, a weight off by {worst:.1e} at most");
        outcomes.push((what, others == 0 && worst <= WEIGHT_TOLERANCE, detail));
    }
    for (hidden, used, tokens) in [(2048, USED, 9), (100, 3, 77), (1, 1, 1)] {
        let (different, worst) = check_sum(device, hidden, used, tokens)?;
        let what = format!("moe_combine_gated, {used} experts of {hidden}");
        let detail = format!("{different} sums of the experts differ, with the shared one off by {worst:.1e} at most");
        outcomes.push((what, different == 0 && worst <= SUM_TOLERANCE, detail));
    }
    for (name, block) in [
        ("random experts", Block::random(None)?),
        ("equal logits", Block::random(Some(50))?),
    ] {
        for tokens in [300, 1] {
            let run = block.compare(device, &block.activations(tokens), Fault::None)?;
            let what = format!("mixture of experts, {name}, tokens: {tokens}");
            outcomes.push((what, run.right(), run.to_string()));
        }
        for fault in [Fault::Ties, Fault::Softmax, Fault::Slots, Fault::Gate] {
            // Without equal logits their order is no fault.
            if fault == Fault::Ties && block.contents.is_none() {
                continue;
            }
            let run = block.compare(device, &block.activations(300), fault)?;
            let what = format!("control: mixture of experts, {name}, with wrong {fault:?} must be off");
            outcomes.push((what, run.wrong(fault), run.to_string()));
        }
    }
    Ok(outcomes)
}

/// `softmax_router` over `logits`, a token's every `row` values: the experts and their weights, `used` for each token.
fn route(device: &Device, logits: &[f32], row: usize, used: usize) -> Result<(Vec<u32>, Vec<f32>), Box<dyn Error>> {
    use abi::softmax_router::{BLOCK, LDS_BYTES, MAX_USED};
    let id = KernelId::softmax_router;
    let tokens = (logits.len() - EXPERTS) / row + 1;
    assert!(row >= EXPERTS && used <= MAX_USED as usize);
    let logits = device.buffer(logits)?;
    let (ids, w) = (floats(device, tokens * used)?, floats(device, tokens * used)?);
    let args = softmax_router::Args {
        logits: In(logits.as_ptr()),
        ids: Out(ids.as_ptr().cast()),
        w: Out(w.as_ptr().cast()),
        row: row as u32,
        n_used: used as u32,
    };
    let launch = Launch {
        blocks: [tokens as u32, 1, 1],
        threads: BLOCK,
        lds: LDS_BYTES,
    };
    // SAFETY: the buffers have the logits of all tokens, and `used` experts and weights for each.
    unsafe { device.run::<softmax_router::K>(id, &args, launch) }?;
    Ok((ids.read(id)?, read(&w, id)?))
}

/// The choice by its formula: the `used` largest logits by `f32::total_cmp`, equal ones by their expert, and the
/// softmax over them. The kernel takes the smallest of all floats, a NaN, for the next one.
fn choice(logits: &[f32], used: usize) -> (Vec<u32>, Vec<f64>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let smallest = f32::from_bits(u32::MAX - 1);
    let key = |expert: usize| {
        if logits[expert].to_bits() == u32::MAX {
            smallest
        } else {
            logits[expert]
        }
    };
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    order.truncate(used);
    // The reference and the kernel both round this difference to f32.
    let exp = |&expert: &usize| f64::from(logits[expert] - logits[order[0]]).exp();
    let sum: f64 = order.iter().map(exp).sum();
    let weights = order.iter().map(|expert| exp(expert) / sum).collect();
    (order.iter().map(|&expert| expert as u32).collect(), weights)
}

/// The kinds of logits.
const KINDS: usize = 12;

/// The logits of one token, of a kind that goes with its number.
fn logits(token: usize, random: &mut Random) -> Vec<f32> {
    let mut value = |expert: usize| {
        let (v, pick) = (8.0 * random.signed(), random.signed());
        match token % KINDS {
            // Many equal ones, and all equal.
            0 => v.round(),
            1 => -3.5,
            2 if pick < 0.0 => -0.0,
            2 => 0.0,
            // A few that are infinite, and a few that are not.
            3 if pick > 0.97 => f32::INFINITY,
            4 if pick < 0.98 => f32::NEG_INFINITY,
            // NaNs of either sign, the largest and the smallest of all: a few whose bits are often equal, and many that
            // all differ.
            5 if pick > 0.97 => f32::from_bits(0x7fc0_0000 | (expert as u32 % 3)),
            5 if pick < -0.5 => f32::from_bits(0xffc0_0000 | expert as u32),
            // From the largest finite values down, and in order from either end.
            6 => v * 4e37,
            7 => expert as f32 / 16.0,
            8 => expert as f32 / -16.0,
            // The two smallest of all floats, which count as equal: each of these experts still has its turn once.
            9 if pick < 0.97 => f32::from_bits(u32::MAX - u32::from(pick < 0.0)),
            // Below the normal floats, of either sign, where a kernel that takes them for 0 has another order.
            10 => f32::from_bits(v.to_bits() & 0x807f_ffff),
            _ => v,
        }
    };
    (0..EXPERTS).map(&mut value).collect()
}

/// The tokens whose experts are not the formula's, and the largest difference of a weight. What is between the rows is
/// larger than all logits.
fn check_router(device: &Device, used: usize, row: usize) -> Result<(usize, f64), Box<dyn Error>> {
    let tokens = 620;
    let mut random = Random((used * row) as u64);
    let rows: Vec<Vec<f32>> = (0..tokens).map(|token| logits(token, &mut random)).collect();
    let apart = vec![f32::from_bits(0x7fff_ffff); row - EXPERTS];
    let (ids, weights) = route(device, &rows.join(&apart[..]), row, used)?;
    let (mut others, mut worst) = (0, 0.0_f64);
    for (row, (ids, weights)) in rows.iter().zip(ids.chunks_exact(used).zip(weights.chunks_exact(used))) {
        let expected = choice(row, used);
        others += usize::from(ids != expected.0);
        worst = worst.max(furthest_weight(weights, &expected.1));
    }
    Ok((others, worst))
}

/// The largest difference of a weight, relative to itself, infinite if only one of the two is a NaN.
fn furthest_weight(found: &[f32], expected: &[f64]) -> f64 {
    let pairs = found.iter().zip(expected);
    let off = pairs.map(|(&found, &expected)| match (found.is_nan(), expected.is_nan()) {
        (true, true) => 0.0,
        (false, false) => relative(found, expected),
        _ => f64::INFINITY,
    });
    off.fold(0.0, f64::max)
}

/// What `moe_combine_gated` adds: the experts' outputs, `[tokens, used, hidden]`, and their weights, and the shared
/// expert's output with the gate of each token, `row` values apart.
struct Sum<'a> {
    hidden: usize,
    used: usize,
    d: &'a [f32],
    w: &'a [f32],
    s: &'a [f32],
    gates: &'a [f32],
    row: usize,
}

impl Sum<'_> {
    fn run(&self, device: &Device) -> Result<Vec<f32>, Box<dyn Error>> {
        use abi::moe_combine_gated::{BLOCK, LDS_BYTES, grid};
        let id = KernelId::moe_combine_gated;
        let (len, tokens) = (self.s.len(), self.s.len() / self.hidden);
        assert!(len == tokens * self.hidden && self.d.len() == len * self.used);
        assert!(self.w.len() == tokens * self.used && self.gates.len() > (tokens - 1) * self.row);
        let (d, w) = (device.buffer(self.d)?, device.buffer(self.w)?);
        let (s, gates) = (device.buffer(self.s)?, device.buffer(self.gates)?);
        let y = floats(device, len)?;
        let args = moe_combine_gated::Args {
            d: In(d.as_ptr()),
            w: In(w.as_ptr()),
            s: In(s.as_ptr()),
            gate: In(gates.as_ptr()),
            y: Out(y.as_ptr().cast()),
            n_embd: self.hidden as u32,
            n_used: self.used as u32,
            n: len as u32,
            row: self.row as u32,
        };
        let launch = Launch {
            blocks: [grid(len as u32), 1, 1],
            threads: BLOCK,
            lds: LDS_BYTES,
        };
        // SAFETY: the buffers have the sizes that the assertions above state.
        unsafe { device.run::<moe_combine_gated::K>(id, &args, launch) }?;
        read(&y, id)
    }
}

/// The values of the experts' sum that differ from the sum in f32 in their order, with a shared expert of zeros; and
/// the largest difference with a shared expert, relative to the products without their signs. The experts' outputs have
/// sizes so different that another order gives other bits.
fn check_sum(device: &Device, hidden: usize, used: usize, tokens: usize) -> Result<(usize, f64), Box<dyn Error>> {
    let mut random = Random((hidden * used) as u64);
    let scale = |at: usize| [1e-2, 1.0, 1e3][at / hidden % 3];
    let d: Vec<f32> = (0..tokens * used * hidden)
        .map(|at| random.signed() * scale(at))
        .collect();
    let w: Vec<f32> = (0..tokens * used).map(|_| random.signed().abs()).collect();
    let s: Vec<f32> = (0..tokens * hidden).map(|_| 100.0 * random.signed()).collect();
    // From a gate that is shut to one that is open.
    let gates: Vec<f32> = (0..tokens * 3)
        .map(|at| {
            if at % 3 == 0 {
                120.0 * random.signed().powi(3)
            } else {
                f32::NAN
            }
        })
        .collect();
    let mut of = Sum {
        hidden,
        used,
        d: &d,
        w: &w,
        s: &s,
        gates: &gates,
        row: 3,
    };
    let products = |at: usize| {
        let (token, place) = (at / hidden, at % hidden);
        let (d, w) = (&d[token * used * hidden + place..], &w[token * used..][..used]);
        w.iter().enumerate().map(move |(slot, w)| (d[slot * hidden], *w))
    };
    let mut worst = 0.0_f64;
    for (at, found) in of.run(device)?.into_iter().enumerate() {
        let gate = 1.0 / (1.0 + (-f64::from(gates[at / hidden * 3])).exp());
        let shared = f64::from(s[at]) * gate;
        let products = products(at).map(|(d, w)| f64::from(d) * f64::from(w));
        let (sum, size) = products.fold((shared, shared.abs()), |(sum, size), v| (sum + v, size + v.abs()));
        let off = (f64::from(found) - sum).abs() / size;
        worst = if off.is_nan() { f64::INFINITY } else { worst.max(off) };
    }
    let nothing = vec![0.0; s.len()];
    of.s = &nothing;
    let found = of.run(device)?.into_iter().enumerate();
    let different = found.filter(|(at, found)| {
        let sum = products(*at).map(|(d, w)| d * w).reduce(|sum, v| sum + v);
        sum.is_none_or(|sum| sum.to_bits() != found.to_bits())
    });
    Ok((different.count(), worst))
}

/// A small block with the number of experts that Qwen4 has.
struct Block {
    weights: MoeWeights,
    moe: Moe,
    /// The number of different rows of the router, or `None` if all are different.
    contents: Option<usize>,
}

impl Block {
    fn random(contents: Option<usize>) -> Result<Self, Box<dyn Error>> {
        let (hidden, intermediate) = (96, 24);
        let mut random = Random(contents.unwrap_or(1) as u64);
        let mut values = |len: usize, scale: f32| -> Vec<f32> { (0..len).map(|_| scale * random.signed()).collect() };
        let rows = Array2::from_shape_vec((EXPERTS, hidden), values(EXPERTS * hidden, 0.5))?;
        let router = Array2::from_shape_fn((EXPERTS, hidden), |(expert, input)| {
            rows[[contents.map_or(expert, |contents| expert % contents), input]]
        });
        let mut matrix =
            |outputs: usize, inputs: usize| Array2::from_shape_vec((outputs, inputs), values(outputs * inputs, 0.2));
        let (shared_gate, shared_up) = (matrix(intermediate, hidden)?, matrix(intermediate, hidden)?);
        let shared_down = matrix(hidden, intermediate)?;
        let shared_scale = matrix(1, hidden)?.remove_axis(Axis(0));
        let gate_up = matrix(EXPERTS, 2 * intermediate * hidden)?;
        let down = matrix(EXPERTS, hidden * intermediate)?;
        let weights = MoeWeights {
            router,
            gate_up: gate_up.into_shape_with_order((EXPERTS, 2 * intermediate, hidden))?,
            down: down.into_shape_with_order((EXPERTS, hidden, intermediate))?,
            shared_gate,
            shared_up,
            shared_down,
            shared_scale,
        };
        let moe = Moe::new(weights.clone(), USED)?;
        Ok(Self { weights, moe, contents })
    }

    fn activations(&self, tokens: usize) -> Array2<f32> {
        let mut random = Random(tokens as u64);
        Array2::from_shape_fn((tokens, self.moe.hidden()), |_| random.signed())
    }

    /// The shared expert's output without its gate.
    fn shared(&self, x: ArrayView2<'_, f32>) -> Array2<f32> {
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let weights = &self.weights;
        let gated = x.dot(&weights.shared_gate.t()).mapv(silu) * x.dot(&weights.shared_up.t());
        gated.dot(&weights.shared_down.t())
    }

    /// Both kernels over the tokens of `x`, with `fault`, and the reference.
    fn compare(&self, device: &Device, x: &Array2<f32>, fault: Fault) -> Result<Comparison, Box<dyn Error>> {
        let tokens = x.nrows();
        // The router's product, with the shared expert's gate as the last value of each row.
        let mut all = Array2::zeros((tokens, ROW));
        let logits = x.dot(&self.weights.router.t());
        let step = if fault == Fault::Ties { -1 } else { 1 };
        all.slice_mut(s![.., ..EXPERTS]).assign(&logits.slice(s![.., ..;step]));
        let gates: Array1<f32> = x.dot(&self.weights.shared_scale);
        all.column_mut(EXPERTS).assign(&gates);
        let mut all = packed(&all);

        let (mut ids, mut weights) = route(device, &all, ROW, USED)?;
        if fault == Fault::Ties {
            ids.iter_mut().for_each(|expert| *expert = EXPERTS as u32 - 1 - *expert);
        }
        if let Some(expert) = ids.iter().find(|&&expert| expert as usize >= EXPERTS) {
            return Err(format!("the router names expert {expert}").into());
        }
        let mut routing = Routing {
            indices: Array2::from_shape_vec((tokens, USED), ids.iter().map(|&expert| expert as usize).collect())?,
            weights: Array2::from_shape_vec((tokens, USED), weights.clone())?,
        };
        let outputs: Array3<f32> = self.moe.expert_outputs(x.view(), &routing);

        for (token, weights) in weights.as_chunks_mut::<USED>().0.iter_mut().enumerate() {
            match fault {
                Fault::Softmax => {
                    let most = logits[[token, routing.indices[[token, 0]]]];
                    let of_all: f32 = logits.row(token).iter().map(|logit| (logit - most).exp()).sum();
                    let first = weights[0];
                    weights.iter_mut().for_each(|weight| *weight /= first * of_all);
                }
                Fault::Slots => weights.rotate_right(1),
                _ => (),
            }
        }
        routing.weights = Array2::from_shape_vec((tokens, USED), weights.clone())?;
        if fault == Fault::Gate {
            all.rotate_right(ROW);
        }
        let shared = packed(&self.shared(x.view()));
        let of = Sum {
            hidden: self.moe.hidden(),
            used: USED,
            d: outputs.as_slice().ok_or("the outputs are not in standard layout")?,
            w: &weights,
            s: &shared,
            gates: &all[EXPERTS..],
            row: ROW,
        };
        let output = Array2::from_shape_vec(x.dim(), of.run(device)?)?;
        Ok(self.held(x, &routing, &output))
    }

    /// A routing and an output against the reference's.
    fn held(&self, x: &Array2<f32>, routing: &Routing, output: &Array2<f32>) -> Comparison {
        let expected = self.moe.route(x.view());
        let rows = routing.indices.rows().into_iter().zip(expected.indices.rows());
        let of_reference: Vec<f64> = expected.weights.iter().map(|&weight| weight.into()).collect();
        Comparison {
            others: rows.filter(|(found, expected)| found != expected).count(),
            weight: furthest_weight(&packed(&routing.weights), &of_reference),
            worst: furthest(output, &self.moe.forward(x.view())),
        }
    }
}

/// How far a run is from the reference.
struct Comparison {
    /// The tokens with other experts, or the same in another order.
    others: usize,
    /// The largest difference of a weight.
    weight: f64,
    /// The largest distance of a row of the output.
    worst: f64,
}

impl Comparison {
    fn right(&self) -> bool {
        self.others == 0 && self.weight <= WEIGHT_TOLERANCE && self.worst <= BLOCK_TOLERANCE
    }

    /// Whether the run shows `fault`, and only that: its output is far off, and its choice and its weights only where
    /// `fault` changes them.
    fn wrong(&self, fault: Fault) -> bool {
        let weights = matches!(fault, Fault::Softmax | Fault::Slots);
        fault != Fault::None
            && self.worst > 100.0 * BLOCK_TOLERANCE
            && (self.others > 0) == (fault == Fault::Ties)
            && (self.weight > WEIGHT_TOLERANCE) == weights
    }
}

impl Display for Comparison {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let Self { others, weight, worst } = self;
        write!(
            f,
            "{others} tokens with another choice, a weight off by {weight:.1e} and a row by {worst:.1e} at most"
        )
    }
}

#[cfg(test)]
mod tests {
    use inspiral_qwen4::moe::{Moe, MoeWeights, Routing};
    use ndarray::{Array1, Array2, Array3, Axis};

    use super::{Block, Comparison, EXPERTS, Fault, KINDS, USED, choice, furthest_weight, logits};
    use crate::cases::{Random, furthest};

    const TOKENS: usize = 40;

    /// The formula against the reference, whose router gives its input as the logits. It takes finite ones only.
    #[test]
    fn the_formula_is_the_references() {
        let moe = Moe::new(
            MoeWeights {
                router: Array2::eye(EXPERTS),
                gate_up: Array3::zeros((EXPERTS, 2, EXPERTS)),
                down: Array3::zeros((EXPERTS, EXPERTS, 1)),
                shared_gate: Array2::zeros((1, EXPERTS)),
                shared_up: Array2::zeros((1, EXPERTS)),
                shared_down: Array2::zeros((EXPERTS, 1)),
                shared_scale: Array1::zeros(EXPERTS),
            },
            USED,
        )
        .unwrap();
        let mut random = Random(7);
        for token in (0..6 * KINDS).filter(|token| matches!(token % KINDS, 0 | 1 | 6..=8 | 10 | 11)) {
            let row = logits(token, &mut random);
            let routing = moe.route(Array2::from_shape_vec((1, EXPERTS), row.clone()).unwrap().view());
            let (ids, weights) = choice(&row, USED);
            assert!(
                routing.indices.iter().zip(&ids).all(|(&a, &b)| a == b as usize),
                "token {token}: {ids:?}"
            );
            let off = furthest_weight(routing.weights.as_slice().unwrap(), &weights);
            assert!(off <= 1e-6, "token {token}: {off:.1e}");
        }
    }

    #[test]
    fn the_order_has_a_place_for_every_float() {
        let mut row = vec![f32::NEG_INFINITY; EXPERTS];
        row[3] = -f32::NAN;
        row[10] = 0.0;
        row[9] = -0.0;
        row[20] = 0.0;
        row[200] = f32::NAN;
        row[100] = f32::INFINITY;
        let (ids, weights) = choice(&row, 7);
        assert_eq!(ids, [200, 100, 10, 20, 9, 0, 1]);
        assert!(weights.iter().all(|weight| weight.is_nan()));
        row[200] = -f32::NAN;
        row[100] = -f32::NAN;
        let (ids, weights) = choice(&row, 4);
        assert_eq!(ids, [10, 20, 9, 0]);
        assert_eq!(weights, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]);
        // The smallest float of all is the next one's equal, and the one after that is above both.
        let mut row = vec![f32::from_bits(u32::MAX); EXPERTS];
        row[1] = f32::from_bits(u32::MAX - 1);
        row[5] = f32::from_bits(u32::MAX - 2);
        assert_eq!(choice(&row, 4).0, [5, 0, 1, 2]);
    }

    /// The rows have what their kinds promise, as far as an order can go wrong by it.
    #[test]
    fn each_kind_of_logits_is_there() {
        let mut random = Random(3);
        let rows: Vec<Vec<f32>> = (0..KINDS).map(|token| logits(token, &mut random)).collect();
        let many = |kind: usize, of: fn(f32) -> bool| rows[kind].iter().filter(|&&v| of(v)).count();
        let (zeros, negative) = (many(2, |v| v == 0.0), many(2, |v| v.to_bits() == 1 << 31));
        assert!(zeros == EXPERTS && negative > 50 && negative < 200);
        assert!(many(3, |v| v == f32::INFINITY) > 0 && many(4, |v| v > f32::NEG_INFINITY) < 32);
        assert!(many(5, |v| v.is_nan() && v.is_sign_positive()) > 0 && many(5, |v| v.is_nan()) > 32);
        assert!(many(9, |v| v.to_bits() == u32::MAX) > 50 && many(9, |v| v.to_bits() == u32::MAX - 1) > 50);
        assert!(many(10, |v| v.is_subnormal() || v == 0.0) == EXPERTS);
        assert!(many(10, |v| v > 0.0) > 50 && many(10, |v| v < 0.0) > 50);
    }

    #[test]
    fn a_wrong_weight_is_seen() {
        assert!(furthest_weight(&[0.25, f32::NAN], &[0.25, f64::NAN]) == 0.0);
        assert!(furthest_weight(&[0.25, 0.75], &[0.25, 0.7501]) > 1e-4);
        assert!(furthest_weight(&[f32::NAN, 0.75], &[0.25, 0.75]).is_infinite());
        assert!(furthest_weight(&[0.25, 0.75], &[f64::NAN, 0.75]).is_infinite());
    }

    /// The reference's routing with what `change` makes of it, and its output with that.
    fn with(block: &Block, change: impl Fn(&mut Routing)) -> Comparison {
        let x = block.activations(TOKENS);
        let mut routing = block.moe.route(x.view());
        change(&mut routing);
        let output = block.moe.forward_routed(x.view(), &routing);
        block.held(&x, &routing, &output)
    }

    #[test]
    fn the_reference_is_right() {
        for contents in [None, Some(50)] {
            let run = with(&Block::random(contents).unwrap(), |_| ());
            assert!(run.right() && run.others == 0 && run.worst == 0.0, "{run}");
            for fault in [Fault::None, Fault::Ties, Fault::Softmax, Fault::Slots, Fault::Gate] {
                assert!(!run.wrong(fault), "{fault:?}: {run}");
            }
        }
    }

    #[test]
    fn a_wrong_run_is_seen() {
        let block = Block::random(None).unwrap();
        for token in [0, TOKENS - 1] {
            // Another expert in the last place, and two in the other order, which gives the same sum.
            let run = with(&block, |routing| {
                let free = (0..EXPERTS).find(|expert| routing.indices.row(token).iter().all(|i| i != expert));
                routing.indices[[token, USED - 1]] = free.unwrap();
            });
            assert!(run.others == 1 && !run.right() && run.wrong(Fault::Ties), "{run}");
            let run = with(&block, |routing| {
                routing.indices.swap([token, 0], [token, 1]);
                routing.weights.swap([token, 0], [token, 1]);
            });
            assert!(run.others == 1 && run.worst == 0.0 && !run.right(), "{run}");
            // A weight that is off, and an output.
            let run = with(&block, |routing| routing.weights[[token, 2]] *= 1.01);
            assert!(
                run.others == 0 && !run.right() && run.wrong(Fault::Slots) && !run.wrong(Fault::Gate),
                "{run}"
            );
            for (factor, right) in [(1.000_001, true), (1.000_01, false), (f32::NAN, false)] {
                let x = block.activations(TOKENS);
                let mut output = block.moe.forward(x.view());
                output.row_mut(token).mapv_inplace(|value| value * factor);
                let run = block.held(&x, &block.moe.route(x.view()), &output);
                assert_eq!(run.right(), right, "token {token}, factor {factor}: {run}");
            }
        }
    }

    /// The reference's own parts give its output, so that a run differs from it by the kernels alone.
    #[test]
    fn the_shared_expert_is_the_references() {
        let block = Block::random(None).unwrap();
        let x = block.activations(TOKENS);
        let routing = block.moe.route(x.view());
        let nothing = Array3::zeros((TOKENS, USED, block.moe.hidden()));
        let expected = block.moe.combine(x.view(), &routing, nothing.view());
        let gate = x.dot(&block.weights.shared_scale).mapv(|v| 1.0 / (1.0 + (-v).exp()));
        let found = block.shared(x.view()) * gate.insert_axis(Axis(1));
        let off = furthest(&found, &expected);
        assert!(off <= 1e-6, "{off:.1e}");
    }

    /// With equal logits the edge of a choice falls within a group of them: the next expert of the last one's group is
    /// not chosen.
    #[test]
    fn equal_logits_are_cut() {
        let block = Block::random(Some(50)).unwrap();
        let routing = block.moe.route(block.activations(TOKENS).view());
        let router = &block.weights.router;
        let cut = routing.indices.rows().into_iter().filter(|experts| {
            let (last, next) = (experts[USED - 1], experts[USED - 1] + 50);
            next < EXPERTS && router.row(last) == router.row(next) && experts.iter().all(|&expert| expert != next)
        });
        assert!(cut.count() > TOKENS / 2);
    }

    /// Each limit alone, just inside and just outside.
    #[test]
    fn each_limit_holds() {
        let run = |others, weight, worst| Comparison { others, weight, worst };
        assert!(run(0, 0.9e-6, 1.9e-6).right());
        assert!(!run(1, 0.0, 0.0).right() && !run(0, 1.1e-6, 0.0).right() && !run(0, 0.0, 2.1e-6).right());
        for fault in [Fault::None, Fault::Ties, Fault::Softmax, Fault::Slots, Fault::Gate] {
            let weights = matches!(fault, Fault::Softmax | Fault::Slots);
            assert_eq!(
                run(0, 0.0, 1.0).wrong(fault),
                fault == Fault::Gate,
                "{fault:?}, only off"
            );
            assert_eq!(run(0, 1.1e-6, 1.0).wrong(fault), weights, "{fault:?}, other weights");
            assert_eq!(
                run(3, 0.0, 1.0).wrong(fault),
                fault == Fault::Ties,
                "{fault:?}, another choice"
            );
            assert!(!run(3, 1.0, 1.0).wrong(fault), "{fault:?}, both");
            let hardly = [run(0, 0.0, 1.9e-4), run(0, 1.0, 1.9e-4), run(3, 0.0, 1.9e-4)];
            assert!(hardly.iter().all(|run| !run.wrong(fault)), "{fault:?}, hardly off");
        }
    }
}
