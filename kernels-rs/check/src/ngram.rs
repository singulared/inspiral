//! Qwen4's n-gram embedding: its gates and its convolution, held to their formulas and to the CPU reference
//! (`inspiral-qwen4`).
//!
//! The convolution reads tokens before the token's own, so the layer has a state. A text must give the same bits
//! whole, in chunks, and a few tokens at once in a lane. The products with the layer's two matrices are not part of
//! this check: they are computed here, on the CPU.

use std::error::Error;
use std::iter::repeat_n;
use std::ops::Range;

use half::f16;
use inspiral_kernel_abi::k::{kda_put, kda_win, ngram_conv, ngram_gates};
use inspiral_kernel_abi::{self as abi, F16, In, KdaEntry, KernelId, Out};
use inspiral_qwen4::ngram_embedding::{
    NgramEmbedding, NgramEmbeddingConfig, NgramEmbeddingError, NgramHash, NgramHashWeights, NgramLayerWeights,
};
use ndarray::{Array1, Array2, Axis, s};

use crate::cases::{Random, distance, furthest, packed, relative};
use crate::hip::{Buffer, Device, HipError, Launch};
use crate::{Guarded, MARK, Outcome, floats, read};

/// The most that a gate's product of the query and the key may be off, relative to the sum of its terms' sizes, and the
/// most that a scale, and a branch of the output relative to its length, may differ from the formula. A sum adds the
/// values of a branch, 2,048 at most, in 32 lanes, each step with an error of 6e-8 of its sum.
const TOLERANCE: f64 = 5e-6;

/// The most that a gate may differ from those of the products that [`TOLERANCE`] allows, relative to itself: a root, an
/// exponential and a quotient.
const GATE_TOLERANCE: f64 = 1e-6;

/// The most that a branch of the stream may differ from the reference, relative to its length. A gate has the root of
/// its product, which makes more of a rounding near 0: the reference is itself off by up to a tenth of this against the
/// same layer in f64 (the tests below), at a product of 1e-4, and by 2e-6 elsewhere.
const LAYER_TOLERANCE: f64 = 1e-4;

const BRANCHES: usize = abi::ngram_embedding::BRANCHES as usize;
const TAPS: usize = abi::ngram_embedding::TAPS as usize;
const STEP: usize = abi::ngram_embedding::STEP as usize;
/// The rows that a token's convolution spans, and those of them before its own.
const WINDOW: usize = abi::ngram_embedding::WINDOW as usize;
const KEPT: usize = WINDOW - 1;

const NORM_EPS: f32 = 1e-6;
/// The tokens of a text, and its end-of-sequence token, which it has twice.
const TOKENS: usize = 41;
const END: i64 = 7;
/// The heads of the hash and the columns of its table.
const HEADS: usize = 16;
const HEAD_DIM: usize = 16;

/// The chunks that a text is cut into: most are shorter than the window, and one is not.
const CHUNKS: [usize; 10] = [5, 1, 11, 2, 7, 1, 1, 3, 9, 1];

/// For each round the rows of a lane's text and the first of them that it keeps, from the start again after the last.
/// Two lanes of four have a text, and the others stay marked.
const ROUNDS: [&[(usize, usize)]; 2] = [&[(1, 1), (4, 2), (3, 1), (2, 2), (4, 4)], &[(2, 2), (1, 1), (4, 3)]];

/// A fault that the comparison with the reference must see.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// The epsilon is far smaller.
    Epsilon,
    /// Each branch has the key's weights of the branch before it.
    KeyNorm,
    /// The same with the weights of the convolution's input.
    ConvNorm,
    /// The first tap is the token's own.
    Taps,
    /// A chunk reads no token of the chunks before it.
    Window,
}

const FAULTS: [Fault; 5] = [
    Fault::Epsilon,
    Fault::KeyNorm,
    Fault::ConvNorm,
    Fault::Taps,
    Fault::Window,
];

/// All checks of the n-gram embedding.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    // The width of Qwen4; then a few values more than a block of the convolution or the lanes of a wave have, and so
    // small that the epsilon counts; then fewer than the lanes.
    for (hidden, size) in [(2048, 1.0), (264, 1e-3), (40, 1.0)] {
        let name = format!("n-gram embedding of {hidden}");
        let layer = Layer::random(hidden, size)?;
        let text = layer.text();
        let parameters = Parameters::new(device, &layer, Fault::None, 0)?;
        let run = parameters.text(&text, &[TOKENS])?;

        let [gate, scale, output] = layer.off_formula(&text, &run);
        let detail = format!("a gate off by {gate:.1e} at most, a scale by {scale:.1e}");
        let right = gate <= GATE_TOLERANCE && scale <= TOLERANCE;
        outcomes.push((format!("{name}, each gate"), right, detail));
        let detail = format!("a branch off by {output:.1e} at most");
        outcomes.push((format!("{name}, each output"), output <= TOLERANCE, detail));

        let mut same = |what: &str, found: &Run| {
            let wrong = run.different(found);
            let detail = format!("{wrong} values differ from those of the whole text");
            outcomes.push((format!("{name}, {what}"), wrong == 0, detail));
        };
        same("in chunks", &parameters.text(&text, &CHUNKS)?);
        same("token by token", &parameters.text(&text, &[1; TOKENS])?);
        for (lane, found) in parameters.lanes(&text)?.iter().enumerate() {
            same(&format!("text {lane} of two in lanes"), found);
        }
        // 2 bytes past what the allocator aligns to: a kernel reads 8 bytes of the taps at once.
        let moved = Parameters::new(device, &layer, Fault::None, 1)?;
        same("taps 2 bytes into their buffer", &moved.text(&text, &[TOKENS])?);

        let expected = layer.reference(&text);
        let worst = layer.furthest(&run.stream, &expected);
        let detail = format!("a branch off by {worst:.1e} at most");
        outcomes.push((name.clone(), worst <= LAYER_TOLERANCE, detail));
        for fault in FAULTS {
            let found = Parameters::new(device, &layer, fault, 0)?.text(&text, &CHUNKS)?;
            let worst = layer.furthest(&found.stream, &expected);
            let what = format!("control: {name} with a wrong {fault:?} must be off");
            outcomes.push((what, worst > 100.0 * LAYER_TOLERANCE, format!("off by {worst:.1e}")));
        }
    }
    Ok(outcomes)
}

/// The tokens of a sequence, a row for each.
struct Text {
    tokens: Vec<i64>,
    /// The stream before the layer.
    stream: Array2<f32>,
    /// The products of the layer's matrices with the tokens' embeddings.
    key: Array2<f32>,
    value: Array2<f32>,
}

/// What the kernels made of a text, a row for each token.
struct Run {
    /// The packed rows: the value, then for each branch the scale of the convolution's input, then the gates.
    rows: Array2<f32>,
    /// The stream after the layer.
    stream: Array2<f32>,
}

impl Run {
    /// The values whose bits are not those of `other`.
    fn different(&self, other: &Self) -> usize {
        [(&self.rows, &other.rows), (&self.stream, &other.stream)]
            .into_iter()
            .map(|(found, expected)| {
                assert_eq!(found.dim(), expected.dim());
                let pairs = found.iter().zip(expected);
                pairs
                    .filter(|(found, expected)| found.to_bits() != expected.to_bits())
                    .count()
            })
            .sum()
    }
}

/// A layer with random parameters.
struct Layer {
    net: NgramEmbedding,
    weights: NgramLayerWeights,
    hidden: usize,
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// The gate for the product `p` of the query and the key.
fn gate(p: f64) -> f64 {
    sigmoid(p.signum() * p.abs().sqrt())
}

/// The values of `weights` with those of each branch moved to the next, if `turned`.
fn turned(weights: &Array1<f32>, turned: bool) -> Vec<f32> {
    let mut weights = weights.to_vec();
    if turned {
        let hidden = weights.len() / BRANCHES;
        weights.rotate_right(hidden);
    }
    weights
}

impl Layer {
    /// Values of about `size`.
    fn random(hidden: usize, size: f32) -> Result<Self, NgramEmbeddingError> {
        let mut random = Random(hidden as u64);
        let (width, embed) = (BRANCHES * hidden, HEADS * HEAD_DIM);
        // The parts of the table have different sizes, each about a hundred rows.
        let sizes = Array1::from_shape_fn(HEADS, |head| 89 + 2 * head as i64);
        let offsets = Array1::from_shape_fn(HEADS, |head| sizes.iter().take(head).sum());
        let mut matrix = |rows, columns, scale: f32| {
            Array2::from_shape_simple_fn((rows, columns), || f16::from_f32(scale * random.signed()).to_f32())
        };
        let hash = NgramHashWeights {
            multipliers: Array1::from(vec![0x1_2345_6789, 0x0_dead_beef, 0x3_1415_9265]),
            table: matrix(sizes.sum() as usize, HEAD_DIM, 1.0),
            sizes,
            offsets,
        };
        // Products with the rows of the table have a mean square of 1, and of `size²` for the values.
        let scale = 3.0 / (embed as f32).sqrt();
        let mut key = matrix(width, embed, scale);
        // The keys of one branch are so small that the epsilon counts.
        key.slice_mut(s![hidden..2 * hidden, ..])
            .mapv_inplace(|value| 1e-3 * value);
        let weights = NgramLayerWeights {
            key,
            value: matrix(hidden, embed, size * scale),
            key_norm: matrix(1, width, 0.5).into_iter().collect(),
            query_norm: matrix(1, width, 0.5).into_iter().collect(),
            conv_norm: matrix(1, width, 0.5).into_iter().collect(),
            conv: matrix(width, TAPS, 1.0),
        };
        let config = NgramEmbeddingConfig {
            branches: BRANCHES,
            norm_eps: NORM_EPS,
        };
        Ok(Self {
            net: NgramEmbedding::new(NgramHash::new(hash, END)?, weights.clone(), config)?,
            weights,
            hidden,
        })
    }

    /// The floats of a packed row.
    fn row(&self) -> usize {
        abi::ngram_embedding::row(self.hidden as u32) as usize
    }

    /// A text with the layer's products for it. Each token's embedding comes from the token and the two before it, as
    /// in a step that has no others.
    fn text(&self) -> Text {
        let mut random = Random(self.hidden as u64 + 1);
        let mut tokens: Vec<i64> = (0..TOKENS).map(|_| 100 + (random.signed() * 50.0) as i64).collect();
        for place in [12, 30] {
            tokens[place] = END;
        }
        // Streams from so small that the epsilon counts to more than an f16 holds.
        let stream = Array2::from_shape_fn((TOKENS, BRANCHES * self.hidden), |(token, _)| {
            [1.0, 1e-3, 30.0, 0.1, 1e6][token % 5] * random.signed()
        });
        let weights = &self.weights;
        let (mut key, mut value) = (Array2::zeros(stream.dim()), Array2::zeros((TOKENS, self.hidden)));
        for token in 0..TOKENS {
            let Ok(embedding) = self.net.hash().embed(&tokens[token.saturating_sub(STEP - 1)..=token]);
            let embedding = embedding.index_axis(Axis(0), embedding.nrows() - 1);
            key.row_mut(token).assign(&weights.key.dot(&embedding));
            value.row_mut(token).assign(&weights.value.dot(&embedding));
        }
        Text {
            tokens,
            stream,
            key,
            value,
        }
    }

    /// The stream after the layer, from the reference.
    fn reference(&self, text: &Text) -> Array2<f32> {
        let Ok(added) = self.net.forward(text.stream.view(), &text.tokens);
        &text.stream + &added
    }

    /// The largest distance of a branch from the same one of `expected`.
    fn furthest(&self, found: &Array2<f32>, expected: &Array2<f32>) -> f64 {
        let branches = |rows: &Array2<f32>| {
            Array2::from_shape_vec((rows.len() / self.hidden, self.hidden), packed(rows)).expect("whole branches")
        };
        furthest(&branches(found), &branches(expected))
    }

    /// The product of the normed query and the normed key of a branch, divided by `sqrt(hidden)`, and the same with the
    /// sizes of its terms.
    fn product(&self, text: &Text, token: usize, branch: usize, fault: Fault) -> (f64, f64) {
        let hidden = self.hidden;
        let eps = if fault == Fault::Epsilon {
            1e-12
        } else {
            f64::from(NORM_EPS)
        };
        let key_norm = turned(&self.weights.key_norm, fault == Fault::KeyNorm);
        let normed = |values: &Array2<f32>, weights: &[f32]| -> Vec<f64> {
            let place = branch * hidden;
            let values = values.slice(s![token, place..place + hidden]);
            let squares: f64 = values.iter().map(|&value| f64::from(value).powi(2)).sum();
            let scale = 1.0 / (squares / hidden as f64 + eps).sqrt();
            let pairs = values.iter().zip(&weights[place..]);
            pairs
                .map(|(&value, &weight)| f64::from(value) * scale * (1.0 + f64::from(weight)))
                .collect()
        };
        let query = normed(&text.stream, &self.weights.query_norm.to_vec());
        let key = normed(&text.key, &key_norm);
        let terms = query.iter().zip(&key).map(|(query, key)| query * key);
        let root = (hidden as f64).sqrt();
        (
            terms.clone().sum::<f64>() / root,
            terms.map(f64::abs).sum::<f64>() / root,
        )
    }

    /// The scale of the convolution's input for a gate.
    fn scale(&self, text: &Text, token: usize, gate: f64, fault: Fault) -> f64 {
        let eps = if fault == Fault::Epsilon {
            1e-12
        } else {
            f64::from(NORM_EPS)
        };
        let squares: f64 = text
            .value
            .row(token)
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum();
        gate / (gate * gate * squares / self.hidden as f64 + eps).sqrt()
    }

    /// A branch of the stream after the layer, for the packed rows. The convolution reads none of a token before
    /// `first`.
    fn output(
        &self,
        text: &Text,
        rows: &Array2<f32>,
        token: usize,
        branch: usize,
        first: usize,
        fault: Fault,
    ) -> Vec<f64> {
        let hidden = self.hidden;
        let norm = turned(&self.weights.conv_norm, fault == Fault::ConvNorm);
        (0..hidden)
            .map(|place| {
                let at = branch * hidden + place;
                let c: f64 = (0..TAPS)
                    .take_while(|tap| tap * STEP <= token - first)
                    .map(|tap| {
                        let row = rows.row(token - tap * STEP);
                        let column = if fault == Fault::Taps { tap } else { TAPS - 1 - tap };
                        let input = f64::from(row[place]) * f64::from(row[hidden + branch]);
                        f64::from(self.weights.conv[[at, column]]) * input * (1.0 + f64::from(norm[at]))
                    })
                    .sum();
                let row = rows.row(token);
                let gated = f64::from(row[hidden + BRANCHES + branch]) * f64::from(row[place]);
                f64::from(text.stream[[token, at]]) + gated + c * sigmoid(c)
            })
            .collect()
    }

    /// The largest difference from the formulas of a gate, of a scale for its gate, and of a branch of the output for
    /// the rows that it was made from. A value that is not the token's is off without a bound.
    fn off_formula(&self, text: &Text, run: &Run) -> [f64; 3] {
        let hidden = self.hidden;
        let mut worst = [0.0_f64; 3];
        let mut hold = |which: usize, off: f64| {
            worst[which] = if off.is_nan() {
                f64::INFINITY
            } else {
                worst[which].max(off)
            };
        };
        for token in 0..TOKENS {
            let row = run.rows.row(token);
            let pairs = row.iter().zip(text.value.row(token));
            if pairs.clone().any(|(found, value)| found.to_bits() != value.to_bits()) {
                hold(0, f64::INFINITY);
            }
            for branch in 0..BRANCHES {
                let found = f64::from(row[hidden + BRANCHES + branch]);
                let (product, size) = self.product(text, token, branch, Fault::None);
                let (low, high) = (gate(product - TOLERANCE * size), gate(product + TOLERANCE * size));
                // `clamp` would keep a NaN, and the difference is one too.
                hold(0, (found - found.clamp(low, high)).abs() / found);
                let scale = self.scale(text, token, found, Fault::None);
                hold(1, relative(row[hidden + branch], scale));
                let place = branch * hidden;
                let output = run.stream.slice(s![token, place..place + hidden]);
                let output: Vec<f64> = output.iter().map(|&value| value.into()).collect();
                let expected = self.output(text, &run.rows, token, branch, 0, Fault::None);
                hold(2, distance(&output, &expected));
            }
        }
        worst
    }
}

/// A layer's vectors on the device.
struct Parameters<'a> {
    device: &'a Device,
    layer: &'a Layer,
    fault: Fault,
    query_norm: Buffer<'a, f32>,
    key_norm: Buffer<'a, f32>,
    conv_norm: Buffer<'a, f32>,
    /// The taps, after `start` other values.
    conv: Buffer<'a, u16>,
    start: usize,
}

/// A float's bits for each value.
fn bits(values: &[f32]) -> impl Iterator<Item = u32> {
    values.iter().map(|value| value.to_bits())
}

impl<'a> Parameters<'a> {
    fn new(device: &'a Device, layer: &'a Layer, fault: Fault, start: usize) -> Result<Self, HipError> {
        let weights = &layer.weights;
        let mut taps: Vec<u16> = repeat_n(MARK as u16, start)
            .chain(weights.conv.iter().map(|&tap| f16::from_f32(tap).to_bits()))
            .collect();
        if fault == Fault::Taps {
            let (values, _) = taps[start..].as_chunks_mut::<TAPS>();
            values.iter_mut().for_each(|taps| taps.reverse());
        }
        Ok(Self {
            device,
            layer,
            fault,
            query_norm: device.buffer(&weights.query_norm.to_vec())?,
            key_norm: device.buffer(&turned(&weights.key_norm, fault == Fault::KeyNorm))?,
            conv_norm: device.buffer(&turned(&weights.conv_norm, fault == Fault::ConvNorm))?,
            conv: device.buffer(&taps)?,
            start,
        })
    }

    /// The text in chunks of these lengths, each after the window that the chunk before it left.
    fn text(&self, text: &Text, chunks: &[usize]) -> Result<Run, Box<dyn Error>> {
        let row = self.layer.row();
        let (mut rows, mut stream) = (Vec::new(), Vec::new());
        let mut window = vec![0.0_f32; KEPT * row];
        let mut start = 0;
        for &count in chunks {
            // The window's rows, then the tokens' own.
            let marks = repeat_n(MARK, count * row);
            let all: Vec<u32> = bits(&window).chain(marks).collect();
            let all = Guarded::new(self.device, &all, MARK)?;
            let own = all.as_ptr().wrapping_add(KEPT * row);
            let tokens: Vec<usize> = (start..start + count).collect();
            self.gates(text, &tokens, true, own.cast())?;
            stream.extend(self.conv(text, &tokens, all.as_ptr().cast(), [row, 1, row])?);
            let all = read(&all, KernelId::ngram_gates)?;
            if bits(&all[..KEPT * row]).ne(bits(&window)) {
                return Err("a kernel wrote to the window that it reads".into());
            }
            rows.extend_from_slice(&all[KEPT * row..]);
            if self.fault != Fault::Window {
                window.copy_from_slice(&all[count * row..]);
            }
            start += count;
        }
        assert_eq!(start, TOKENS);
        self.collected(rows, stream)
    }

    fn collected(&self, rows: Vec<f32>, stream: Vec<f32>) -> Result<Run, Box<dyn Error>> {
        let width = BRANCHES * self.layer.hidden;
        Ok(Run {
            rows: Array2::from_shape_vec((TOKENS, self.layer.row()), rows)?,
            stream: Array2::from_shape_vec((TOKENS, width), stream)?,
        })
    }

    /// The text in two lanes at once, each at its own place of it, in rounds of up to 8 rows ([`ROUNDS`]). A lane that
    /// does not keep all its rows goes on from those that it keeps. The second starts after a chunk of the other form.
    fn lanes(&self, text: &Text) -> Result<[Run; 2], Box<dyn Error>> {
        let (row, width) = (self.layer.row(), BRANCHES * self.layer.hidden);
        let first = 11;
        let whole = self.text(text, &[first, TOKENS - first])?;
        // Window: the positions of a value side by side, the oldest first.
        let after = whole.rows.slice(s![first - KEPT..first, ..]).reversed_axes();
        let window: Vec<f32> = after.iter().copied().collect();
        let len = KEPT * row;
        let windows: Vec<u32> = repeat_n(MARK, len)
            .chain(repeat_n(0, len))
            .chain(repeat_n(MARK, len))
            .chain(bits(&window))
            .collect();
        let windows = Guarded::new(self.device, &windows, MARK)?;

        let mut next = [0, first];
        let mut runs = [0, first].map(|start| {
            let part = |values: &Array2<f32>| {
                let mut values = values.clone();
                values.slice_mut(s![start.., ..]).fill(f32::NAN);
                values
            };
            Run {
                rows: part(&whole.rows),
                stream: part(&whole.stream),
            }
        });
        for round in 0.. {
            // The rows of each text, and how many of them its lane keeps.
            let taken: [(Range<usize>, usize); 2] = [0, 1].map(|text| {
                let (rows, kept) = ROUNDS[text][round % ROUNDS[text].len()];
                let (start, left) = (next[text], TOKENS - next[text]);
                (start..start + rows.min(left), kept.min(left))
            });
            let [(a, kept_a), (b, kept_b)] = taken;
            if a.is_empty() && b.is_empty() {
                break;
            }
            let (rows_a, count) = (a.len(), a.len() + b.len());
            // The second lane's entry first, then one that is not used.
            let entries = |rows_a: usize, rows_b: usize| {
                let entry = |lane, row0: usize, rows: usize| [lane, row0 as i32, rows as i32, 0];
                let none = KdaEntry::default();
                let none = [none.lane, none.row0, none.rows, none.plane0];
                [entry(3, a.len(), rows_b), none, entry(1, 0, rows_a)]
            };
            let (desc, desc_kept) = (
                self.device.buffer(entries(a.len(), b.len()).as_flattened())?,
                self.device.buffer(entries(kept_a, kept_b).as_flattened())?,
            );
            let tokens: Vec<usize> = a.clone().chain(b.clone()).collect();
            let own = floats(self.device, count * row)?;
            self.gates(text, &tokens, false, own.as_ptr().cast())?;
            let gathered = self.gathered(own.as_ptr(), windows.as_ptr(), &desc, count)?;
            let stream = self.conv(text, &tokens, gathered.as_ptr().cast(), [1, WINDOW, WINDOW * row])?;
            let rows = read(&own, KernelId::ngram_gates)?;
            gathered.read(KernelId::kda_win)?;
            // All rows, then back to those that are kept.
            self.put(&windows, gathered.as_ptr(), &desc)?;
            self.put(&windows, gathered.as_ptr(), &desc_kept)?;
            for (place, (which, token)) in a.map(|token| (0, token)).chain(b.map(|token| (1, token))).enumerate() {
                assert_eq!(which, usize::from(place >= rows_a));
                let run = &mut runs[which];
                for (to, from, width) in [(&mut run.rows, &rows, row), (&mut run.stream, &stream, width)] {
                    let from = &from[place * width..][..width];
                    let mut to = to.row_mut(token);
                    // A row that was refused and comes again has the same bits.
                    let again = to.iter().any(|value| !value.is_nan());
                    if again && bits(from).ne(to.iter().map(|value| value.to_bits())) {
                        return Err(format!("token {token} has other bits when it comes again").into());
                    }
                    to.assign(&ndarray::aview1(from));
                }
            }
            next = [next[0] + kept_a, next[1] + kept_b];
        }
        let marks = windows.read(KernelId::kda_put)?;
        if [0, 2]
            .iter()
            .any(|lane| marks[lane * len..][..len].iter().any(|&mark| mark != MARK))
        {
            return Err("a kernel wrote to another lane".into());
        }
        Ok(runs)
    }

    /// The packed rows of some tokens to `y`. The keys and the values are the columns of one product, or two.
    fn gates(&self, text: &Text, tokens: &[usize], one: bool, y: *mut f32) -> Result<(), HipError> {
        let hidden = self.layer.hidden;
        let width = BRANCHES * hidden;
        let of = |values: &Array2<f32>| packed(&values.select(Axis(0), tokens));
        let (first, second, strides) = if one {
            let both = tokens
                .iter()
                .flat_map(|&token| text.key.row(token).into_iter().chain(text.value.row(token)));
            (both.copied().collect(), Vec::new(), [width + hidden; 2])
        } else {
            (of(&text.key), of(&text.value), [width, hidden])
        };
        let (x, first, second) = (
            self.device.buffer(&of(&text.stream))?,
            self.device.buffer(&first)?,
            self.device.buffer(&second)?,
        );
        let args = ngram_gates::Args {
            x: In(x.as_ptr()),
            key: In(first.as_ptr()),
            value: In(if one {
                first.as_ptr().wrapping_add(width)
            } else {
                second.as_ptr()
            }),
            query_norm: In(self.query_norm.as_ptr()),
            key_norm: In(self.key_norm.as_ptr()),
            y: Out(y),
            d: hidden as u32,
            s_key: strides[0] as u32,
            s_value: strides[1] as u32,
            eps: if self.fault == Fault::Epsilon { 1e-12 } else { NORM_EPS },
        };
        let launch = Launch {
            blocks: [BRANCHES as u32, tokens.len() as u32, 1],
            threads: abi::ngram_embedding::GATES_BLOCK,
            lds: abi::ngram_embedding::LDS_BYTES,
        };
        // SAFETY: the buffers have a row for each token, and `y` has room for as many packed ones.
        unsafe { self.device.run::<ngram_gates::K>(KernelId::ngram_gates, &args, launch) }
    }

    /// The stream after the layer for some tokens, whose windows lie at `win` with these strides: from a position to
    /// the next, from a value to the next and from a token to the next.
    fn conv(
        &self,
        text: &Text,
        tokens: &[usize],
        win: *const f32,
        strides: [usize; 3],
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let hidden = self.layer.hidden;
        let x = packed(&text.stream.select(Axis(0), tokens));
        let (x_in, y) = (self.device.buffer(&x)?, floats(self.device, x.len())?);
        let [s_position, s_value, s_token] = strides.map(|stride| stride as u32);
        let args = ngram_conv::Args {
            x: In(x_in.as_ptr()),
            win: In(win),
            conv: In(self.conv.as_ptr().wrapping_add(self.start).cast::<F16>()),
            norm: In(self.conv_norm.as_ptr()),
            y: Out(y.as_ptr().cast()),
            d: hidden as u32,
            s_position,
            s_value,
            s_token,
        };
        let launch = Launch {
            blocks: [
                (hidden as u32).div_ceil(abi::ngram_embedding::CONV_BLOCK),
                BRANCHES as u32,
                tokens.len() as u32,
            ],
            threads: abi::ngram_embedding::CONV_BLOCK,
            lds: abi::ngram_embedding::LDS_BYTES,
        };
        // SAFETY: the buffers have a row for each token, and the caller's `win` has the rows of each window.
        unsafe { self.device.run::<ngram_conv::K>(KernelId::ngram_conv, &args, launch) }?;
        read(&y, KernelId::ngram_conv)
    }

    /// The windows of `count` packed rows at `own`, for the lanes that `desc` names.
    fn gathered(
        &self,
        own: *const u32,
        windows: *const u32,
        desc: &Buffer<'_, i32>,
        count: usize,
    ) -> Result<Guarded<'a, u32>, Box<dyn Error>> {
        let row = self.layer.row();
        let gathered = floats(self.device, count * row * WINDOW)?;
        let args = kda_win::Args {
            conv_in: Out(gathered.as_ptr()),
            qkv: In(own),
            win: In(windows),
            desc: In(desc.as_ptr()),
            rows: count as u32,
            chans: row as u32,
            d_conv: WINDOW as u32,
            entries: 3,
        };
        let launch = Launch {
            blocks: [abi::kda_win::grid(count as u32, row as u32), 1, 1],
            threads: abi::kda_win::BLOCK,
            lds: abi::kda_win::LDS_BYTES,
        };
        // SAFETY: the entries name lanes 1 and 3 of four, and rows of `own`.
        unsafe { self.device.run::<kda_win::K>(KernelId::kda_win, &args, launch) }?;
        Ok(gathered)
    }

    /// The window of each lane that `desc` names, as of the last of its rows.
    fn put(
        &self,
        windows: &Guarded<'_, u32>,
        gathered: *const u32,
        desc: &Buffer<'_, i32>,
    ) -> Result<(), Box<dyn Error>> {
        let row = self.layer.row() as u32;
        let args = kda_put::Args {
            win: Out(windows.as_ptr()),
            // Without a state the kernel touches neither of these two.
            state: Out(windows.as_ptr()),
            planes: In(gathered),
            conv_in: In(gathered),
            desc: In(desc.as_ptr()),
            chans: row,
            d_conv: WINDOW as u32,
            state_len: 1,
            restore: 0,
        };
        let launch = Launch {
            blocks: [abi::kda_put::grid(3, row, 1, false), 1, 1],
            threads: abi::kda_put::BLOCK,
            lds: abi::kda_put::LDS_BYTES,
        };
        // SAFETY: as for `kda_win`.
        unsafe { self.device.run::<kda_put::K>(KernelId::kda_put, &args, launch) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, s};

    use super::{
        BRANCHES, CHUNKS, FAULTS, Fault, GATE_TOLERANCE, KEPT, LAYER_TOLERANCE, Layer, ROUNDS, Run, TOKENS, TOLERANCE,
        Text, gate,
    };

    /// What the kernels would give without their roundings but the last.
    fn exact(layer: &Layer, text: &Text, fault: Fault) -> Run {
        let hidden = layer.hidden;
        let mut rows = Array2::zeros((TOKENS, layer.row()));
        let mut stream = Array2::zeros(text.stream.dim());
        let mut first = 0;
        let mut ends = CHUNKS.iter().scan(0, |end, count| {
            *end += count;
            Some(*end)
        });
        let mut end = ends.next().unwrap();
        for token in 0..TOKENS {
            if token == end {
                end = ends.next().unwrap();
                if fault == Fault::Window {
                    first = token;
                }
            }
            rows.slice_mut(s![token, ..hidden]).assign(&text.value.row(token));
            for branch in 0..BRANCHES {
                let gate = gate(layer.product(text, token, branch, fault).0);
                rows[[token, hidden + BRANCHES + branch]] = gate as f32;
                rows[[token, hidden + branch]] = layer.scale(text, token, gate, fault) as f32;
                let output = layer.output(text, &rows, token, branch, first, fault);
                for (place, value) in output.into_iter().enumerate() {
                    stream[[token, branch * hidden + place]] = value as f32;
                }
            }
        }
        Run { rows, stream }
    }

    #[test]
    fn the_layers_tolerance_is_between_rounding_and_a_fault() {
        for (hidden, size) in [(264, 1e-3), (40, 1.0)] {
            let layer = Layer::random(hidden, size).unwrap();
            let text = layer.text();
            let reference = layer.reference(&text);
            let rounding = layer.furthest(&exact(&layer, &text, Fault::None).stream, &reference);
            assert!(rounding <= LAYER_TOLERANCE / 10.0, "{hidden}: {rounding}");
            for fault in FAULTS {
                let off = layer.furthest(&exact(&layer, &text, fault).stream, &reference);
                assert!(off > 200.0 * LAYER_TOLERANCE, "{hidden}, {fault:?}: {off}");
            }
        }
    }

    #[test]
    fn a_wrong_value_is_seen() {
        let layer = Layer::random(40, 1.0).unwrap();
        let text = layer.text();
        let run = || exact(&layer, &text, Fault::None);
        let [gate, scale, output] = layer.off_formula(&text, &run());
        assert!(gate < GATE_TOLERANCE / 5.0 && scale < TOLERANCE / 10.0 && output < TOLERANCE / 10.0);
        assert_eq!(run().different(&run()), 0);
        // The last bit of a value, then a scale and a gate of the last token.
        let last = TOKENS - 1;
        for (place, factor, which, tolerance) in [
            (39, 1.0 + f32::EPSILON, 0, GATE_TOLERANCE),
            (40 + 3, 1.0 + 2e-5, 1, TOLERANCE),
            (40 + BRANCHES, 1.0 + 1e-4, 0, GATE_TOLERANCE),
            (40 + BRANCHES, f32::NAN, 0, GATE_TOLERANCE),
        ] {
            let mut wrong = run();
            wrong.rows[[last, place]] *= factor;
            let off = layer.off_formula(&text, &wrong)[which];
            assert!(off > tolerance, "{place} times {factor}: {off}");
            assert_eq!(wrong.different(&run()), 1);
        }
        let mut wrong = run();
        wrong.stream[[last, 159]] *= 1.01;
        assert!(layer.off_formula(&text, &wrong)[2] > TOLERANCE);
        assert_eq!(wrong.different(&run()), 1);
    }

    #[test]
    fn the_runs_cover_the_text_and_its_state() {
        assert_eq!(CHUNKS.iter().sum::<usize>(), TOKENS);
        assert!(CHUNKS.iter().any(|&count| count > KEPT) && CHUNKS.iter().filter(|&&count| count < KEPT).count() > 5);
        // A round has at most 8 rows, keeps one or more of a lane's, and sometimes not all.
        let rows = |rounds: &[(usize, usize)]| rounds.iter().map(|&(rows, _)| rows).max().unwrap();
        assert!(rows(ROUNDS[0]) + rows(ROUNDS[1]) <= 8);
        for rounds in ROUNDS {
            assert!(rounds.iter().all(|&(rows, kept)| (1..=rows).contains(&kept)));
            assert!(rounds.iter().any(|&(rows, kept)| kept < rows));
        }
    }

    #[test]
    fn a_text_has_gates_of_both_signs_and_ends_inside() {
        let layer = Layer::random(264, 1e-3).unwrap();
        let text = layer.text();
        let run = exact(&layer, &text, Fault::None);
        let gates = run.rows.slice(s![.., 264 + BRANCHES..]);
        let open = gates.iter().filter(|&&gate| gate > 0.5).count();
        assert!((TOKENS..3 * TOKENS).contains(&open), "{open} of {}", gates.len());
        // The epsilon counts in the scales, which would otherwise be 1 over the values' root mean square.
        let value = text.value.row(0);
        let mean = value.iter().map(|value| value * value).sum::<f32>() / 264.0;
        assert!(mean > 1e-7 && mean < 1e-5, "{mean}");
    }
}
