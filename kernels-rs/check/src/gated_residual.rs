//! Qwen4's gated residual: the stream between the layers, which the kernels read and write through a few blocks. It is
//! held to the CPU reference (`inspiral-qwen4`), each read to its formula, and each write to the last bit.

mod library;

use std::error::Error;
use std::ops::Range;

use half::f16;
use inspiral_kernel_abi::k::{gated_residual_down, gated_residual_up, gated_residual_write, permute3};
use inspiral_kernel_abi::{self as abi, F16, In, KernelId, Maybe, Out};
use inspiral_qwen4::gated_residual::{
    GatedResidual, GatedResidualConfig, GatedResidualError, Mixer, MixerWeights, spread,
};
use ndarray::{Array1, Array2, ArrayView1, s};

use crate::cases::{Random, distance, furthest, packed, relative};
use crate::hip::{Buffer, Device, HipError, Launch};
use crate::{Outcome, floats, read};

/// The most that a read may differ from the formula: the vectors relative to their length, a branch's root and scale
/// relative to themselves. A product adds the values of a branch, 2,048 or a few more, in 32 lanes, each step with an
/// error of 6e-8 of its sum.
const READ_TOLERANCE: f64 = 5e-6;

/// The most that a row may differ from the reference after all blocks, relative to its length. The reference is itself
/// off by up to a tenth of that against the same blocks in f64 (the tests below).
const STREAM_TOLERANCE: f64 = 2e-5;

const BRANCHES: usize = abi::gated_residual::BRANCHES as usize;
const NORM_EPS: f32 = 1e-6;

/// The blocks before the last mixer.
const BLOCKS: usize = 3;

/// The tokens of a run, two blocks of the kernels for 8 and a part of a third, and the parts of them that run again.
const TOKENS: usize = 20;
const PARTS: [Range<usize>; 2] = [3..11, 4..6];

/// A fault that the comparison with the reference must see.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// The epsilon is far smaller.
    Epsilon,
    /// Each branch has the norm's weights of the branch before it.
    Norm,
    /// Each branch has the scale of the branch before it.
    Scale,
}

/// All checks of the gated residual.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    // The sizes of Qwen4; then a few inputs more than the 2,048 that `down` takes at once and outputs that fill no
    // block, over more than the 256 values of a step of `up`; then the inputs and the rank of a few lanes.
    for (hidden, rank) in [(2048, 256), (2640, 296), (40, 8)] {
        let name = format!("gated residual of {hidden}, rank {rank}");
        let stream = Stream::random(hidden, rank)?;
        let tokens = Tokens::random(hidden);
        let weights = stream.weights(device, Fault::None, 0)?;
        let run = stream.run(device, &weights, &tokens)?;

        let worst = stream.off_formula(&run);
        let detail = format!("a read off by {worst:.1e} at most");
        outcomes.push((format!("{name}, each read"), worst <= READ_TOLERANCE, detail));
        let wrong = stream.wrong_writes(&run, &tokens);
        let detail = format!("{wrong} values differ from the sum in f32");
        outcomes.push((format!("{name}, each write"), wrong == 0, detail));

        let mut wrong = 0;
        let parts = (0..TOKENS).map(|token| token..token + 1).chain(PARTS);
        for part in parts {
            let alone = stream.run(device, &weights, &tokens.part(part.clone()))?;
            wrong += run.part(part).different(&alone);
        }
        let detail = format!("{wrong} values differ from those of the token among {TOKENS}");
        outcomes.push((format!("{name}, 1, 2 and 8 tokens"), wrong == 0, detail));

        // 2 bytes past what the allocator aligns to: a kernel reads 16 bytes of them at once.
        let moved = stream.weights(device, Fault::None, 1)?;
        let shifted = stream.run(device, &moved, &tokens)?;
        let wrong = run.different(&shifted);
        let detail = format!("{wrong} values differ from those with the weights at the start");
        outcomes.push((
            format!("{name}, weights 2 bytes into their buffers"),
            wrong == 0,
            detail,
        ));

        outcomes.extend(library::check(device, &name, &stream, &run, [&weights, &moved])?);

        let expected = stream.reference(&tokens);
        let worst = stream.furthest(&run, &expected);
        let detail = format!("a row off by {worst:.1e} at most");
        outcomes.push((format!("{name}, {BLOCKS} blocks"), worst <= STREAM_TOLERANCE, detail));
        for fault in [Fault::Epsilon, Fault::Norm, Fault::Scale] {
            let run = stream.run(device, &stream.weights(device, fault, 0)?, &tokens)?;
            let worst = stream.furthest(&run, &expected);
            let what = format!("control: {name} with a wrong {fault:?} must be off");
            outcomes.push((what, worst > 100.0 * STREAM_TOLERANCE, format!("off by {worst:.1e}")));
        }
    }
    Ok(outcomes)
}

/// What the blocks get beside the stream, a row for each token.
struct Tokens {
    embedding: Array2<f32>,
    /// What each block adds to a half of its input to make its output.
    noise: Vec<Array2<f32>>,
}

impl Tokens {
    /// Embeddings from so small that the epsilon counts to more than an f16 holds.
    fn random(hidden: usize) -> Self {
        let mut random = Random(hidden as u64);
        let mut rows = |scale: fn(usize) -> f32| {
            Array2::from_shape_fn((TOKENS, hidden), |(token, _)| scale(token) * random.signed())
        };
        Self {
            embedding: rows(|token| [1e-3, 1.0, 30.0, 0.1, 1e6][token % 5]),
            noise: (0..BLOCKS).map(|_| rows(|_| 1.0)).collect(),
        }
    }

    fn part(&self, tokens: Range<usize>) -> Self {
        let part = |rows: &Array2<f32>| rows.slice(s![tokens.clone(), ..]).to_owned();
        Self {
            embedding: part(&self.embedding),
            noise: self.noise.iter().map(part).collect(),
        }
    }

    /// The output of a block for its input.
    fn output(&self, block: usize, input: &Array2<f32>) -> Array2<f32> {
        0.5 * input + &self.noise[block]
    }
}

/// Everything that a pass through the blocks gave, a row for each token.
struct Run {
    /// The stream before the first block and after each.
    streams: Vec<Array2<f32>>,
    /// The input of each block, then the last mixer's vector.
    inputs: Vec<Array2<f32>>,
    /// The packed rows that these were made from: the values between `down` and `up`, the branches' roots and, but for
    /// the last mixer, their scales.
    reads: Vec<Array2<f32>>,
}

impl Run {
    fn all(&self) -> impl Iterator<Item = &Array2<f32>> {
        self.streams.iter().chain(&self.inputs).chain(&self.reads)
    }

    fn part(&self, tokens: Range<usize>) -> Self {
        let part = |all: &[Array2<f32>]| {
            all.iter()
                .map(|rows| rows.slice(s![tokens.clone(), ..]).to_owned())
                .collect()
        };
        Self {
            streams: part(&self.streams),
            inputs: part(&self.inputs),
            reads: part(&self.reads),
        }
    }

    /// The values whose bits are not those of `other`.
    fn different(&self, other: &Self) -> usize {
        self.all()
            .zip(other.all())
            .map(|(found, expected)| different(found, expected))
            .sum()
    }
}

/// The values of `found` whose bits are not those of `expected`.
fn different(found: &Array2<f32>, expected: &Array2<f32>) -> usize {
    assert_eq!(found.dim(), expected.dim());
    let pairs = found.iter().zip(expected);
    pairs
        .filter(|(found, expected)| found.to_bits() != expected.to_bits())
        .count()
}

/// The weights of one read, random, each a value of an f16.
struct Site {
    net: GatedResidual,
    mixer: Mixer,
    weights: MixerWeights,
    inject: Array2<f32>,
}

impl Site {
    fn random(hidden: usize, rank: usize, random: &mut Random) -> Result<Self, GatedResidualError> {
        let width = BRANCHES * hidden;
        let mut matrix = |rows, columns, scale: f32| {
            Array2::from_shape_simple_fn((rows, columns), || f16::from_f32(scale * random.signed()).to_f32())
        };
        // Products that are about 2 at most tokens, so that the gates and scales are neither all open nor all closed.
        let of_stream = 2.0 * BRANCHES as f32 * (3.0 / width as f32).sqrt();
        let weights = MixerWeights {
            norm: matrix(1, width, 0.5).into_iter().collect::<Array1<_>>(),
            down: matrix(rank, width, of_stream),
            up: matrix(width, rank, 2.0 * (3.0 / rank as f32).sqrt()),
        };
        let inject = matrix(BRANCHES, width, of_stream);
        let config = GatedResidualConfig {
            branches: BRANCHES,
            norm_eps: NORM_EPS,
        };
        Ok(Self {
            net: GatedResidual::new(weights.clone(), inject.clone(), config)?,
            mixer: Mixer::new(weights.clone(), config)?,
            weights,
            inject,
        })
    }

    /// The packed row and the input for the stream `x` of one token, in f64.
    fn exact(&self, x: &[f64], fault: Fault) -> (Vec<f64>, Vec<f64>) {
        let weights = &self.weights;
        let hidden = x.len() / BRANCHES;
        let eps = if fault == Fault::Epsilon {
            1e-12
        } else {
            NORM_EPS.into()
        };
        let mean = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>() / hidden as f64;
        let roots = x.chunks_exact(hidden).map(|branch| 1.0 / (mean(branch) + eps).sqrt());
        let roots: Vec<f64> = roots.collect();
        let shift = if fault == Fault::Norm { x.len() - hidden } else { 0 };
        let n: Vec<f64> = (0..x.len())
            .map(|place| {
                let norm = f64::from(weights.norm[(place + shift) % x.len()]);
                x[place] * roots[place / hidden] * (1.0 + norm)
            })
            .collect();
        let product = |weights: &Array2<f32>, x: &[f64]| -> Vec<f64> {
            let rows = weights.rows().into_iter();
            rows.map(|row| row.iter().zip(x).map(|(&w, x)| f64::from(w) * x).sum())
                .collect()
        };
        let mean_of = |v: f64| v / BRANCHES as f64;
        let low = product(&weights.down, &n).into_iter().map(mean_of);
        let low: Vec<f64> = low.map(|v| v * sigmoid(v)).collect();
        let gated: Vec<f64> = product(&weights.up, &low)
            .iter()
            .zip(&n)
            .map(|(&gate, n)| sigmoid(gate) * n)
            .collect();
        let input = (0..hidden).map(|place| mean_of(gated.iter().skip(place).step_by(hidden).sum()));
        let input = input.collect();
        let scales = product(&self.inject, &n).into_iter().map(mean_of);
        let mut scales: Vec<f64> = scales.map(|v| 2.0 * sigmoid(v)).collect();
        if fault == Fault::Scale {
            scales.rotate_right(1);
        }
        ([low, roots, scales].concat(), input)
    }
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// The blocks' gated residuals and, last, the mixer after them.
struct Stream {
    sites: Vec<Site>,
    hidden: usize,
    rank: usize,
}

impl Stream {
    fn random(hidden: usize, rank: usize) -> Result<Self, GatedResidualError> {
        let mut random = Random(((hidden as u64) << 32) | rank as u64);
        let sites = (0..=BLOCKS).map(|_| Site::random(hidden, rank, &mut random));
        Ok(Self {
            sites: sites.collect::<Result<_, _>>()?,
            hidden,
            rank,
        })
    }

    /// The pass through the reference, without the packed rows.
    fn reference(&self, tokens: &Tokens) -> Run {
        let mut stream = spread(tokens.embedding.view(), BRANCHES);
        let (mut streams, mut inputs) = (vec![stream.clone()], Vec::new());
        for (block, site) in self.sites[..BLOCKS].iter().enumerate() {
            let read = site.net.read(stream.view());
            let out = tokens.output(block, &read.input);
            read.add_output(&mut stream, out.view());
            streams.push(stream.clone());
            inputs.push(read.input);
        }
        inputs.push(self.sites[BLOCKS].mixer.forward(stream.view()));
        Run {
            streams,
            inputs,
            reads: Vec::new(),
        }
    }

    /// The largest distance of a branch or of an input from the same one of `expected`.
    fn furthest(&self, run: &Run, expected: &Run) -> f64 {
        let vectors = |rows: &Array2<f32>| {
            let values = packed(rows);
            Array2::from_shape_vec((values.len() / self.hidden, self.hidden), values).expect("whole vectors")
        };
        let found = run.streams.iter().chain(&run.inputs);
        let expected = expected.streams.iter().chain(&expected.inputs);
        found
            .zip(expected)
            .map(|(found, expected)| furthest(&vectors(found), &vectors(expected)))
            .fold(0.0, f64::max)
    }

    /// The largest difference of a read from the formula for the stream that it read.
    fn off_formula(&self, run: &Run) -> f64 {
        let wide = |row: ArrayView1<'_, f32>| row.iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
        let mut worst = 0.0_f64;
        let mut hold = |off: f64| worst = if off.is_nan() { f64::INFINITY } else { worst.max(off) };
        for (index, site) in self.sites.iter().enumerate() {
            for (token, x) in run.streams[index].rows().into_iter().enumerate() {
                let (expected, input) = site.exact(&wide(x), Fault::None);
                let found = run.reads[index].row(token);
                let (low, values) = expected.split_at(self.rank);
                hold(distance(&wide(found.slice(s![..self.rank])), low));
                for (&found, &expected) in found.iter().skip(self.rank).zip(values) {
                    hold(relative(found, expected));
                }
                hold(distance(&wide(run.inputs[index].row(token)), &input));
            }
        }
        worst
    }

    /// The values of the stream that are not the embedding's, or not the sum of the value before the block and the
    /// scaled output, the product and the sum each rounded.
    fn wrong_writes(&self, run: &Run, tokens: &Tokens) -> usize {
        let mut wrong = different(&run.streams[0], &spread(tokens.embedding.view(), BRANCHES));
        for block in 0..BLOCKS {
            let out = tokens.output(block, &run.inputs[block]);
            let before = &run.streams[block];
            let after = Array2::from_shape_fn(before.dim(), |(token, place)| {
                let scale = run.reads[block][[token, self.rank + BRANCHES + place / self.hidden]];
                before[[token, place]] + scale * out[[token, place % self.hidden]]
            });
            wrong += different(&run.streams[block + 1], &after);
        }
        wrong
    }

    /// The weights on the device, each `at` values into its buffer.
    fn weights<'a>(&self, device: &'a Device, fault: Fault, at: usize) -> Result<Vec<Weights<'a>>, HipError> {
        let sites = self.sites.iter().enumerate();
        sites
            .map(|(index, site)| Weights::new(device, site, index < BLOCKS, fault, at))
            .collect()
    }

    /// The pass on the device.
    fn run(&self, device: &Device, weights: &[Weights<'_>], tokens: &Tokens) -> Result<Run, Box<dyn Error>> {
        let (hidden, count) = (self.hidden, tokens.embedding.nrows());
        let rows = |values: Vec<f32>| Array2::from_shape_vec((count, values.len() / count), values);
        let width = BRANCHES * hidden;
        let embedding = device.buffer(&packed(&tokens.embedding))?;
        let mut stream = floats(device, count * width)?;
        let id = KernelId::permute3;
        let args = permute3::Args {
            x: In(embedding.as_ptr()),
            y: Out(stream.as_ptr().cast()),
            n0: hidden as u32,
            n1: BRANCHES as u32,
            s0: 1,
            s1: 0,
            s2: hidden as u32,
        };
        let launch = Launch {
            blocks: [
                (hidden as u32).div_ceil(abi::permute3::BLOCK),
                BRANCHES as u32,
                count as u32,
            ],
            threads: abi::permute3::BLOCK,
            lds: abi::permute3::LDS_BYTES,
        };
        // SAFETY: a row of `hidden` values for each token, and room for each of them in every branch.
        unsafe { device.run::<permute3::K>(id, &args, launch) }?;
        let mut run = Run {
            streams: vec![rows(read(&stream, id)?)?],
            inputs: Vec::new(),
            reads: Vec::new(),
        };
        for (index, weights) in weights.iter().enumerate() {
            let (reads, input) = self.read(device, stream.as_ptr().cast(), count, weights)?;
            run.reads.push(rows(reads)?);
            run.inputs.push(rows(input)?);
            if index == BLOCKS {
                break;
            }
            let reads = device.buffer(&packed(&run.reads[index]))?;
            let out = device.buffer(&packed(&tokens.output(index, &run.inputs[index])))?;
            let after = floats(device, count * width)?;
            let id = KernelId::gated_residual_write;
            let args = gated_residual_write::Args {
                x: In(stream.as_ptr().cast()),
                reads: In(reads.as_ptr()),
                out: In(out.as_ptr()),
                y: Out(after.as_ptr().cast()),
                d: hidden as u32,
                row: abi::gated_residual::row(self.rank as u32, true),
            };
            let launch = Launch {
                blocks: [
                    (hidden as u32).div_ceil(abi::gated_residual::WRITE_BLOCK),
                    BRANCHES as u32,
                    count as u32,
                ],
                threads: abi::gated_residual::WRITE_BLOCK,
                lds: abi::gated_residual::LDS_BYTES,
            };
            // SAFETY: a stream, a packed row with scales and an output for each token, and room for a stream.
            unsafe { device.run::<gated_residual_write::K>(id, &args, launch) }?;
            run.streams.push(rows(read(&after, id)?)?);
            stream = after;
        }
        Ok(run)
    }

    /// The packed rows and the inputs for `count` tokens of the stream `x`.
    fn read(
        &self,
        device: &Device,
        x: *const f32,
        count: usize,
        weights: &Weights<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>), Box<dyn Error>> {
        use abi::gated_residual::{BRANCHES, DOWN_BLOCK, DOWN_ROWS, LDS_BYTES, ROWS, UP_BLOCK, UP_ROWS, lds_up, row};
        let (d, rank, nt) = (self.hidden as u32, self.rank as u32, count as u32);
        let (down, up, at_once) = if count == 1 {
            (KernelId::gated_residual_down_r1, KernelId::gated_residual_up_r1, 1)
        } else {
            (KernelId::gated_residual_down_r8, KernelId::gated_residual_up_r8, ROWS)
        };
        let half = |buffer: &Buffer<'_, u16>| buffer.as_ptr().wrapping_add(weights.at).cast::<F16>().cast_const();
        let scales = weights.inject.is_some();
        let row = row(rank, scales);
        let reads = floats(device, count * row as usize)?;
        let args = gated_residual_down::Args {
            x: In(x),
            norm: In(half(&weights.norm)),
            down: In(half(&weights.down)),
            inject: Maybe(weights.inject.as_ref().map_or(std::ptr::null(), half)),
            y: Out(reads.as_ptr().cast()),
            d,
            rank,
            nt,
            eps: weights.eps,
        };
        let rows = if scales { rank + BRANCHES } else { rank };
        let launch = Launch {
            blocks: [rows / DOWN_ROWS, nt.div_ceil(at_once), 1],
            threads: DOWN_BLOCK,
            lds: LDS_BYTES,
        };
        // SAFETY: `count` tokens of the stream, weights for its width and the rank, and room for the packed rows.
        unsafe { device.run::<gated_residual_down::K>(down, &args, launch) }?;
        let found = read(&reads, down)?;
        let input = floats(device, count * self.hidden)?;
        let args = gated_residual_up::Args {
            x: In(x),
            norm: In(half(&weights.norm)),
            up: In(half(&weights.up)),
            low: In(reads.as_ptr().cast()),
            y: Out(input.as_ptr().cast()),
            d,
            rank,
            nt,
            row,
        };
        let launch = Launch {
            blocks: [d.div_ceil(UP_ROWS), nt.div_ceil(at_once), 1],
            threads: UP_BLOCK,
            lds: lds_up(at_once),
        };
        // SAFETY: as above, the packed rows are written, and there is room for an input for each token.
        unsafe { device.run::<gated_residual_up::K>(up, &args, launch) }?;
        Ok((found, read(&input, up)?))
    }
}

/// The weights of one read on the device, with a fault, each behind `at` values that are no numbers.
struct Weights<'a> {
    at: usize,
    norm: Buffer<'a, u16>,
    down: Buffer<'a, u16>,
    up: Buffer<'a, u16>,
    inject: Option<Buffer<'a, u16>>,
    eps: f32,
}

impl<'a> Weights<'a> {
    fn new(device: &'a Device, site: &Site, injects: bool, fault: Fault, at: usize) -> Result<Self, HipError> {
        let half = |values: Vec<f32>| -> Vec<u16> {
            let before = std::iter::repeat_n(f16::NAN, at);
            let halves = before.chain(values.into_iter().map(f16::from_f32));
            halves.map(f16::to_bits).collect()
        };
        let (mut norm, mut inject) = (site.weights.norm.to_vec(), packed(&site.inject));
        if fault == Fault::Norm {
            norm.rotate_right(site.net.hidden());
        }
        if fault == Fault::Scale {
            inject.rotate_right(BRANCHES * site.net.hidden());
        }
        Ok(Self {
            at,
            norm: device.buffer(&half(norm))?,
            down: device.buffer(&half(packed(&site.weights.down)))?,
            up: device.buffer(&half(packed(&site.weights.up)))?,
            inject: injects.then(|| device.buffer(&half(inject))).transpose()?,
            eps: if fault == Fault::Epsilon { 1e-12 } else { NORM_EPS },
        })
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, s};

    use super::{BLOCKS, BRANCHES, Fault, READ_TOLERANCE, Run, STREAM_TOLERANCE, Stream, TOKENS, Tokens, spread};

    /// The pass as the kernels make it: each read exact but for a rounding of its results, each write in f32.
    fn exact(stream: &Stream, tokens: &Tokens, fault: Fault) -> Run {
        let mut run = Run {
            streams: vec![spread(tokens.embedding.view(), BRANCHES)],
            inputs: Vec::new(),
            reads: Vec::new(),
        };
        for (index, site) in stream.sites.iter().enumerate() {
            let x = run.streams[index].mapv(f64::from);
            let row = stream.rank + BRANCHES + if index < BLOCKS { BRANCHES } else { 0 };
            let mut reads = Array2::zeros((TOKENS, row));
            let mut inputs = Array2::zeros((TOKENS, stream.hidden));
            for (token, x) in x.rows().into_iter().enumerate() {
                let (read, input) = site.exact(&x.to_vec(), fault);
                for (to, value) in reads.row_mut(token).iter_mut().zip(read) {
                    *to = value as f32;
                }
                for (to, value) in inputs.row_mut(token).iter_mut().zip(input) {
                    *to = value as f32;
                }
            }
            if index < BLOCKS {
                let mut after = run.streams[index].clone();
                let out = tokens.output(index, &inputs);
                for (token, mut row) in after.rows_mut().into_iter().enumerate() {
                    for (branch, mut values) in row.exact_chunks_mut(stream.hidden).into_iter().enumerate() {
                        let scale = reads[[token, stream.rank + BRANCHES + branch]];
                        values += &(scale * &out.row(token));
                    }
                }
                run.streams.push(after);
            }
            run.reads.push(reads);
            run.inputs.push(inputs);
        }
        run
    }

    #[test]
    fn the_streams_tolerance_is_between_rounding_and_a_fault() {
        for (hidden, rank) in [(592, 48), (40, 8)] {
            let (stream, tokens) = (Stream::random(hidden, rank).unwrap(), Tokens::random(hidden));
            let reference = stream.reference(&tokens);
            let rounding = stream.furthest(&exact(&stream, &tokens, Fault::None), &reference);
            assert!(rounding <= STREAM_TOLERANCE / 10.0, "{hidden}, {rank}: {rounding}");
            for fault in [Fault::Epsilon, Fault::Norm, Fault::Scale] {
                let off = stream.furthest(&exact(&stream, &tokens, fault), &reference);
                assert!(off > 200.0 * STREAM_TOLERANCE, "{hidden}, {rank}, {fault:?}: {off}");
            }
        }
    }

    #[test]
    fn a_wrong_value_is_seen() {
        let (stream, tokens) = (Stream::random(48, 16).unwrap(), Tokens::random(48));
        let run = || exact(&stream, &tokens, Fault::None);
        assert!(stream.off_formula(&run()) < READ_TOLERANCE / 10.0);
        assert_eq!(stream.wrong_writes(&run(), &tokens), 0);
        assert_eq!(run().different(&run()), 0);
        // A value of each part of a packed row, then of an input, in the last read that has it.
        for (place, factor) in [(0, 1.01), (16, 1.00001), (20, 1.00001), (0, f32::NAN)] {
            let mut wrong = run();
            wrong.reads[BLOCKS - 1][[TOKENS - 1, place]] *= factor;
            let off = stream.off_formula(&wrong);
            assert!(off > READ_TOLERANCE, "{place} times {factor}: {off}");
            assert_eq!(wrong.different(&run()), 1);
        }
        let mut wrong = run();
        wrong.inputs[BLOCKS][[TOKENS - 1, 47]] *= 1.01;
        assert!(stream.off_formula(&wrong) > READ_TOLERANCE);
        // An embedding that is not the stream's, in one value of each branch, then the last bit of the last stream.
        let mut other = tokens.part(0..TOKENS);
        other.embedding[[TOKENS - 1, 47]] *= 1.01;
        assert_eq!(stream.wrong_writes(&run(), &other), BRANCHES);
        let mut wrong = run();
        let value = &mut wrong.streams[BLOCKS][[TOKENS - 1, 191]];
        *value = f32::from_bits(value.to_bits() ^ 1);
        assert_eq!(stream.wrong_writes(&wrong, &tokens), 1);
        // Writes whose product is not rounded.
        let mut fused = run();
        let out = tokens.output(BLOCKS - 1, &fused.inputs[BLOCKS - 1]);
        let (before, reads) = (fused.streams[BLOCKS - 1].clone(), fused.reads[BLOCKS - 1].clone());
        for ((token, place), value) in fused.streams[BLOCKS].indexed_iter_mut() {
            let scale = reads[[token, 16 + BRANCHES + place / 48]];
            *value = scale.mul_add(out[[token, place % 48]], before[[token, place]]);
        }
        assert!(stream.wrong_writes(&fused, &tokens) > 100);
    }

    #[test]
    fn a_part_of_the_tokens_is_a_part_of_the_run() {
        let (stream, tokens) = (Stream::random(48, 16).unwrap(), Tokens::random(48));
        let (all, part) = (stream.reference(&tokens), stream.reference(&tokens.part(3..11)));
        for (found, expected) in part.all().zip(all.part(3..11).all()) {
            assert_eq!(found.dim(), expected.dim());
        }
        assert!(stream.furthest(&part, &all.part(3..11)) < STREAM_TOLERANCE);
        assert!(stream.furthest(&part, &all.part(4..12)) > 0.1);
        let first = tokens.embedding.slice(s![0, ..]);
        assert!(first.iter().all(|value| value.abs() < 1e-3), "{first}");
    }
}
