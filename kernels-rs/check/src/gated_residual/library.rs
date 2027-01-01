//! The kernels that a read has where a library makes its products with `down` and `up`. The host makes the products
//! here, each value the sum in f64 rounded to f32, so that every value that a kernel writes has one formula.

use std::error::Error;
use std::ops::Range;

use half::f16;
use inspiral_kernel_abi::k::{gated_residual_down, gated_residual_gates, gated_residual_low, gated_residual_wide};
use inspiral_kernel_abi::{self as abi, F16, In, KernelId, Maybe, Out};
use ndarray::{Array2, s};

use super::{BRANCHES, PARTS, Run, Site, Stream, TOKENS, Weights, different, sigmoid};
use crate::cases::{distance, furthest, packed};
use crate::hip::{Buffer, Device, Launch};
use crate::{Guarded, MARK, Outcome, floats, read};

/// The most that a value with a sigmoid may differ from its formula, relative to itself, and an input, a sum of four
/// of them, relative to its length. The kernels have fewer than 20 steps for such a value, the exponential's among
/// them, most with an error of 6e-8 at most. A gate that is off by 1e-4 of itself is past it.
const TOLERANCE: f64 = 2e-6;

/// The most that an input may differ from the one of the kernels that make the products themselves: these take them in
/// f32, a library in f16, each value off by up to 5e-4 of itself.
const BESIDE: f64 = 1e-3;

/// One token alone, a part as well.
const LAST: Range<usize> = TOKENS - 1..TOKENS;

/// What the kernels wrote for one read and the products between them, a row for each token.
struct Around {
    /// The branches' roots, then their scales.
    reads: Array2<f32>,
    wide: Array2<f16>,
    downs: Array2<f32>,
    low: Array2<f16>,
    ups: Array2<f32>,
    input: Array2<f32>,
}

/// The checks for the streams of `run`, with the weights as they are and `moved` in their buffers.
pub fn check(
    device: &Device,
    name: &str,
    stream: &Stream,
    run: &Run,
    [weights, moved]: [&[Weights<'_>]; 2],
) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let (mut wrong, mut others, mut off, mut beside) = (0, 0, 0.0_f64, 0.0_f64);
    for (index, site) in stream.sites.iter().enumerate() {
        let x = &run.streams[index];
        let all = Around::run(device, site, x, &weights[index])?;
        let (values, input) = all.off_formula(site, x, &run.reads[index]);
        wrong += values;
        off = off.max(input);
        beside = beside.max(furthest(&all.input, &run.inputs[index]));
        for tokens in PARTS.into_iter().chain([LAST]) {
            let part = Around::run(device, site, &rows_of(x, &tokens), &weights[index])?;
            others += part.different(&all, tokens.start);
        }
        others += Around::run(device, site, x, &moved[index])?.different(&all, 0);
    }
    let outcome = |what: &str, right: bool, detail: String| (format!("{name}, {what}"), right, detail);
    Ok(vec![
        outcome(
            "around a library's products",
            wrong == 0 && off <= TOLERANCE,
            format!("{wrong} values not as their formula, an input off by {off:.1e} at most"),
        ),
        outcome(
            "around a library's products, a part of the tokens and moved weights",
            others == 0,
            format!("{others} values differ from those of the token among {TOKENS}"),
        ),
        outcome(
            "a library's products beside the kernels'",
            beside <= BESIDE,
            format!("an input off by {beside:.1e} at most"),
        ),
    ])
}

fn rows_of(x: &Array2<f32>, tokens: &Range<usize>) -> Array2<f32> {
    x.slice(s![tokens.clone(), ..]).to_owned()
}

/// The product of each row of `x` with the rows of `matrix`, in the place of a library's.
fn product(matrix: &Array2<f32>, x: &Array2<f16>) -> Array2<f32> {
    let x = x.mapv(f64::from);
    Array2::from_shape_fn((x.nrows(), matrix.nrows()), |(token, row)| {
        let pairs = matrix.row(row).into_iter().zip(x.row(token));
        pairs.map(|(&weight, x)| f64::from(weight) * x).sum::<f64>() as f32
    })
}

impl Around {
    /// The kernels on the stream `x`, with the host's products between them.
    fn run(device: &Device, site: &Site, x: &Array2<f32>, weights: &Weights<'_>) -> Result<Self, Box<dyn Error>> {
        use abi::gated_residual::{CHUNK, DOWN_BLOCK, LDS_BYTES, WRITE_BLOCK};
        let (count, width, rank) = (x.nrows(), x.ncols(), site.weights.down.nrows());
        let hidden = width / BRANCHES;
        assert!(hidden.is_multiple_of(CHUNK as usize));
        let half = |buffer: &Buffer<'_, u16>| buffer.as_ptr().wrapping_add(weights.at).cast::<F16>().cast_const();
        let halves = |len: usize| Guarded::new(device, &vec![MARK as u16; len], MARK as u16);
        let rows = |values: Vec<f32>| Array2::from_shape_vec((count, values.len() / count), values);
        let half_rows = |values: Vec<u16>| {
            let values: Vec<f16> = values.into_iter().map(f16::from_bits).collect();
            Array2::from_shape_vec((count, values.len() / count), values)
        };
        // A block has `values` of one token.
        let launch = |values: usize, branches: Option<u32>| {
            let groups = (values as u32).div_ceil(WRITE_BLOCK);
            Launch {
                blocks: branches.map_or([groups, count as u32, 1], |branches| [groups, branches, count as u32]),
                threads: WRITE_BLOCK,
                lds: LDS_BYTES,
            }
        };
        let on_device = device.buffer(&packed(x))?;
        let row = 2 * BRANCHES;

        // The last mixer has no `inject`; the kernel then takes the first rows of `down`, and nothing reads the scales.
        let inject = half(weights.inject.as_ref().unwrap_or(&weights.down));
        let reads = floats(device, count * row)?;
        let id = KernelId::gated_residual_down_r1;
        let args = gated_residual_down::Args {
            x: In(on_device.as_ptr()),
            norm: In(half(&weights.norm)),
            down: In(inject),
            inject: Maybe(inject),
            y: Out(reads.as_ptr().cast()),
            d: hidden as u32,
            rank: 0,
            nt: count as u32,
            eps: weights.eps,
        };
        let blocks = Launch {
            blocks: [1, count as u32, 1],
            threads: DOWN_BLOCK,
            lds: LDS_BYTES,
        };
        // SAFETY: `count` tokens of the stream, weights for its width, four rows of `inject`, and room for the rows.
        unsafe { device.run::<gated_residual_down::K>(id, &args, blocks) }?;
        let found = rows(read(&reads, id)?)?;

        let wide = halves(count * width)?;
        let id = KernelId::gated_residual_wide;
        let args = gated_residual_wide::Args {
            x: In(on_device.as_ptr()),
            norm: In(half(&weights.norm)),
            reads: In(reads.as_ptr().cast()),
            y: Out(wide.as_ptr().cast()),
            d: hidden as u32,
            row: row as u32,
        };
        // SAFETY: as above, the rows with the roots are written, and there is room for a stream in f16.
        unsafe { device.run::<gated_residual_wide::K>(id, &args, launch(hidden, Some(BRANCHES as u32))) }?;
        let wide = half_rows(wide.read(id)?)?;

        let downs = product(&site.weights.down, &wide);
        let (from, low) = (device.buffer(&packed(&downs))?, halves(count * rank)?);
        let id = KernelId::gated_residual_low;
        let args = gated_residual_low::Args {
            x: In(from.as_ptr()),
            y: Out(low.as_ptr().cast()),
            rank: rank as u32,
        };
        // SAFETY: `rank` values for each token, and room for as many.
        unsafe { device.run::<gated_residual_low::K>(id, &args, launch(rank, None)) }?;
        let low = half_rows(low.read(id)?)?;

        let ups = product(&site.weights.up, &low);
        let (gates, input) = (device.buffer(&packed(&ups))?, floats(device, count * hidden)?);
        let id = KernelId::gated_residual_gates;
        let args = gated_residual_gates::Args {
            x: In(on_device.as_ptr()),
            norm: In(half(&weights.norm)),
            gates: In(gates.as_ptr()),
            reads: In(reads.as_ptr().cast()),
            y: Out(input.as_ptr().cast()),
            d: hidden as u32,
            row: row as u32,
        };
        // SAFETY: the stream, a gate for each of its values and the rows with the roots, and room for the inputs.
        unsafe { device.run::<gated_residual_gates::K>(id, &args, launch(hidden, None)) }?;
        Ok(Self {
            reads: found,
            wide,
            downs,
            low,
            ups,
            input: rows(read(&input, id)?)?,
        })
    }

    /// The values that are not as their formula, and the largest distance of an input from its own. `packed` has the
    /// rows of the kernels that make the products, for the same stream `x`: their roots, and their scales if there are.
    fn off_formula(&self, site: &Site, x: &Array2<f32>, packed: &Array2<f32>) -> (usize, f64) {
        let hidden = x.ncols() / BRANCHES;
        let mut wrong = 0;
        for (found, expected) in self.reads.rows().into_iter().zip(packed.rows()) {
            let expected = expected.iter().skip(site.weights.down.nrows());
            let pairs = found.iter().zip(expected);
            wrong += pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        // Each product rounded to f32, then the value to f16.
        let n = |token: usize, place: usize| {
            x[[token, place]] * self.reads[[token, place / hidden]] * (site.weights.norm[place] + 1.0)
        };
        let of_n = self.wide.indexed_iter();
        wrong += of_n
            .filter(|&((token, place), value)| value.to_bits() != f16::from_f32(n(token, place)).to_bits())
            .count();
        for (value, &product) in self.low.iter().zip(&self.downs) {
            let v = f64::from(product) / BRANCHES as f64;
            let ends = [1.0 - TOLERANCE, 1.0 + TOLERANCE].map(|of| f16::from_f64(v * sigmoid(v) * of));
            // A NaN is in no range.
            let within = (ends[0].min(ends[1])..=ends[0].max(ends[1])).contains(value);
            wrong += usize::from(!within);
        }
        let mut off = 0.0_f64;
        for (token, found) in self.input.rows().into_iter().enumerate() {
            let value = |place: usize| {
                let norm = 1.0 + f64::from(site.weights.norm[place]);
                let n = f64::from(x[[token, place]]) * f64::from(self.reads[[token, place / hidden]]) * norm;
                sigmoid(self.ups[[token, place]].into()) * n / BRANCHES as f64
            };
            let input: Vec<f64> = (0..hidden)
                .map(|place| (0..BRANCHES).map(|branch| value(branch * hidden + place)).sum())
                .collect();
            let found: Vec<f64> = found.iter().map(|&value| value.into()).collect();
            let apart = distance(&found, &input);
            off = if apart.is_nan() { f64::INFINITY } else { off.max(apart) };
        }
        (wrong, off)
    }

    /// The values whose bits are not those of the tokens from `first` on of `all`.
    fn different(&self, all: &Self, first: usize) -> usize {
        let tokens = first..first + self.input.nrows();
        let floats = [
            (&self.reads, &all.reads),
            (&self.downs, &all.downs),
            (&self.ups, &all.ups),
            (&self.input, &all.input),
        ];
        let halves = [(&self.wide, &all.wide), (&self.low, &all.low)];
        let floats = floats.map(|(found, all)| different(found, &rows_of(all, &tokens)));
        let halves = halves.map(|(found, all)| {
            let all = all.slice(s![tokens.clone(), ..]);
            let pairs = found.iter().zip(all);
            pairs.filter(|(a, b)| a.to_bits() != b.to_bits()).count()
        });
        floats.iter().chain(&halves).sum()
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use ndarray::{Array2, s};

    use super::super::{BLOCKS, BRANCHES, Fault, Stream, TOKENS, Tokens, sigmoid, spread};
    use super::{Around, BESIDE, TOLERANCE, furthest, product};

    /// The last read of a stream that has scales, as the kernels make it but for less rounding in the values with a
    /// sigmoid; then the packed rows and the inputs of the kernels that make the products.
    fn exact(stream: &Stream, x: &Array2<f32>) -> (Around, Array2<f32>, Array2<f32>) {
        let site = &stream.sites[BLOCKS - 1];
        let (mut packed, mut inputs) = (Vec::new(), Vec::new());
        for x in x.rows() {
            let (read, input) = site.exact(&x.iter().map(|&value| value.into()).collect::<Vec<_>>(), Fault::None);
            packed.extend(read.into_iter().map(|value| value as f32));
            inputs.extend(input.into_iter().map(|value| value as f32));
        }
        let rows = |values: Vec<f32>| Array2::from_shape_vec((TOKENS, values.len() / TOKENS), values).unwrap();
        let (packed, inputs) = (rows(packed), rows(inputs));
        let reads = packed.slice(s![.., stream.rank..]).to_owned();
        let norm = &site.weights.norm;
        let n = |(token, place): (usize, usize)| {
            x[[token, place]] * reads[[token, place / stream.hidden]] * (norm[place] + 1.0)
        };
        let wide = Array2::from_shape_fn(x.dim(), |at| f16::from_f32(n(at)));
        let downs = product(&site.weights.down, &wide);
        let low = downs.mapv(|value| {
            let v = value / BRANCHES as f32;
            f16::from_f32(v * sigmoid(v.into()) as f32)
        });
        let ups = product(&site.weights.up, &low);
        let input = Array2::from_shape_fn((TOKENS, stream.hidden), |(token, place)| {
            let places = (0..BRANCHES).map(|branch| branch * stream.hidden + place);
            let gated = places.map(|place| sigmoid(ups[[token, place]].into()) as f32 * n((token, place)));
            gated.sum::<f32>() / BRANCHES as f32
        });
        let around = Around {
            reads,
            wide,
            downs,
            low,
            ups,
            input,
        };
        (around, packed, inputs)
    }

    #[test]
    fn a_wrong_value_is_seen() {
        let (stream, tokens) = (Stream::random(48, 16).unwrap(), Tokens::random(48));
        let x = spread(tokens.embedding.view(), BRANCHES);
        let site = &stream.sites[BLOCKS - 1];
        let made = |change: fn(&mut Around)| {
            let (mut around, packed, _) = exact(&stream, &x);
            change(&mut around);
            around.off_formula(site, &x, &packed)
        };
        let (wrong, off) = made(|_| ());
        assert!(wrong == 0 && off < TOLERANCE / 4.0, "{wrong} {off}");

        const LAST: usize = TOKENS - 1;
        // A scale, which nothing here reads; then the last bit of a value in f16, before the products and between them.
        assert_eq!(made(|around| around.reads[[LAST, 7]] *= 1.000_001).0, 1);
        let changed = made(|around| {
            let value = &mut around.wide[[LAST, 191]];
            *value = f16::from_bits(value.to_bits() ^ 1);
        });
        assert_eq!(changed.0, 1);
        let changed = made(|around| {
            let value = &mut around.low[[LAST, 15]];
            *value = f16::from_bits(value.to_bits() + 1);
        });
        assert_eq!(changed.0, 1);
        assert_eq!(made(|around| around.low[[LAST, 0]] = f16::NAN).0, 1);
        assert!(made(|around| around.input[[LAST, 47]] *= 1.001).1 > TOLERANCE);
        assert_eq!(made(|around| around.input[[0, 0]] = f32::NAN).1, f64::INFINITY);
        // Another root for the values that are made from it.
        let (wrong, off) = made(|around| around.reads[[LAST, 0]] *= 1.001);
        assert!(wrong > 20 && off > TOLERANCE, "{wrong} {off}");
    }

    #[test]
    fn the_inputs_in_f16_are_near_the_ones_in_f32() {
        for (hidden, rank) in [(592, 48), (40, 8)] {
            let (stream, tokens) = (Stream::random(hidden, rank).unwrap(), Tokens::random(hidden));
            let (around, _, inputs) = exact(&stream, &spread(tokens.embedding.view(), BRANCHES));
            let off = furthest(&around.input, &inputs);
            assert!(off > 1e-5 && off < BESIDE / 1.5, "{hidden}, {rank}: {off}");
        }
    }

    #[test]
    fn a_part_of_the_tokens_is_compared_with_its_own() {
        let (stream, tokens) = (Stream::random(48, 16).unwrap(), Tokens::random(48));
        let (all, ..) = exact(&stream, &spread(tokens.embedding.view(), BRANCHES));
        let part = |first: usize| Around {
            reads: all.reads.slice(s![first..first + 4, ..]).to_owned(),
            wide: all.wide.slice(s![first..first + 4, ..]).to_owned(),
            downs: all.downs.slice(s![first..first + 4, ..]).to_owned(),
            low: all.low.slice(s![first..first + 4, ..]).to_owned(),
            ups: all.ups.slice(s![first..first + 4, ..]).to_owned(),
            input: all.input.slice(s![first..first + 4, ..]).to_owned(),
        };
        assert_eq!(part(3).different(&all, 3), 0);
        assert!(part(3).different(&all, 4) > 1000);
        let mut wrong = part(3);
        wrong.low[[3, 15]] = f16::from_bits(wrong.low[[3, 15]].to_bits() ^ 1);
        assert_eq!(wrong.different(&all, 3), 1);
    }
}
