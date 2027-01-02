//! The sparse attention whose cells are split over several blocks, `sparse_attn_part` and `sparse_attn_fold`, held to
//! its formula on the CPU, and a token alone to the same token among others, bit for bit.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use half::f16;
use inspiral_kernel_abi::k::{sparse_attn_fold, sparse_attn_part};
use inspiral_kernel_abi::sparse_attn_part::{BLOCK, HEADS, LATENT, LDS_BYTES, PART, PARTS, PIECE};
use inspiral_kernel_abi::{In, KernelId, Out, sparse_attn_fold as fold};

use crate::cases::{Random, distance};
use crate::hip::{Buffer, Device, Launch};
use crate::{Guarded, MARK, Outcome};

/// The most that a head's output may differ from the formula, relative to its length. The weights are rounded to f16:
/// each is off by up to 5e-4 of itself, or by 3e-8 if it is small, and the tensor cores cut their sums toward zero.
const TOLERANCE: f64 = 5e-4;

/// The cells of a token in GLM-5.3-Flash: 512 blocks of 4, and a tail of 3.
const MODEL: usize = 2051;
const TAIL: usize = 3;

/// The rows of the cache. The first has no numbers, and no token has it: the kernel loads it in the place of a cell
/// that does not count, and must not use it.
const ROWS: usize = 6000;

/// The scale of the scores in the model. They then differ by a few units, and every cell has a share.
const SCALE: f32 = 0.0625;

/// A scale at which a few cells have all the weight, and a larger score leaves almost nothing of the sums before it.
const SHARP: f32 = 3.0;

/// Which of a token's cells count.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Counted {
    All,
    /// Two thirds of them, anywhere.
    Some,
    /// None in the middle of the list: whole tiles and whole pieces without one.
    Ends,
    /// The last three.
    Tail,
    None,
}

impl Counted {
    fn has(self, cell: usize, n_sel: usize, random: &mut Random) -> bool {
        match self {
            Self::All => true,
            Self::Some => !(random.next() >> 20).is_multiple_of(3),
            Self::Ends => cell < n_sel / 5 || cell >= n_sel - n_sel / 5,
            Self::Tail => cell + TAIL >= n_sel,
            Self::None => false,
        }
    }
}

impl Display for Counted {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::All => "all count",
            Self::Some => "two thirds count",
            Self::Ends => "those in the middle do not count",
            Self::Tail => "the last three count",
            Self::None => "none counts",
        })
    }
}

/// Some tokens' queries and cells.
#[derive(Clone)]
struct Tokens {
    n_sel: usize,
    scale: f32,
    /// `[token][HEADS][LATENT]`.
    q: Vec<f32>,
    /// `[token][n_sel]`, as the mask. A cell that does not count is no row of the cache: the kernel must not read it.
    cells: Vec<i32>,
    mask: Vec<f32>,
}

impl Tokens {
    fn random(random: &mut Random, count: usize, n_sel: usize, scale: f32, counted: Counted) -> Self {
        let q = (0..count * HEADS * LATENT).map(|_| 2.0 * random.signed()).collect();
        let (mut cells, mut mask) = (Vec::new(), Vec::new());
        for cell in (0..count).flat_map(|_| 0..n_sel) {
            let counts = counted.has(cell, n_sel, random);
            let row = 1 + (random.next() >> 20) as usize % (ROWS - 1);
            cells.push(if counts { row as i32 } else { i32::MAX });
            mask.push(if counts { 0.0 } else { f32::NEG_INFINITY });
        }
        Self {
            n_sel,
            scale,
            q,
            cells,
            mask,
        }
    }

    fn count(&self) -> usize {
        self.cells.len() / self.n_sel
    }

    /// The tokens `which` of these, in that order.
    fn of(&self, which: &[usize]) -> Self {
        fn rows<T: Copy>(all: &[T], n: usize, which: &[usize]) -> Vec<T> {
            which.iter().flat_map(|&at| &all[at * n..][..n]).copied().collect()
        }
        Self {
            n_sel: self.n_sel,
            scale: self.scale,
            q: rows(&self.q, HEADS * LATENT, which),
            cells: rows(&self.cells, self.n_sel, which),
            mask: rows(&self.mask, self.n_sel, which),
        }
    }

    /// Head `head` of token `at` by the formula, with the query in f16 as the kernel has it.
    fn formula(&self, cache: &[f16], at: usize, head: usize) -> Vec<f64> {
        let q: Vec<f64> = self.q[(at * HEADS + head) * LATENT..][..LATENT]
            .iter()
            .map(|&x| f16::from_f32(x).to_f64())
            .collect();
        let list = at * self.n_sel..(at + 1) * self.n_sel;
        let rows: Vec<&[f16]> = self.cells[list.clone()]
            .iter()
            .zip(&self.mask[list])
            .filter(|&(_, &mask)| mask == 0.0)
            .map(|(&cell, _)| &cache[cell as usize * LATENT..][..LATENT])
            .collect();
        let scores: Vec<f64> = rows
            .iter()
            .map(|row| row.iter().zip(&q).map(|(a, b)| a.to_f64() * b).sum::<f64>() * f64::from(self.scale))
            .collect();
        let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass: f64 = scores.iter().map(|score| (score - most).exp()).sum();
        let mut out = vec![0.0; LATENT];
        for (row, score) in rows.iter().zip(&scores) {
            let weight = (score - most).exp() / mass;
            for (out, value) in out.iter_mut().zip(*row) {
                *out += weight * value.to_f64();
            }
        }
        out
    }
}

/// The output's bits, `[token][HEADS][LATENT]`, by the two launches.
fn attend(device: &Device, cache: &Buffer<'_, f16>, of: &Tokens) -> Result<Vec<u32>, Box<dyn Error>> {
    let (count, pieces) = (of.count(), of.n_sel.div_ceil(PIECE));
    let (q, cells, mask) = (
        device.buffer(&of.q)?,
        device.buffer(&of.cells)?,
        device.buffer(&of.mask)?,
    );
    let part = Guarded::new(device, &vec![MARK; count * pieces * PART], MARK)?;
    let out = Guarded::new(device, &vec![MARK; count * HEADS * LATENT], MARK)?;
    let (n_tok, pieces) = (u32::try_from(count)?, u32::try_from(pieces)?);
    let args = sparse_attn_part::Args {
        q: In(q.as_ptr()),
        kv: In(cache.as_ptr().cast()),
        cells: In(cells.as_ptr()),
        mask: In(mask.as_ptr()),
        part: Out(part.as_ptr().cast()),
        n_sel: u32::try_from(of.n_sel)?,
        pieces,
        scale: of.scale,
    };
    let launch = Launch {
        blocks: [pieces, n_tok, 1],
        threads: BLOCK,
        lds: LDS_BYTES,
    };
    // SAFETY: the buffers have the sizes that the kernel's description gives for these numbers, and each cell that
    // counts is a row of the cache.
    unsafe { device.run::<sparse_attn_part::K>(KernelId::sparse_attn_part, &args, launch) }?;
    part.read(KernelId::sparse_attn_part)?;
    let args = sparse_attn_fold::Args {
        part: In(part.as_ptr().cast()),
        out: Out(out.as_ptr().cast()),
        pieces,
        n_tok,
    };
    let launch = Launch {
        blocks: [(HEADS * PARTS * 32) as u32 / fold::BLOCK, n_tok, 1],
        threads: fold::BLOCK,
        lds: fold::LDS_BYTES,
    };
    // SAFETY: as above, and the launch before wrote every part.
    unsafe { device.run::<sparse_attn_fold::K>(KernelId::sparse_attn_fold, &args, launch) }?;
    let out = out.read(KernelId::sparse_attn_fold)?;
    // The kernel's order is [HEADS][token][LATENT].
    Ok((0..count)
        .flat_map(|at| (0..HEADS).map(move |head| (head * count + at) * LATENT))
        .flat_map(|from| &out[from..][..LATENT])
        .copied()
        .collect())
}

/// The furthest head from the formula. A head without a cell must be zeros: a distance of 0 or of infinity.
fn furthest(of: &Tokens, cache: &[f16], found: &[u32]) -> f64 {
    let (heads, rest) = found.as_chunks::<LATENT>();
    assert!(rest.is_empty(), "whole heads");
    let far = heads.iter().enumerate().map(|(at, found)| {
        let expected = of.formula(cache, at / HEADS, at % HEADS);
        if expected.iter().all(|&x| x == 0.0) {
            return if found.iter().all(|&bits| bits == 0) {
                0.0
            } else {
                f64::INFINITY
            };
        }
        let found: Vec<f64> = found.iter().map(|&bits| f32::from_bits(bits).into()).collect();
        distance(&found, &expected)
    });
    // `max` would drop a NaN.
    far.fold(
        0.0,
        |max: f64, far| if far.is_nan() { f64::INFINITY } else { max.max(far) },
    )
}

/// All checks of the split attention.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut random = Random(17);
    let cache: Vec<f16> = (0..ROWS * LATENT)
        .map(|at| {
            if at < LATENT {
                f16::NAN
            } else {
                f16::from_f32(1.5 * random.signed())
            }
        })
        .collect();
    let rows = device.buffer(&cache)?;
    let mut outcomes = Vec::new();
    for counted in [Counted::All, Counted::Some, Counted::Ends, Counted::Tail, Counted::None] {
        // One cell, a tile, a piece and their neighbours, as many pieces as the second launch takes at once and one
        // more, and the model's.
        let (mut worst, mut launches) = (0.0_f64, 0);
        let sizes =
            [1, 16, 17, PIECE - 1, PIECE, PIECE + 1, 4 * PIECE, 4 * PIECE + 1, MODEL].map(|n_sel| (n_sel, SCALE));
        let sharp = [17, PIECE + 1, 4 * PIECE + 1, MODEL].map(|n_sel| (n_sel, SHARP));
        for (n_sel, scale) in sizes.into_iter().chain(sharp) {
            let tokens = Tokens::random(&mut random, 2, n_sel, scale, counted);
            worst = worst.max(furthest(&tokens, &cache, &attend(device, &rows, &tokens)?));
            launches += 1;
        }
        outcomes.push((
            format!("the split attention, 1 to {MODEL} cells, {counted}"),
            worst <= TOLERANCE && (counted != Counted::None || worst == 0.0),
            format!("a head off by {worst:.1e} at most, in {launches} cases"),
        ));
        outcomes.push(check_places(device, &rows, &mut random, counted)?);
    }
    outcomes.extend(controls(device, &rows, &cache, &mut random)?);
    Ok(outcomes)
}

/// A token alone, and in each place among others.
fn check_places(
    device: &Device,
    cache: &Buffer<'_, f16>,
    random: &mut Random,
    counted: Counted,
) -> Result<Outcome, Box<dyn Error>> {
    const MOST: usize = 15;
    let one = Tokens::random(random, 1, MODEL, SCALE, counted);
    let mut all = Tokens::random(random, MOST, MODEL, SCALE, Counted::Some);
    all.q.extend(&one.q);
    all.cells.extend(&one.cells);
    all.mask.extend(&one.mask);
    let alone = attend(device, cache, &one)?;
    let (mut places, mut wrong) = (0, 0);
    for count in [2, 3, 4, 8, MOST] {
        for place in [0, count / 2, count - 1] {
            let mut which: Vec<usize> = (0..count).collect();
            which[place] = MOST;
            let found = attend(device, cache, &all.of(&which))?;
            places += 1;
            wrong += usize::from(found[place * alone.len()..][..alone.len()] != alone);
        }
    }
    Ok((
        format!("the split attention, a token alone and among up to {MOST}, {counted}"),
        wrong == 0,
        format!("other bits in {wrong} of {places} places"),
    ))
}

/// Checks that cannot fail show nothing: one cell more or another one must be seen, in the last piece too.
fn controls(
    device: &Device,
    rows: &Buffer<'_, f16>,
    cache: &[f16],
    random: &mut Random,
) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let tokens = Tokens::random(random, 1, MODEL, SCALE, Counted::Tail);
    let found = attend(device, rows, &tokens)?;
    let mut outcomes = Vec::new();
    for cell in [0, PIECE, MODEL - 1] {
        let mut others = tokens.clone();
        others.mask[cell] = 0.0;
        others.cells[cell] = if cell == MODEL - 1 {
            tokens.cells[cell] % (ROWS as i32 - 1) + 1
        } else {
            7
        };
        let (formula, bits) = (furthest(&others, cache, &found), attend(device, rows, &others)?);
        outcomes.push((
            format!("control: the split attention with another cell {cell} must be off"),
            formula > 10.0 * TOLERANCE && bits != found,
            format!("off by {formula:.1e}"),
        ));
    }
    Ok(outcomes)
}
