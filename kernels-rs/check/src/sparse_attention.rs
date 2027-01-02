//! Qwen4's sparse attention: each of its kernels held to its formula, and a whole layer, with its indexer and its
//! caches, held to the CPU reference (`inspiral-qwen4`).
//!
//! The choice of the blocks is the radix select's, and `sel_expand` gives the cells. Blocks with equal scores are
//! planned, as the reference orders them by their number. The products with the layer's matrices and the writes to the
//! caches are not part of this check: they are computed here, on the CPU.

use std::array;
use std::cmp::Ordering;
use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::ops::Range;
use std::ptr::null;

use half::f16;
use inspiral_kernel_abi::k::{
    block_scores, rms_norm_rope, rows_mean, sel_expand, sparse_attn_kv, sparse_attn_kv_fold, sparse_attn_kv_part,
    topk_bitonic, topk_radix,
};
use inspiral_kernel_abi::{self as abi, In, KernelId, Maybe, Out};
use inspiral_qwen4::rope::Rope;
use inspiral_qwen4::sparse_attention::{
    Indexer, IndexerConfig, IndexerWeights, Selection, SparseAttention, SparseAttentionWeights,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, Slice, s};

use crate::cases::{Random, distance, furthest, packed};
use crate::hip::{Device, Launch};
use crate::{Guarded, MARK, Outcome, floats, read};

/// The most that a value of `rms_norm_rope` may differ from the formula, relative to the length of its pair, or to
/// itself where it does not turn. The sine and the cosine are good to 2e-7; the norm, with its sum of up to 256
/// squares, and the products have about as much again.
const ROPE_TOLERANCE: f64 = 1e-6;

/// The most that a score may differ from the formula, relative to the sum of its products without their signs. 128
/// products are added in 8 steps of 16, each with an error of 6e-8 of the sum for each product at most.
const SCORE_TOLERANCE: f64 = 2e-6;

/// The most that a head's output may differ from the formula, relative to its length.
const ATTENTION_TOLERANCE: f64 = 5e-6;

/// The most that a row of the layer's output may differ from the reference, relative to its length. The caches hold
/// keys and values in f16, each off by up to 5e-4 of itself.
const LAYER_TOLERANCE: f64 = 2e-3;

/// How far a block's score may be from the edge of the choice, relative to the largest score, where the GPU and the
/// reference choose differently: the queries and the cached keys are in f16.
const EDGE: f64 = 1e-3;

const HEADS: usize = abi::sparse_attn_kv::HEADS;
const KEY_HEADS: usize = abi::sparse_attn_kv::KEY_HEADS;
const HEAD: usize = abi::sparse_attn_kv::HEAD_DIM;
const ROW: usize = KEY_HEADS * HEAD;
const INDEX_HEADS: usize = abi::block_scores::HEADS;
const INDEX_HEAD: usize = abi::block_scores::HEAD_DIM;
const BLOCK: usize = abi::rows_mean::ROWS as usize;
const PAIRS: usize = 32;
const BASE: f32 = 1e7;
const PIECE: usize = abi::sparse_attn_kv_part::PIECE;
/// The most tokens that a step of Qwen4 has, whose attention is the split one.
const STEP: usize = 8;
const NORM_EPS: f32 = 1e-6;

/// A fault that the comparison with the reference must see.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// The blocks' keys turn at the position of the last token.
    Start,
    /// The cells of a block have their own positions in place of the block's end: a token then has some of them twice.
    Ends,
    /// The top k is the network of `topk_bitonic`, which has an order of its own for equal scores.
    Ties,
    /// Each head has the gate of the head before it.
    Gate,
}

/// The forms of the attention.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Form {
    /// `sparse_attn_kv`, a block for each token.
    Whole,
    /// `sparse_attn_kv_part` and `sparse_attn_kv_fold`, a block for each piece of a token's cells.
    Split,
}

impl Display for Form {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Whole => "sparse_attn_kv",
            Self::Split => "sparse_attn_kv_part and _fold",
        })
    }
}

/// All checks of the sparse attention.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    // The queries, the keys and the indexer's of Qwen4, and an odd length of which all pairs turn.
    for (n, heads, pairs) in [
        (HEAD, HEADS, 32),
        (HEAD, 2, 32),
        (INDEX_HEAD, 4, 32),
        (INDEX_HEAD, 1, 32),
        (91, 3, 45),
    ] {
        let worst = check_rope(device, n, heads, pairs)?;
        let what = format!("rms_norm_rope, {heads} heads of {n}, {pairs} pairs");
        let detail = format!("a value off by {worst:.1e} of its pair at most");
        outcomes.push((what, worst <= ROPE_TOLERANCE, detail));
    }
    let different = check_mean(device)?;
    let detail = format!("{different} values differ");
    outcomes.push(("rows_mean".to_owned(), different == 0, detail));
    for blocks in [600, 1024, 2500] {
        let (worst, problem) = check_choice(device, blocks)?;
        let what = format!("the choice among {blocks} blocks");
        let right = worst <= SCORE_TOLERANCE && problem.is_none();
        let problem = problem.unwrap_or_else(|| "each choice in the order of the scores and the blocks".to_owned());
        outcomes.push((what, right, format!("a score off by {worst:.1e} at most, {problem}")));
    }
    // Some sizes, the model's, and around a piece of the split form, as many pieces as its second launch takes at once,
    // and one more.
    let at_once = abi::sparse_attn_kv_fold::STEP * PIECE;
    let sizes = [1, 31, 99, PIECE - 1, PIECE, PIECE + 1, at_once, at_once + 1, 2051];
    let cases = [Form::Whole, Form::Split].map(|form| sizes.map(|cells| (form, cells)));
    for (form, cells) in cases.into_iter().flatten() {
        let Attended { worst, empty, moved } = check_attention(device, form, cells)?;
        let right = worst <= ATTENTION_TOLERANCE && empty == "0" && moved == 0;
        let detail =
            format!("a head off by {worst:.1e} at most; without a cell {empty}; {moved} tokens have other bits alone");
        outcomes.push((format!("{form} over {cells} cells"), right, detail));
    }
    outcomes.extend(control_cells(device)?);
    outcomes.extend(check_nan(device)?);

    // A prefill, then tokens alone, a few at once, and a chunk that fills no group of the indexer.
    let chunks = [150, 1, 1, 1, 1, 5, 2, 90];
    for (name, layer) in [
        ("random blocks", Layer::random(64, None)),
        ("equal blocks", Layer::random(64, Some(9))),
    ] {
        let name = format!("sparse attention of {name}");
        let x = layer.activations(chunks.iter().sum());
        let run = layer.compare(device, &x, &chunks, Fault::None)?;
        outcomes.push((name.clone(), run.right(layer.contents.is_some()), run.to_string()));
        for fault in [Fault::Start, Fault::Ends, Fault::Ties, Fault::Gate] {
            // The network differs only for equal scores. Keys without values where they turn have no position.
            let seen = match fault {
                Fault::Ties => layer.contents.is_some(),
                Fault::Start => layer.contents.is_none(),
                _ => true,
            };
            if !seen {
                continue;
            }
            let run = layer.compare(device, &x, &chunks, fault)?;
            let what = format!("control: {name} with wrong {fault:?} must be off");
            outcomes.push((what, run.wrong(fault), run.to_string()));
        }
    }
    // The budget of Qwen4, and a few more tokens than it has room for.
    let layer = Layer {
        budget: 2048,
        ..Layer::random(64, None)
    };
    let x = layer.activations(2200);
    let run = layer.compare(device, &x, &[2100, 1, 1, 1, 1, 96], Fault::None)?;
    outcomes.push((
        "sparse attention with Qwen4's budget".to_owned(),
        run.right(false),
        run.to_string(),
    ));
    Ok(outcomes)
}

/// The angle of each pair for one position, as the reference has it (`Rope::new`).
fn rates(pairs: usize) -> Vec<f32> {
    (0..pairs)
        .map(|pair| 1.0 / BASE.powf(pair as f32 / pairs as f32))
        .collect()
}

/// The largest of `values`, infinite if one is a NaN, which `max` would drop.
fn most(values: impl IntoIterator<Item = f64>) -> f64 {
    let max = |max: f64, value: f64| if value.is_nan() { f64::INFINITY } else { max.max(value) };
    values.into_iter().fold(0.0, max)
}

/// The values in f16, as the kernels and the caches round them.
fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().map(|&value| f16::from_f32(value)).collect()
}

/// A kernel's launch.
fn launch(blocks: [u32; 3], threads: u32, lds: u32) -> Launch {
    Launch { blocks, threads, lds }
}

/// `rms_norm_rope` of the vectors of `x`, `heads` in a row, at the strides `strides`, for the rows at `positions`.
fn rope(
    device: &Device,
    x: &[f32],
    w: &[f32],
    [pairs, heads]: [usize; 2],
    strides: [usize; 2],
    positions: &[f32],
) -> Result<Vec<f32>, Box<dyn Error>> {
    let id = KernelId::rms_norm_rope;
    let (n, rows) = (w.len(), positions.len());
    assert!(x.len() >= (rows - 1) * strides[1] + (heads - 1) * strides[0] + n);
    let (x, w, rates, pos) = (
        device.buffer(x)?,
        device.buffer(w)?,
        device.buffer(&rates(pairs))?,
        device.buffer(positions)?,
    );
    let y = floats(device, rows * heads * n)?;
    let args = rms_norm_rope::Args {
        x: In(x.as_ptr()),
        w: In(w.as_ptr()),
        rates: In(rates.as_ptr()),
        pos: In(pos.as_ptr()),
        y: Out(y.as_ptr().cast()),
        ncols: n as u32,
        nheads: heads as u32,
        pairs: pairs as u32,
        s_head: strides[0] as u32,
        s_row: strides[1] as u32,
        eps: NORM_EPS,
    };
    let (block, lds) = (abi::rms_norm_rope::BLOCK, abi::rms_norm_rope::LDS_BYTES);
    // SAFETY: the buffers have the rows at these strides, a position for each, and the output.
    unsafe { device.run::<rms_norm_rope::K>(id, &args, launch([heads as u32, rows as u32, 1], block, lds)) }?;
    read(&y, id)
}

/// Vectors whose squares go from far below the epsilon to far above it, one of them 0, at positions up to 2^20 - 1,
/// read at strides with gaps.
fn check_rope(device: &Device, n: usize, heads: usize, pairs: usize) -> Result<f64, Box<dyn Error>> {
    let rows = 700;
    let (head, row) = (2 * n, 2 * n * heads + 6);
    let mut random = Random((n * heads) as u64);
    let position = |at: usize| {
        if at < 300 {
            at
        } else {
            (1 << 20) - 1 - (at - 300) * (at - 300) * 6
        }
    };
    let positions: Vec<f32> = (0..rows).map(|at| position(at) as f32).collect();
    let x: Vec<f32> = (0..rows * row)
        .map(|place| {
            let at = place / row;
            let scale = 10.0_f32.powf((at % 70) as f32 / 10.0 - 4.0);
            if at == 5 { 0.0 } else { random.signed() * scale }
        })
        .collect();
    let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * random.signed()).collect();
    let found = rope(device, &x, &w, [pairs, heads], [head, row], &positions)?;
    let rates = rates(pairs);
    let mut worst = 0.0_f64;
    for (place, found) in found.chunks_exact(n).enumerate() {
        let (at, start) = (place / heads, place / heads * row + place % heads * head);
        let x = &x[start..start + n];
        let mean = x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / n as f64;
        let scale = 1.0 / (mean + f64::from(NORM_EPS)).sqrt();
        let value = |i: usize| f64::from(x[i]) * scale * f64::from(w[i]);
        let off = |i: usize, expected: f64, length: f64| {
            let error = (f64::from(found[i]) - expected).abs();
            if error == 0.0 { 0.0 } else { error / length }
        };
        for (i, &rate) in rates.iter().enumerate() {
            // The reference and the kernel both round the angle to f32.
            let (sin, cos) = f64::from(positions[at] * rate).sin_cos();
            let (a, b) = (value(i), value(pairs + i));
            let pair = [
                off(i, a * cos - b * sin, a.hypot(b)),
                off(pairs + i, b * cos + a * sin, a.hypot(b)),
            ];
            worst = worst.max(most(pair));
        }
        worst = worst.max(most((2 * pairs..n).map(|i| off(i, value(i), value(i).abs()))));
    }
    Ok(worst)
}

/// The mean of each 4 rows of `cache`, `row` values apart, that `cells` names.
fn mean(device: &Device, cache: &[f16], row: usize, n: usize, cells: &[i32]) -> Result<Vec<f32>, Box<dyn Error>> {
    let id = KernelId::rows_mean;
    let len = cells.len() / BLOCK * n;
    let (x, cells) = (device.buffer(cache)?, device.buffer(cells)?);
    let y = floats(device, len)?;
    let args = rows_mean::Args {
        x: In(x.as_ptr().cast()),
        cells: In(cells.as_ptr()),
        y: Out(y.as_ptr().cast()),
        row: row as u32,
        ncols: n as u32,
        n: len as u32,
    };
    let blocks = [abi::rows_mean::grid(len as u32), 1, 1];
    // SAFETY: the cells are rows of the cache, and the output has a row for each 4.
    unsafe {
        device.run::<rows_mean::K>(
            id,
            &args,
            launch(blocks, abi::rows_mean::BLOCK, abi::rows_mean::LDS_BYTES),
        )
    }?;
    read(&y, id)
}

/// The values that differ from the sum in the order of the cells, divided by 4. The cells are far apart, some are named
/// twice, and their sizes are so different that another order gives other bits.
fn check_mean(device: &Device) -> Result<usize, Box<dyn Error>> {
    let (row, n, rows, blocks) = (136, 128, 90, 37);
    let mut random = Random(3);
    let cache: Vec<f16> = (0..rows * row)
        .map(|place| f16::from_f32(random.signed() * [1e-2, 1.0, 1e2, 3e4][place / row % 4]))
        .collect();
    let cells: Vec<i32> = (0..blocks * BLOCK)
        .map(|at| ((at * 37 + at / 4) % rows) as i32)
        .collect();
    let found = mean(device, &cache, row, n, &cells)?;
    let expected = cells.as_chunks::<BLOCK>().0.iter().flat_map(|cells| {
        let cache = &cache;
        (0..n).map(move |i| {
            let sum = cells
                .iter()
                .fold(0.0_f32, |sum, &cell| sum + cache[cell as usize * row + i].to_f32());
            sum / BLOCK as f32
        })
    });
    let different = found
        .iter()
        .zip(expected)
        .filter(|(found, expected)| found.to_bits() != expected.to_bits());
    Ok(different.count())
}

/// The indexer's queries and the blocks that it sees.
struct Queries<'a> {
    /// `[queries][INDEX_HEADS][INDEX_HEAD]`
    q: &'a [f32],
    positions: &'a [f32],
    /// The cache's row of each query's first block.
    first: &'a [u32],
    blocks: usize,
}

/// `block_scores` of the queries, in groups of 64 or each alone: a row of the blocks for each.
fn scores(device: &Device, queries: &Queries<'_>, cache: &[f16], grouped: bool) -> Result<Vec<f32>, Box<dyn Error>> {
    use abi::block_scores::{LDS_BYTES, NQ, TILE};
    let id = KernelId::block_scores;
    let (t, p) = (queries.positions.len(), queries.blocks);
    let last = queries.first.iter().max().ok_or("no query")?;
    assert!(queries.q.len() == t * INDEX_HEADS * INDEX_HEAD && cache.len() >= (*last as usize + p) * INDEX_HEAD);
    let (q, cache) = (device.buffer(queries.q)?, device.buffer(cache)?);
    let (pos, pbase) = (device.buffer(queries.positions)?, device.buffer(queries.first)?);
    let out = floats(device, t * p)?;
    let nq = if grouped { NQ } else { 1 };
    let args = block_scores::Args {
        q: In(q.as_ptr()),
        cache: In(cache.as_ptr().cast()),
        pos: In(pos.as_ptr()),
        out: Out(out.as_ptr().cast()),
        p: p as u32,
        t: t as u32,
        pbase: In(pbase.as_ptr()),
        nq,
    };
    let blocks = [(p as u32).div_ceil(TILE), (t as u32).div_ceil(nq), 1];
    // SAFETY: the buffers have these sizes, and each query's blocks are rows of the cache.
    unsafe { device.run::<block_scores::K>(id, &args, launch(blocks, abi::block_scores::BLOCK, LDS_BYTES)) }?;
    read(&out, id)
}

/// The best `k` blocks of each row of `scores`, by the radix select or, as a fault, by ggml's network.
fn best(
    device: &Device,
    scores: &[f32],
    positions: &[f32],
    k: usize,
    fault: Fault,
) -> Result<Vec<i32>, Box<dyn Error>> {
    let (t, p) = (positions.len(), scores.len() / positions.len());
    let (scores, pos) = (device.buffer(scores)?, device.buffer(positions)?);
    let sel = Guarded::new(device, &vec![-1_i32; t * k], MARK as i32)?;
    let (blocks, p, k) = ([t as u32, 1, 1], p as u32, k as u32);
    let (scores, out) = (In(scores.as_ptr()), Out(sel.as_ptr()));
    // SAFETY: a row of p scores and a position for each query, and the output has k for each.
    let id = if fault == Fault::Ties {
        use abi::topk_select::bitonic::{BLOCK, LDS_BYTES};
        let (id, args) = (KernelId::topk_bitonic, topk_bitonic::Args { scores, p, k, sel: out });
        unsafe { device.run::<topk_bitonic::K>(id, &args, launch(blocks, BLOCK, LDS_BYTES)) }?;
        id
    } else {
        use abi::topk_radix::{BLOCK, LDS_BYTES};
        let pos = In(pos.as_ptr());
        let (id, args) = (
            KernelId::topk_radix,
            topk_radix::Args {
                scores,
                pos,
                p,
                k,
                sel: out,
            },
        );
        unsafe { device.run::<topk_radix::K>(id, &args, launch(blocks, BLOCK, LDS_BYTES)) }?;
        id
    };
    sel.read(id)
}

/// The blocks that a token at `position` sees of `blocks`.
fn seen(position: f32, blocks: usize) -> usize {
    ((position as usize + 1) / BLOCK).min(blocks)
}

/// The scores of 70 queries over `blocks` keys, against the formula; and what is wrong with the choice of the best 512,
/// if anything. Every third key is a copy of one before it, so that many scores are equal, and about one in 16 is 0.
/// The queries are of two slots, whose keys begin at different rows.
fn check_choice(device: &Device, blocks: usize) -> Result<(f64, Option<String>), Box<dyn Error>> {
    let (t, k, before) = (70, 512, 11);
    let mut random = Random(blocks as u64);
    let mut keys: Vec<f32> = (0..(before + blocks) * INDEX_HEAD).map(|_| random.signed()).collect();
    for key in (3..before + blocks).step_by(3) {
        let from = key / 2 * INDEX_HEAD;
        keys.copy_within(from..from + INDEX_HEAD, key * INDEX_HEAD);
    }
    let cache = halves(&keys);
    let q: Vec<f32> = (0..t * INDEX_HEADS * INDEX_HEAD).map(|_| random.signed()).collect();
    // A few that see no block or fewer than k, some at the edge of a block, and the others nearly all.
    let positions: Vec<f32> = (0..t)
        .map(|at| match at {
            0 => 2.0,
            1 => 3.0,
            2 => (4 * k - 2) as f32,
            3 => (4 * k - 1) as f32,
            4 => (4 * k + 2) as f32,
            _ => (4 * blocks + 20 - 9 * at) as f32,
        })
        .collect();
    // The queries after the first group are of another slot.
    let first: Vec<u32> = (0..t)
        .map(|at| if at < abi::block_scores::NQ as usize { before } else { 4 } as u32)
        .collect();
    let queries = Queries {
        q: &q,
        positions: &positions,
        first: &first,
        blocks,
    };
    let grouped = scores(device, &queries, &cache, true)?;
    let alone = scores(device, &queries, &cache, false)?;
    let mut problem = None;
    if grouped.iter().zip(&alone).any(|(a, b)| a.to_bits() != b.to_bits()) {
        problem = Some("a query has other scores in a group than alone".to_owned());
    }
    let q = halves(&q);
    let mut worst = 0.0_f64;
    let sel = best(device, &grouped, &positions, k, Fault::None)?;
    for (at, (row, sel)) in grouped.chunks_exact(blocks).zip(sel.chunks_exact(k)).enumerate() {
        let seen = seen(positions[at], blocks);
        for (block, &found) in row.iter().enumerate() {
            if block >= seen {
                if found != f32::NEG_INFINITY {
                    problem = Some(format!(
                        "query {at} has the score {found} for block {block}, which it does not see"
                    ));
                }
                continue;
            }
            let key = &cache[(first[at] as usize + block) * INDEX_HEAD..][..INDEX_HEAD];
            let (mut expected, mut size) = (0.0, 0.0);
            for head in q[at * INDEX_HEADS * INDEX_HEAD..][..INDEX_HEADS * INDEX_HEAD]
                .as_chunks::<INDEX_HEAD>()
                .0
            {
                let products = head.iter().zip(key).map(|(q, k)| q.to_f64() * k.to_f64());
                expected += products.clone().sum::<f64>().max(0.0);
                size += products.map(f64::abs).sum::<f64>();
            }
            worst = worst.max(most([(f64::from(found) - expected).abs() / size]));
        }
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        if seen < k {
            // All that it sees in the order of their scores, and then the others.
            order[seen..].sort_unstable();
        }
        if sel.iter().zip(order).any(|(&found, expected)| found != expected as i32) {
            problem = Some(format!("query {at} has a wrong choice"));
        }
    }
    Ok((worst, problem))
}

/// What the attention takes: q `[tokens][HEADS][HEAD]` and its gate at the strides `gate_strides`, the caches of rows
/// of 512, and for each token as many cells and masks.
struct Attention<'a> {
    q: &'a [f32],
    gate: &'a [f32],
    gate_strides: [usize; 2],
    k: &'a [f16],
    v: &'a [f16],
    cells: &'a [i32],
    mask: &'a [f32],
}

/// The attention of some tokens.
fn attend(device: &Device, form: Form, of: &Attention<'_>) -> Result<Vec<f32>, Box<dyn Error>> {
    let tokens = of.q.len() / (HEADS * HEAD);
    let rows = of.k.len() / ROW;
    let real = of
        .cells
        .iter()
        .zip(of.mask)
        .filter(|(_, mask)| **mask != f32::NEG_INFINITY);
    assert!(real.map(|(&cell, _)| cell).all(|cell| (0..rows as i32).contains(&cell)) && of.v.len() == of.k.len());
    let (q, gate) = (device.buffer(of.q)?, device.buffer(of.gate)?);
    let (k, v) = (device.buffer(of.k)?, device.buffer(of.v)?);
    let (cells, mask) = (device.buffer(of.cells)?, device.buffer(of.mask)?);
    let out = floats(device, of.q.len())?;
    let n_sel = (of.cells.len() / tokens) as u32;
    let [s_head, s_row] = of.gate_strides.map(|stride| stride as u32);
    if form == Form::Split {
        let pieces = n_sel.div_ceil(PIECE as u32);
        let part = floats(device, tokens * pieces as usize * abi::sparse_attn_kv_part::PART)?;
        let args = sparse_attn_kv_part::Args {
            q: In(q.as_ptr()),
            k: In(k.as_ptr().cast()),
            v: In(v.as_ptr().cast()),
            cells: In(cells.as_ptr()),
            mask: In(mask.as_ptr()),
            part: Out(part.as_ptr().cast()),
            n_sel,
            pieces,
        };
        let (threads, lds) = (abi::sparse_attn_kv_part::BLOCK, abi::sparse_attn_kv_part::LDS_BYTES);
        let id = KernelId::sparse_attn_kv_part;
        // SAFETY: the buffers have these sizes, and each cell that is not masked is a row of both caches.
        unsafe { device.run::<sparse_attn_kv_part::K>(id, &args, launch([pieces, tokens as u32, 1], threads, lds)) }?;
        part.read(id)?;
        let args = sparse_attn_kv_fold::Args {
            part: In(part.as_ptr().cast()),
            gate: In(gate.as_ptr()),
            out: Out(out.as_ptr().cast()),
            pieces,
            s_head,
            s_row,
        };
        let (threads, lds) = (abi::sparse_attn_kv_fold::BLOCK, abi::sparse_attn_kv_fold::LDS_BYTES);
        let blocks = [HEADS as u32, tokens as u32, 1];
        let id = KernelId::sparse_attn_kv_fold;
        // SAFETY: as above, and the launch before wrote every part.
        unsafe { device.run::<sparse_attn_kv_fold::K>(id, &args, launch(blocks, threads, lds)) }?;
        return read(&out, id);
    }
    let id = KernelId::sparse_attn_kv;
    let args = sparse_attn_kv::Args {
        q: In(q.as_ptr()),
        gate: In(gate.as_ptr()),
        k: In(k.as_ptr().cast()),
        v: In(v.as_ptr().cast()),
        cells: In(cells.as_ptr()),
        mask: In(mask.as_ptr()),
        out: Out(out.as_ptr().cast()),
        n_sel,
        s_head,
        s_row,
    };
    let launch = launch(
        [tokens as u32, 1, 1],
        abi::sparse_attn_kv::BLOCK,
        abi::sparse_attn_kv::LDS_BYTES,
    );
    // SAFETY: the buffers have these sizes, and each cell that is not masked is a row of both caches.
    unsafe { device.run::<sparse_attn_kv::K>(id, &args, launch) }?;
    read(&out, id)
}

/// Tokens over `n` cells, against the formula: scores that lie close, scores so far apart that one cell has nearly all,
/// with the best cells last, masks added to the scores, scattered masks, one cell alone, and none. Masked cells name a
/// row of NaN.
fn check_attention(device: &Device, form: Form, n: usize) -> Result<Attended, Box<dyn Error>> {
    let (tokens, rows) = (7, 2300);
    let mut random = Random(n as u64);
    let mut signed = |len: usize| -> Vec<f32> { (0..len).map(|_| random.signed()).collect() };
    let (mut q, gate) = (signed(tokens * HEADS * HEAD), signed(tokens * (HEADS * (HEAD + 9) + 5)));
    let gate: Vec<f32> = gate.iter().map(|gate| 6.0 * gate).collect();
    let (mut k, mut v) = (halves(&signed(rows * ROW)), halves(&signed(rows * ROW)));
    k[(rows - 1) * ROW..].fill(f16::NAN);
    v[(rows - 1) * ROW..].fill(f16::NAN);
    let mut cells: Vec<i32> = (0..tokens * n).map(|at| (at * 37 % (rows - 1)) as i32).collect();
    let mut mask = vec![0.0_f32; tokens * n];
    for (at, (cells, mask)) in cells.chunks_exact_mut(n).zip(mask.chunks_exact_mut(n)).enumerate() {
        let scale = [1.0, 40.0, 40.0, 3.0, 1.0, 1.0, 10.0][at];
        let of_token = &mut q[at * HEADS * HEAD..][..HEADS * HEAD];
        of_token.iter_mut().for_each(|q| *q *= scale);
        if at == 2 {
            // The first head's best cells are the last ones, so that the maximum grows until the end.
            let score = |cell: i32| -> f32 {
                let key = &k[cell as usize * ROW..][..HEAD];
                key.iter().zip(&of_token[..HEAD]).map(|(k, q)| k.to_f32() * q).sum()
            };
            cells.sort_by(|&a, &b| score(a).total_cmp(&score(b)));
        }
        let masked = |cell: usize| match at {
            3 => cell % 3 != 1 || (40..90).contains(&cell),
            4 => cell != n - 1,
            5 => true,
            6 => cell % 8 < 5,
            _ => false,
        };
        for cell in (0..n).filter(|&cell| masked(cell)) {
            (cells[cell], mask[cell]) = ((rows - 1) as i32, f32::NEG_INFINITY);
        }
        if at == 0 {
            // A mask may also be a finite number, which the score has added to it.
            mask.iter_mut()
                .enumerate()
                .for_each(|(cell, mask)| *mask = (cell % 5) as f32 - 3.0);
        }
    }
    let of = Attention {
        q: &q,
        gate: &gate,
        gate_strides: [HEAD + 9, HEADS * (HEAD + 9) + 5],
        k: &k,
        v: &v,
        cells: &cells,
        mask: &mask,
    };
    let found = attend(device, form, &of)?;
    let mut moved = 0;
    for (at, among) in found.as_chunks::<{ HEADS * HEAD }>().0.iter().enumerate() {
        let alone = attend(device, form, &of.token(at, n))?;
        let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };
        moved += usize::from(bits(among) != bits(&alone));
    }
    let (mut worst, mut empty) = (0.0_f64, "0".to_owned());
    for (place, found) in found.as_chunks::<HEAD>().0.iter().enumerate() {
        let (at, head) = (place / HEADS, place % HEADS);
        let expected = of.formula(at, head, n);
        if expected.iter().all(|&value| value == 0.0) {
            if found.iter().any(|value| value.to_bits() != 0) {
                empty = format!("token {at} has {:?}", &found[..2]);
            }
            continue;
        }
        let found: Vec<f64> = found.iter().map(|&value| value.into()).collect();
        worst = worst.max(most([distance(&found, &expected)]));
    }
    Ok(Attended { worst, empty, moved })
}

/// A check that cannot fail shows nothing: each form must be off if one cell with much weight is another one, in the
/// first piece and in the last.
fn control_cells(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let (n, rows) = (2051, 2300);
    let mut random = Random(5);
    let mut signed = |len: usize| -> Vec<f32> { (0..len).map(|_| random.signed()).collect() };
    let (q, gate) = (signed(HEADS * HEAD), signed(HEADS * HEAD));
    let (k, v) = (halves(&signed(rows * ROW)), halves(&signed(rows * ROW)));
    let cells: Vec<i32> = (0..n as i32).collect();
    let mut outcomes = Vec::new();
    for form in [Form::Whole, Form::Split] {
        for at in [0, n - 1] {
            // Only 4 cells at each end count.
            let mask: Vec<f32> = (0..n)
                .map(|cell| {
                    if (4..n - 4).contains(&cell) {
                        f32::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
                .collect();
            let of = |cells| Attention {
                q: &q,
                gate: &gate,
                gate_strides: [HEAD, HEADS * HEAD],
                k: &k,
                v: &v,
                cells,
                mask: &mask,
            };
            let mut others = cells.clone();
            others[at] = rows as i32 - 1;
            let found = attend(device, form, &of(&others))?;
            let off = found.as_chunks::<HEAD>().0.iter().enumerate().map(|(head, found)| {
                let found: Vec<f64> = found.iter().map(|&value| value.into()).collect();
                distance(&found, &of(&cells).formula(0, head, n))
            });
            let off = most(off);
            let what = format!("control: {form} with another cell {at} must be off");
            outcomes.push((
                what,
                off > 10.0 * ATTENTION_TOLERANCE,
                format!("a head off by {off:.1e}"),
            ));
        }
    }
    Ok(outcomes)
}

/// A NaN that counts must come out of each form, and only in the heads that read it: one in a query, where the head has
/// no largest score, and one in the key of a cell, in a piece of its own and among others.
fn check_nan(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let (n, rows, head) = (2051, 2300, 11);
    let mut random = Random(6);
    let mut signed = |len: usize| -> Vec<f32> { (0..len).map(|_| random.signed()).collect() };
    let (q, gate) = (signed(HEADS * HEAD), signed(HEADS * HEAD));
    let (k, v) = (halves(&signed(rows * ROW)), halves(&signed(rows * ROW)));
    let cells: Vec<i32> = (0..n as i32).collect();
    let none = vec![0.0; n];
    // Of the last piece only one cell counts.
    let alone: Vec<f32> = (0..n)
        .map(|cell| {
            if (n / PIECE * PIECE..n - 1).contains(&cell) {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    let mut outcomes = Vec::new();
    for form in [Form::Whole, Form::Split] {
        for (what, cell, mask) in [
            ("a query", None, &none),
            ("the key of cell 300", Some(300), &none),
            ("the key of the only cell of a piece", Some(n - 1), &alone),
        ] {
            let (mut q, mut k) = (q.clone(), k.clone());
            match cell {
                None => q[head * HEAD + 5] = f32::NAN,
                Some(cell) => k[cell * ROW + head / (HEADS / KEY_HEADS) * HEAD + 5] = f16::NAN,
            }
            let of = Attention {
                q: &q,
                gate: &gate,
                gate_strides: [HEAD, HEADS * HEAD],
                k: &k,
                v: &v,
                cells: &cells,
                mask,
            };
            let found = attend(device, form, &of)?;
            let reads = |at: usize| match cell {
                None => at == head,
                Some(_) => at / (HEADS / KEY_HEADS) == head / (HEADS / KEY_HEADS),
            };
            let heads = found.as_chunks::<HEAD>().0.iter().enumerate();
            let wrong = heads.filter(|(at, found)| found.iter().any(|value| value.is_nan() != reads(*at)));
            let wrong = wrong.count();
            let what = format!("{form} with a NaN in {what}");
            outcomes.push((what, wrong == 0, format!("{wrong} heads are wrong")));
        }
    }
    Ok(outcomes)
}

/// How an attention compares with its formula.
struct Attended {
    /// The distance of the furthest head.
    worst: f64,
    /// What the token without a cell has.
    empty: String,
    /// The tokens that have other bits alone than among the others.
    moved: usize,
}

impl Attention<'_> {
    /// The token `at` alone, of `n` cells.
    fn token(&self, at: usize, n: usize) -> Attention<'_> {
        Attention {
            q: &self.q[at * HEADS * HEAD..][..HEADS * HEAD],
            gate: &self.gate[at * self.gate_strides[1]..],
            cells: &self.cells[at * n..][..n],
            mask: &self.mask[at * n..][..n],
            ..*self
        }
    }

    /// The output of the token `at` in the head `head`, in f64, over its `n` cells.
    fn formula(&self, at: usize, head: usize, n: usize) -> Vec<f64> {
        let q = &self.q[(at * HEADS + head) * HEAD..][..HEAD];
        let of_key = head / (HEADS / KEY_HEADS) * HEAD;
        let (cells, mask) = (&self.cells[at * n..][..n], &self.mask[at * n..][..n]);
        let real: Vec<(usize, f32)> = cells
            .iter()
            .zip(mask)
            .filter(|(_, mask)| **mask != f32::NEG_INFINITY)
            .map(|(&cell, &mask)| (cell as usize * ROW + of_key, mask))
            .collect();
        let score = |&(row, mask): &(usize, f32)| -> f64 {
            let products = self.k[row..row + HEAD]
                .iter()
                .zip(q)
                .map(|(k, &q)| k.to_f64() * f64::from(q));
            products.sum::<f64>() / (HEAD as f64).sqrt() + f64::from(mask)
        };
        let scores: Vec<f64> = real.iter().map(score).collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass: f64 = scores.iter().map(|score| (score - max).exp()).sum();
        let gate = &self.gate[at * self.gate_strides[1] + head * self.gate_strides[0]..][..HEAD];
        let mut sums = vec![0.0; HEAD];
        for (&(row, _), score) in real.iter().zip(&scores) {
            let weight = (score - max).exp() / mass;
            for (sum, v) in sums.iter_mut().zip(&self.v[row..row + HEAD]) {
                *sum += weight * v.to_f64();
            }
        }
        sums.iter()
            .zip(gate)
            .map(|(sum, &gate)| sum / (1.0 + f64::from(-gate).exp()))
            .collect()
    }
}

/// A layer with random parameters.
struct Layer {
    weights: SparseAttentionWeights,
    indexer: IndexerWeights,
    /// The tokens in the blocks that a token may choose.
    budget: usize,
    /// How many different blocks the hidden state has, if they repeat.
    contents: Option<usize>,
}

/// How a run on the GPU compares with the reference.
struct Comparison {
    tokens: usize,
    /// The largest distance of a row from the reference with the blocks that the GPU chose.
    worst: f64,
    /// The tokens whose cells are the reference's, in its order.
    same: usize,
    /// The tokens with other blocks than the reference's.
    others: usize,
    /// The largest distance of such a block's score from the edge of the choice, relative to the largest score.
    edge: f64,
    /// The tokens that see more blocks than they may choose.
    chose: usize,
    /// Those among them for which a block that they chose has the same score as one that they did not.
    tied: usize,
}

impl Comparison {
    /// Whether the run is the reference's: with `equal` blocks each token must have its cells in its order.
    fn right(&self, equal: bool) -> bool {
        let choices = if equal {
            self.same == self.tokens && self.tied > 20
        } else {
            self.edge <= EDGE
        };
        self.worst <= LAYER_TOLERANCE && choices && self.chose > 20
    }

    /// Whether the run shows the fault `fault`.
    fn wrong(&self, fault: Fault) -> bool {
        match fault {
            Fault::None => false,
            Fault::Start => self.edge > 10.0 * EDGE,
            Fault::Ties => self.same < self.tokens - 20,
            Fault::Ends => self.edge.is_infinite(),
            Fault::Gate => self.worst > 10.0 * LAYER_TOLERANCE,
        }
    }
}

impl Display for Comparison {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let Self {
            tokens,
            worst,
            same,
            others,
            edge,
            chose,
            tied,
        } = self;
        write!(
            f,
            "a row off by {worst:.1e} at most; of {tokens} tokens {chose} had a choice, {tied} of them with a tie at \
             its edge, {same} have the reference's cells in its order, {others} other blocks, {edge:.1e} from the edge"
        )
    }
}

/// The cells that each token attends to.
type Cells = Vec<Vec<usize>>;

/// What the GPU has after some chunks.
struct Caches {
    k: Vec<f16>,
    v: Vec<f16>,
    raw: Vec<f16>,
    blocks: Vec<f16>,
}

impl Layer {
    /// A layer whose hidden state has `hidden` values. With `contents`, the keys of the indexer have nothing where they
    /// turn: then blocks of the same tokens have the same key, wherever they are.
    fn random(hidden: usize, contents: Option<usize>) -> Self {
        let mut random = Random(hidden as u64);
        // Products with rows of `activations` have a mean square of 1.
        let scale = 3.0 / (hidden as f32).sqrt();
        let mut matrix = |rows| Array2::from_shape_simple_fn((rows, hidden), || scale * random.signed());
        let (q, k, v) = (matrix(2 * HEADS * HEAD), matrix(ROW), matrix(ROW));
        let o = matrix(HEADS * HEAD).reversed_axes().as_standard_layout().into_owned();
        let mut qk = matrix((INDEX_HEADS + 1) * INDEX_HEAD);
        if contents.is_some() {
            let key = INDEX_HEADS * INDEX_HEAD;
            qk.slice_mut(s![key..key + 2 * PAIRS, ..]).fill(0.0);
        }
        let mut norm = |len| Array1::from_shape_simple_fn(len, || 0.5 * random.signed());
        let weights = SparseAttentionWeights {
            q,
            k,
            v,
            o,
            q_norm: norm(HEAD),
            k_norm: norm(HEAD),
        };
        let indexer = IndexerWeights {
            qk,
            q_norm: norm(INDEX_HEAD),
            k_norm: norm(INDEX_HEAD),
        };
        Self {
            weights,
            indexer,
            budget: 64,
            contents,
        }
    }

    /// `rows` rows of the hidden state.
    fn activations(&self, rows: usize) -> Array2<f32> {
        let mut random = Random(rows as u64);
        let hidden = self.weights.q.ncols();
        let mut x = Array2::from_shape_simple_fn((rows, hidden), || random.signed());
        if let Some(contents) = self.contents {
            for row in contents * BLOCK..rows {
                // The blocks repeat, in another order each time.
                let (block, round) = (row / BLOCK % contents, row / BLOCK / contents);
                let from = (block * (round % 2 + 1) + round) % contents * BLOCK + row % BLOCK;
                let values = x.row(from).to_owned();
                x.row_mut(row).assign(&values);
            }
        }
        x
    }

    /// Runs the tokens of `x` in chunks of the sizes `chunks`, and compares each with the reference.
    fn compare(
        &self,
        device: &Device,
        x: &Array2<f32>,
        chunks: &[usize],
        fault: Fault,
    ) -> Result<Comparison, Box<dyn Error>> {
        let tokens = x.nrows();
        let room = (tokens.div_ceil(BLOCK) + 3).max(self.budget / BLOCK);
        let mut caches = Caches {
            k: vec![f16::NAN; room * BLOCK * ROW],
            v: vec![f16::NAN; room * BLOCK * ROW],
            raw: vec![f16::NAN; room * BLOCK * INDEX_HEAD],
            blocks: vec![f16::NAN; room * INDEX_HEAD],
        };
        let (mut output, mut chosen, mut start) = (Vec::new(), Vec::new(), 0);
        for &chunk in chunks {
            let (y, cells) = self.chunk(device, x, start..start + chunk, &mut caches, fault)?;
            output.extend(y);
            chosen.extend(cells);
            start += chunk;
        }
        assert_eq!(start, tokens);
        let gated = Array2::from_shape_vec((tokens, HEADS * HEAD), output)?;
        let found = gated.dot(&self.weights.o.t());
        self.held(x, &found, &Selection { tokens: chosen })
    }

    /// The reference's indexer and attention with the layer's parameters.
    fn reference(&self) -> Result<(Indexer, SparseAttention), Box<dyn Error>> {
        let rope = Rope::new(PAIRS, BASE);
        let config = IndexerConfig {
            block: BLOCK,
            budget: self.budget,
            norm_eps: NORM_EPS,
        };
        let indexer = Indexer::new(self.indexer.clone(), config, rope.clone())?;
        Ok((indexer, SparseAttention::new(self.weights.clone(), NORM_EPS, rope)?))
    }

    /// How the output `found` for the tokens of `x`, made with the cells `chosen`, compares with the reference.
    fn held(&self, x: &Array2<f32>, found: &Array2<f32>, chosen: &Selection) -> Result<Comparison, Box<dyn Error>> {
        let (indexer, attention) = self.reference()?;
        let expected = indexer.select(x.view());
        let output = attention.forward(x.view(), chosen);
        let scores = self.scores(x.view(), &Rope::new(PAIRS, BASE));
        let mut of = Comparison {
            tokens: x.nrows(),
            worst: furthest(found, &output),
            same: 0,
            others: 0,
            edge: 0.0,
            chose: 0,
            tied: 0,
        };
        for (token, (found, expected)) in chosen.tokens.iter().zip(&expected.tokens).enumerate() {
            of.same += usize::from(found == expected);
            let (row, may) = (scores.row(token), self.budget / BLOCK);
            let seen = (token + 1) / BLOCK;
            if seen <= may {
                // There is no choice: other cells than the reference's are wrong, whatever their scores are.
                let sorted = |cells: &[usize]| {
                    let mut cells = cells.to_vec();
                    cells.sort_unstable();
                    cells
                };
                if sorted(found) != sorted(expected) {
                    of.edge = f64::INFINITY;
                }
                continue;
            }
            of.chose += 1;
            let blocks = |cells: &[usize]| -> Vec<bool> {
                let mut has = vec![false; seen];
                let whole = cells.iter().filter(|cell| **cell < seen * BLOCK);
                whole.for_each(|cell| has[cell / BLOCK] = true);
                has
            };
            let (found, expected) = (blocks(found), blocks(expected));
            let mut order: Vec<f64> = row.iter().take(seen).copied().collect();
            order.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
            of.tied += usize::from(order[may - 1] == order[may]);
            of.others += usize::from(found != expected);
            let far = (0..seen)
                .filter(|&block| found[block] != expected[block])
                .map(|block| (row[block] - order[may - 1]).abs() / order[0]);
            of.edge = of.edge.max(most(far));
        }
        Ok(of)
    }

    /// The score of each block for each token, by the formula, with the products and the rotation in f32.
    fn scores(&self, x: ArrayView2<'_, f32>, rope: &Rope) -> Array2<f64> {
        let projected = x.dot(&self.indexer.qk.t());
        let prepared = |values: Vec<f32>, norm: &Array1<f32>, position: usize| -> Vec<f64> {
            let mean = values.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / values.len() as f64;
            let scale = 1.0 / (mean + f64::from(NORM_EPS)).sqrt();
            let normed = values
                .iter()
                .zip(norm)
                .map(|(&value, &w)| (f64::from(value) * scale * f64::from(1.0 + w)) as f32);
            let mut normed: Vec<f32> = normed.collect();
            rope.rotate(&mut normed, position);
            normed.into_iter().map(f64::from).collect()
        };
        let key = INDEX_HEADS * INDEX_HEAD;
        let keys: Vec<Vec<f64>> = (0..x.nrows() / BLOCK)
            .map(|block| {
                let of_block = projected.slice(s![block * BLOCK..(block + 1) * BLOCK, key..]);
                let sum = of_block.fold_axis(Axis(0), 0.0_f32, |sum, key| sum + key);
                prepared(
                    sum.mapv(|sum| sum / BLOCK as f32).to_vec(),
                    &self.indexer.k_norm,
                    block * BLOCK,
                )
            })
            .collect();
        let mut scores = Array2::zeros((x.nrows(), keys.len()));
        for (token, mut row) in scores.rows_mut().into_iter().enumerate() {
            let queries: [Vec<f64>; INDEX_HEADS] = array::from_fn(|head| {
                let q = projected.slice(s![token, head * INDEX_HEAD..(head + 1) * INDEX_HEAD]);
                prepared(q.to_vec(), &self.indexer.q_norm, token)
            });
            for (score, key) in row.iter_mut().zip(&keys).take((token + 1) / BLOCK) {
                let of_head = |q: &Vec<f64>| q.iter().zip(key).map(|(q, k)| q * k).sum::<f64>().max(0.0);
                *score = queries.iter().map(of_head).sum();
            }
        }
        scores
    }

    /// The tokens `range` of `x` on the GPU, after those before them: the gated output of the heads, and for each token
    /// the cells that it attends to.
    fn chunk(
        &self,
        device: &Device,
        x: &Array2<f32>,
        range: Range<usize>,
        caches: &mut Caches,
        fault: Fault,
    ) -> Result<(Vec<f32>, Cells), Box<dyn Error>> {
        let x = x.slice_axis(Axis(0), Slice::from(range.clone()));
        let product = |matrix: &Array2<f32>| packed(&x.dot(&matrix.t()));
        let plus_one = |norm: &Array1<f32>| norm.mapv(|weight| 1.0 + weight).to_vec();
        let positions: Vec<f32> = range.clone().map(|position| position as f32).collect();
        let (weights, indexer) = (&self.weights, &self.indexer);

        let qg = product(&weights.q);
        let q = rope(
            device,
            &qg,
            &plus_one(&weights.q_norm),
            [PAIRS, HEADS],
            [2 * HEAD, 2 * HEADS * HEAD],
            &positions,
        )?;
        let k = rope(
            device,
            &product(&weights.k),
            &plus_one(&weights.k_norm),
            [PAIRS, KEY_HEADS],
            [HEAD, ROW],
            &positions,
        )?;
        caches.k[range.start * ROW..range.end * ROW].copy_from_slice(&halves(&k));
        caches.v[range.start * ROW..range.end * ROW].copy_from_slice(&halves(&product(&weights.v)));

        let (qk, width) = (product(&indexer.qk), (INDEX_HEADS + 1) * INDEX_HEAD);
        let queries = rope(
            device,
            &qk,
            &plus_one(&indexer.q_norm),
            [PAIRS, INDEX_HEADS],
            [INDEX_HEAD, width],
            &positions,
        )?;
        for (row, token) in qk.chunks_exact(width).zip(range.clone()) {
            let raw = &mut caches.raw[token * INDEX_HEAD..][..INDEX_HEAD];
            raw.copy_from_slice(&halves(&row[width - INDEX_HEAD..]));
        }
        // The blocks that end in this chunk.
        let ended = range.start / BLOCK..range.end / BLOCK;
        if !ended.is_empty() {
            let cells: Vec<i32> = (ended.start * BLOCK..ended.end * BLOCK)
                .map(|cell| cell as i32)
                .collect();
            let key = mean(device, &caches.raw, INDEX_HEAD, INDEX_HEAD, &cells)?;
            let turned = if fault == Fault::Start { BLOCK - 1 } else { 0 };
            let starts: Vec<f32> = ended.clone().map(|block| (block * BLOCK + turned) as f32).collect();
            let strides = [INDEX_HEAD; 2];
            let key = rope(device, &key, &plus_one(&indexer.k_norm), [PAIRS, 1], strides, &starts)?;
            caches.blocks[ended.start * INDEX_HEAD..ended.end * INDEX_HEAD].copy_from_slice(&halves(&key));
        }
        let (blocks, may) = (caches.blocks.len() / INDEX_HEAD, self.budget / BLOCK);
        let queries = Queries {
            q: &queries,
            positions: &positions,
            first: &vec![0; range.len()],
            blocks,
        };
        let scores = scores(device, &queries, &caches.blocks, range.len() >= 16)?;
        let sel = best(device, &scores, &positions, may, fault)?;
        let (cells, mask) = cells(device, &sel, &positions, blocks, fault)?;

        let mut gate = qg[HEAD..].to_vec();
        gate.resize(qg.len(), 0.0);
        if fault == Fault::Gate {
            gate.rotate_right(2 * HEAD);
        }
        let of = Attention {
            q: &q,
            gate: &gate,
            gate_strides: [2 * HEAD, 2 * HEADS * HEAD],
            k: &caches.k,
            v: &caches.v,
            cells: &cells,
            mask: &mask,
        };
        let form = if range.len() <= STEP { Form::Split } else { Form::Whole };
        let output = attend(device, form, &of)?;
        let n = cells.len() / range.len();
        let of_tokens = cells.chunks_exact(n).zip(mask.chunks_exact(n)).map(|(cells, mask)| {
            let real = cells.iter().zip(mask).filter(|(_, mask)| **mask == 0.0);
            real.map(|(&cell, _)| cell as usize).collect()
        });
        Ok((output, of_tokens.collect()))
    }
}

/// `sel_expand`'s cells and mask of the chosen blocks and of each token's tail, in a cache where a token's cell is its
/// position.
fn cells(
    device: &Device,
    sel: &[i32],
    positions: &[f32],
    blocks: usize,
    fault: Fault,
) -> Result<(Vec<i32>, Vec<f32>), Box<dyn Error>> {
    let t = positions.len();
    let k = sel.len() / t;
    let slots = k * BLOCK + BLOCK - 1;
    let members: Vec<i32> = (0..blocks * BLOCK).map(|cell| cell as i32).collect();
    let end = |cell: usize| {
        if fault == Fault::Ends {
            cell
        } else {
            cell / BLOCK * BLOCK + BLOCK - 1
        }
    };
    let ends: Vec<f32> = (0..blocks * BLOCK).map(|cell| end(cell) as f32).collect();
    // From the last complete block to the token; past the token, a position that it does not see.
    let tail = |position: &f32| {
        let first = (*position as i32 + 1) / BLOCK as i32 * BLOCK as i32;
        first..first + BLOCK as i32 - 1
    };
    let tails: Vec<i32> = positions.iter().flat_map(tail).collect();
    let tail_positions: Vec<f32> = tails.iter().map(|&cell| cell as f32).collect();
    let (sel, members, ends) = (device.buffer(sel)?, device.buffer(&members)?, device.buffer(&ends)?);
    let (tails, tail_positions) = (device.buffer(&tails)?, device.buffer(&tail_positions)?);
    let pos = device.buffer(positions)?;
    let run = |id: KernelId| -> Result<Vec<u32>, Box<dyn Error>> {
        let out = Guarded::new(device, &vec![MARK; t * slots], MARK)?;
        let args = sel_expand::Args {
            sel: In(sel.as_ptr()),
            pc_i: In(members.as_ptr()),
            cbase: Maybe(null()),
            pc_f: In(ends.as_ptr()),
            tail_i: In(tails.as_ptr()),
            tail_f: In(tail_positions.as_ptr()),
            pos: In(pos.as_ptr()),
            out: Out(out.as_ptr()),
            select_k: k as u32,
            kpool: BLOCK as u32,
        };
        let grid = [(slots as u32).div_ceil(abi::sel_expand::BLOCK), t as u32, 1];
        let launch = launch(grid, abi::sel_expand::BLOCK, abi::sel_expand::LDS_BYTES);
        // SAFETY: the choice names blocks that have 4 cells each, and there is a tail and a position for each token.
        unsafe { device.run::<sel_expand::K>(id, &args, launch) }?;
        out.read(id)
    };
    let cells = run(KernelId::sel_expand_cells)?
        .into_iter()
        .map(|cell| cell as i32)
        .collect();
    let mask = run(KernelId::sel_expand_mask)?
        .into_iter()
        .map(f32::from_bits)
        .collect();
    Ok((cells, mask))
}

#[cfg(test)]
mod tests {
    use inspiral_qwen4::rope::Rope;
    use inspiral_qwen4::sparse_attention::Selection;
    use ndarray::Array2;

    use super::{BASE, BLOCK, Comparison, EDGE, Fault, Layer, PAIRS, most};

    const TOKENS: usize = 200;

    /// The layer's activations, the reference's cells, and its output with them.
    fn reference(layer: &Layer) -> (Array2<f32>, Selection, Array2<f32>) {
        let x = layer.activations(TOKENS);
        let (indexer, attention) = layer.reference().unwrap();
        let chosen = indexer.select(x.view());
        let output = attention.forward(x.view(), &chosen);
        (x, chosen, output)
    }

    /// How the reference with the cells that `change` makes of its own compares with itself.
    fn with(layer: &Layer, change: impl Fn(usize, &mut Vec<usize>)) -> Comparison {
        let (x, mut chosen, _) = reference(layer);
        for (token, cells) in chosen.tokens.iter_mut().enumerate() {
            change(token, cells);
        }
        let output = layer.reference().unwrap().1.forward(x.view(), &chosen);
        layer.held(&x, &output, &chosen).unwrap()
    }

    #[test]
    fn the_reference_is_right() {
        for contents in [None, Some(9)] {
            let run = with(&Layer::random(64, contents), |_, _| ());
            assert!(run.right(contents.is_some()), "{run}");
            assert!(run.worst == 0.0 && run.same == TOKENS && run.others == 0, "{run}");
            for fault in [Fault::None, Fault::Start, Fault::Ends, Fault::Ties, Fault::Gate] {
                assert!(!run.wrong(fault), "{fault:?}: {run}");
            }
        }
    }

    #[test]
    fn a_wrong_row_is_seen() {
        let layer = Layer::random(64, None);
        let (x, chosen, output) = reference(&layer);
        for (factor, right) in [(1.001, true), (1.004, false), (f32::NAN, false)] {
            for token in [0, 77, TOKENS - 1] {
                let mut found = output.clone();
                found.row_mut(token).mapv_inplace(|value| value * factor);
                let run = layer.held(&x, &found, &chosen).unwrap();
                assert_eq!(run.right(false), right, "token {token}, factor {factor}: {run}");
            }
        }
    }

    #[test]
    fn a_wrong_choice_is_seen() {
        let (random, equal) = (Layer::random(64, None), Layer::random(64, Some(9)));
        let may = random.budget / BLOCK;

        // The last token, which has a choice, with its best block replaced by one that it did not choose.
        let run = with(&random, |token, cells| {
            let free = (0..token / BLOCK).find(|block| !cells.contains(&(block * BLOCK)));
            if let Some(free) = free.filter(|_| token == TOKENS - 1) {
                (0..BLOCK).for_each(|at| cells[at] = free * BLOCK + at);
            }
        });
        assert!(run.others == 1 && run.edge > EDGE && !run.right(false), "{run}");

        // A token that sees no more than its budget, and has one of its cells twice, or not at all.
        for twice in [true, false] {
            let run = with(&random, |token, cells| match token {
                50 if twice => cells.push(cells[0]),
                50 => drop(cells.pop()),
                _ => (),
            });
            assert!(run.edge.is_infinite() && !run.right(false), "twice: {twice}, {run}");
        }

        // Two blocks of a token in the other order: with equal blocks the order is held too.
        let swapped = |token: usize, cells: &mut Vec<usize>| {
            if token == TOKENS - 1 {
                (0..BLOCK).for_each(|at| cells.swap(at, (may - 1) * BLOCK + at));
            }
        };
        let run = with(&equal, swapped);
        assert!(run.same == TOKENS - 1 && !run.right(true), "{run}");
        assert!(with(&random, swapped).right(false));
    }

    #[test]
    fn the_scores_give_the_references_choice() {
        for contents in [None, Some(9)] {
            let layer = Layer::random(64, contents);
            let (x, chosen, _) = reference(&layer);
            let (scores, may) = (layer.scores(x.view(), &Rope::new(PAIRS, BASE)), layer.budget / BLOCK);
            for (token, cells) in chosen.tokens.iter().enumerate().skip(may * BLOCK + BLOCK - 1) {
                let row = scores.row(token);
                let of_cell = |at: usize| row[cells[at * BLOCK] / BLOCK];
                let close = 1e-6 * of_cell(0);
                assert!(
                    (1..may).all(|at| of_cell(at) <= of_cell(at - 1) + close),
                    "token {token}"
                );
                let free = (0..(token + 1) / BLOCK).filter(|block| !cells.contains(&(block * BLOCK)));
                assert!(
                    free.into_iter().all(|block| row[block] <= of_cell(may - 1) + close),
                    "token {token}"
                );
            }
        }
    }

    #[test]
    fn a_nan_is_the_largest() {
        assert_eq!(most([1.0, 3.0, 2.0]), 3.0);
        assert_eq!(most([1.0, f64::NAN, 2.0]), f64::INFINITY);
    }
}
