//! The builders of Qwen4's sparse attention and of the indexer that chooses what a token attends to. Their launches are
//! ops.rs's.
//!
//! The tokens of a sequence are cut into blocks of 4. A layer keeps four caches, each in f16 and written by
//! `copy::set_rows`: the keys and the values, and for the indexer the raw key of each token and the key of each block.
//! For the tokens of a chunk:
//!
//! 1. `rms_norm_rope` norms and rotates the queries and the keys, the indexer's queries too.
//! 2. A block's key is `rows_mean` of its tokens' raw keys, then `rms_norm_rope` at the position of its first token.
//! 3. `block_choice` scores the blocks that a token sees and takes the best, and `chosen_cells` gives their cells, with
//!    the tokens after the last complete block.
//! 4. `sparse_attn_kv` attends to those cells, or `sparse_attn_kv_split` for a step of a few tokens.
//!
//! A `Choice` and a `Chosen` are made by these builders alone. So the cells and the mask of an attention are of one
//! choice, at the positions it was made for. One thing is the caller's: that no launch writes to the positions between
//! the two, or to the mask (`Chosen::mask`).

use inspiral_kernel_abi::{block_scores, rows_mean, sparse_attn_kv, topk_radix};

use super::dsa::sel_expand;
use super::weights::same_recording;
use super::{fits, ins, product, strided};
use crate::kernels::sparse_attn_kv_part_floats;
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// The tokens of a block.
const BLOCK: i64 = rows_mean::ROWS as i64;

/// The weights of a norm with a rotation after it, checked once, where the value is made: `w` F32 `[n]`, one plus the
/// norm's weight; `rates` F32 `[pairs]`, the angle for each position, by which value i and value pairs + i turn
/// together; and the norm's epsilon.
#[derive(Clone, Copy)]
pub struct NormRope {
    w: Tn,
    rates: Tn,
    n: i64,
    eps: f32,
    of: Recording,
}

impl NormRope {
    /// Err unless the two are contiguous, n holds 2 · pairs values, pairs is above 0, and the epsilon a finite number
    /// above 0.
    pub fn new(ctx: &Rec, w: Tn, rates: Tn, eps: f32) -> Result<NormRope, String> {
        let (dw, dr) = (ctx.d(w), ctx.d(rates));
        let (n, pairs) = (dw.ne[0], dr.ne[0]);
        let is = |d: &Desc, n: i64| d.ty == Ty::F32 && d.ne == [n, 1, 1, 1] && d.contiguous() && fits::<u32>(n).is_ok();
        if !is(&dw, n) || !is(&dr, pairs) || pairs < 1 || pairs > n / 2 || !eps.is_finite() || eps <= 0.0 {
            return Err(format!("sparse::NormRope: w F32 [n] and rates F32 [pairs] contiguous, 0 < 2 pairs <= n, eps \
                                {eps} finite and above 0; got {dw:?}, {dr:?}"));
        }
        Ok(NormRope { w, rates, n, eps, of: ctx.recording() })
    }
}

/// Whether `t` is contiguous, of `ty`, and holds `n` elements above 0, in any shape.
fn holds(ctx: &Rec, t: Tn, ty: Ty, n: i64) -> bool {
    let d = ctx.d(t);
    d.ty == ty && d.contiguous() && n > 0 && product::<i64>(&d.ne) == Ok(n)
}

/// The queries or the keys of an attention: x F32 [n, heads, rows] at any strides, each vector divided by `sqrt(mean of
/// squares + eps)`, times w, and rotated at its row's position, `pos` F32 `[rows]`; y of x's shape, contiguous. Value i
/// and value pairs + i of a vector are the pair (a, b) that the angle `pos · rates[i]`, a product in f32, turns to
/// (a cos − b sin, b cos + a sin). The sine and the cosine are good to 2e-7 up to an angle of 2^20. From there the
/// error grows, to 5e-5 at 2^23 and 3e-2 at 2^25, and past that they are not the angle's.
pub fn rms_norm_rope(ctx: &Rec, x: Tn, w: &NormRope, pos: Tn) -> Result<Tn, String> {
    same_recording(ctx, w.of, "sparse::rms_norm_rope")?;
    let d = ctx.d(x);
    let ok = d.ty == Ty::F32 && d.nb[0] == 4 && d.ne[0] == w.n && d.ne[1] > 0 && d.ne[3] == 1 && strided(&d)
        && holds(ctx, pos, Ty::F32, d.ne[2]);
    if !ok {
        return Err(format!("sparse::rms_norm_rope: x F32 [{}, heads, rows] at strides of whole floats, sizes and \
                            strides a u32, and pos F32 [rows] contiguous; got {d:?}, {:?}", w.n, ctx.d(pos)));
    }
    let srcs = ins(&[x, w.w, w.rates, pos]);
    // SAFETY: the launch reads the n floats of each of x's vectors, at x's own strides, whole floats that fit, the n of
    // w, the rates, of which there are pairs, no more than n / 2, and a position for each row. It writes the n floats
    // of each vector of the output, which is contiguous and of x's shape
    unsafe { ctx.node(Lk::RmsNormRope { eps: w.eps }, Ty::F32, &d.ne, &srcs, Out::New, DstEff::Full, "rms_norm_rope") }
}

/// The raw keys of the indexer's blocks: for each 4 of `cells` I32 [4, blocks], the mean of those rows of x F16
/// [n, rows]; y F32 [n, blocks]. The rows are summed in the order of `cells`, and then divided.
///
/// # Safety
/// In every run, each of `cells` is a row of `x`: 0 <= cell < x's dim 1. The kernel does not check it.
pub unsafe fn rows_mean(ctx: &Rec, x: Tn, cells: Tn) -> Result<Tn, String> {
    let (d, dc) = (ctx.d(x), ctx.d(cells));
    let blocks = product::<i64>(&dc.ne)? / BLOCK;
    let ok = d.ty == Ty::F16 && d.nb[0] == 2 && d.ne[0] > 0 && d.ne[1] > 0 && d.ne[2..] == [1, 1] && strided(&d)
        && d.nb[1] as i128 >= 2 * d.ne[0] as i128 && fits::<u32>(d.nb[1] as i64 / 2).is_ok() && d.nb[1] % 2 == 0
        && holds(ctx, cells, Ty::I32, BLOCK * blocks) && product::<u32>(&[d.ne[0], blocks]).is_ok();
    if !ok {
        return Err(format!("sparse::rows_mean: x F16 [n, rows], its rows whole elements apart and not within one \
                            another, and cells I32 [{BLOCK}, blocks] contiguous, n · blocks a u32; got {d:?}, \
                            {dc:?}"));
    }
    ctx.node(Lk::RowsMean, Ty::F32, &[d.ne[0], blocks], &ins(&[x, cells]), Out::New, DstEff::Full, "rows_mean")
}

/// The blocks that the indexer chose for each query of a recording, by their numbers within the query's slot.
/// `block_choice` makes it, and `chosen_cells` gives the cells.
pub struct Choice {
    /// I32 [k, queries], each below `blocks`
    sel: Tn,
    /// the queries' positions
    pos: Tn,
    blocks: i64,
    of: Recording,
}

impl Choice {
    /// The blocks, I32 [k, queries], to read them: the largest score first, and of equal scores the lower number. A
    /// query that sees fewer than k blocks has all of them, and then numbers that it does not see.
    pub fn tensor(&self) -> Tn { self.sel }
}

/// The choice of the indexer: for each query the `k` blocks with the largest scores, among those that end at the
/// query's position or before it. A block's score is the sum over the 4 heads of `max(0, query · key)`. Of equal scores
/// the lower block comes first, whatever the sizes are. q F32 [128, 4, queries], `cache` F16 [128, rows] the blocks'
/// keys, `pos` F32 `[queries]` the positions within the slot, `pbase` I32 `[queries]` the cache's row of the slot's
/// first block; all contiguous, and the cache begins at a multiple of 32 B, as the kernel reads 16 values of a key at
/// once. `blocks` is the slot's number of blocks, at least k, which is at most 512.
///
/// The queries go to f16 and the sums are in f32. From 16 queries on they are scored in groups of 64, each at the
/// `pbase` of its first query, so the queries of a group must be of one slot. A query's scores are the same bits in a
/// group and alone. They lie in a scratch source of `blocks` × min(queries, 256) floats.
///
/// # Safety
/// In every run, each query's slot lies in `cache`: 0 <= `pbase` and `pbase` + `blocks` <= the cache's rows. The kernel
/// reads there and does not check it.
pub unsafe fn block_choice(ctx: &Rec, q: Tn, cache: Tn, pos: Tn, pbase: Tn, blocks: i64, k: u32)
                           -> Result<Choice, String> {
    use block_scores::{HEADS, HEAD_DIM, KEY_ALIGN, SLAB};
    let (dq, dc) = (ctx.d(q), ctx.d(cache));
    let t = dq.ne[2];
    let ok = dq.ty == Ty::F32 && dq.ne == [HEAD_DIM as i64, HEADS as i64, t, 1] && dq.contiguous()
        && dc.ty == Ty::F16 && dc.ne == [HEAD_DIM as i64, dc.ne[1], 1, 1] && dc.contiguous()
        && ctx.begins_at(cache, KEY_ALIGN) && holds(ctx, pos, Ty::F32, t) && holds(ctx, pbase, Ty::I32, t)
        && fits::<u32>(t).is_ok() && (1..=topk_radix::KEEP).contains(&k) && i64::from(k) <= blocks
        && blocks <= dc.ne[1];
    if !ok {
        return Err(format!("sparse::block_choice: q F32 [{HEAD_DIM}, {HEADS}, t], cache F16 [{HEAD_DIM}, rows] from a \
                            multiple of {KEY_ALIGN} B on, pos F32 [t] and pbase I32 [t], contiguous, for the best {k} \
                            (1 to {}) of {blocks} blocks; got {dq:?}, {dc:?}, {:?}, {:?}", topk_radix::KEEP,
                           ctx.d(pos), ctx.d(pbase)));
    }
    let plane = ctx.leaf(Ty::F32, &[product(&[blocks, t.min(i64::from(SLAB))])?])?;
    let lk = Lk::BlockChoice { k, blocks: fits(blocks)?, grouped: t >= 16 };
    let src = [(q, Eff::In), (cache, Eff::In), (pos, Eff::In), (plane, Eff::Scratch), (pbase, Eff::In)];
    let sel = ctx.node(lk, Ty::I32, &[i64::from(k), t], &src, Out::New, DstEff::Full, "block_choice")?;
    Ok(Choice { sel, pos, blocks, of: ctx.recording() })
}

/// The cells that each query attends to, of a recording, and the mask that leaves out those it does not see.
/// `chosen_cells` makes it.
pub struct Chosen {
    /// I32 [n, queries]
    cells: Tn,
    /// F32 [n, queries], 0 or −inf
    mask: Tn,
    n: i64,
    queries: i64,
    of: Recording,
}

impl Chosen {
    /// The cells, I32 [n, queries], to read them.
    pub fn cells(&self) -> Tn { self.cells }

    /// The mask, F32 [n, queries], to read it: −inf for a cell that the query does not attend to, 0 for the others.
    pub fn mask(&self) -> Tn { self.mask }
}

/// The cells of the chosen blocks and after them each query's tail, the tokens from its last complete block to itself.
/// `cells` I32 [4, blocks] has the cells of each block of the choice's slot, or of more blocks than that; `base` F32
/// `[queries]`, if given, is added to a block's cells. `tail` I32 [3, queries] has the cells of the tail and `tail_pos`
/// F32 [3, queries] their positions. A query attends to a cell whose position is at most its own, so a tail of fewer
/// than 3 has positions past the query's in the other places. All are contiguous.
///
/// `ends` F32 [4, blocks] is the position of the block's last token, for each of its 4 cells alike. At their own
/// positions a block that is not complete for a query would give it some of its tokens twice, as they are its tail:
/// nothing here can see that, and the attention would be wrong.
pub fn chosen_cells(ctx: &Rec, choice: &Choice, cells: Tn, ends: Tn, base: Option<Tn>, tail: Tn, tail_pos: Tn)
                    -> Result<Chosen, String> {
    let what = "sparse::chosen_cells";
    same_recording(ctx, choice.of, what)?;
    let queries = ctx.d(choice.sel).ne[1];
    let held = product::<i64>(&ctx.d(cells).ne)?;
    let ok = held % BLOCK == 0 && held / BLOCK >= choice.blocks && holds(ctx, cells, Ty::I32, held)
        && holds(ctx, ends, Ty::F32, held) && base.is_none_or(|b| holds(ctx, b, Ty::F32, queries))
        && holds(ctx, tail, Ty::I32, (BLOCK - 1) * queries) && holds(ctx, tail_pos, Ty::F32, (BLOCK - 1) * queries);
    if !ok {
        return Err(format!("{what}: cells I32 and ends F32 [{BLOCK}, {} blocks or more], base F32 [{queries}], tail \
                            I32 and tail_pos F32 [{}, {queries}], contiguous; got {:?}", choice.blocks, BLOCK - 1,
                           [Some(cells), Some(ends), base, Some(tail), Some(tail_pos)].map(|t| t.map(|t| ctx.d(t)))));
    }
    let expand = |mode| {
        // SAFETY: each of the choice's numbers is below its `blocks`, as its launch takes them among so many, and
        // `cells` and `ends` hold the 4 cells of at least as many; the other sources have a value, or 3, for each query
        unsafe { sel_expand(ctx, mode, choice.sel, cells, base, ends, tail, tail_pos, choice.pos, BLOCK) }
    };
    let (cells, mask) = (expand(0)?, expand(1)?);
    Ok(Chosen { cells, mask, n: ctx.d(cells).ne[0], queries, of: ctx.recording() })
}

/// Qwen4's attention over the chosen cells: q F32 [256, 16, queries] contiguous; `gate` F32 of q's shape at any
/// strides, the output gate before its sigmoid; k and v the caches, F16 [512, rows] contiguous, 2 heads of 256 in a
/// row, of which query head h takes head h / 8. y F32 [256, 16, queries]: `sigmoid(gate) · Σ p · v` with p the softmax
/// over the query's cells of `q · k / 16`. A query that attends to no cell gets 0.
///
/// # Safety
/// In every run, each of the cells of `chosen` whose mask is not −inf is a row of `k` and `v`: 0 <= cell < their dim 1.
/// The kernel reads there and does not check it; it does not read a cell whose mask is −inf.
pub unsafe fn sparse_attn_kv(ctx: &Rec, q: Tn, gate: Tn, k: Tn, v: Tn, chosen: &Chosen) -> Result<Tn, String> {
    let ne = attends(ctx, [q, gate, k, v], chosen, "sparse::sparse_attn_kv")?;
    ctx.node(Lk::SparseAttnKv, Ty::F32, &ne, &ins(&[q, gate, k, v, chosen.cells, chosen.mask]), Out::New, DstEff::Full,
             "sparse_attn_kv")
}

/// `sparse_attn_kv` for a few tokens, with the same arguments and the same shape out: a token's cells are split over
/// several blocks, where the other's one block a token leaves most of the GPU idle, and a second launch puts the pieces
/// together. At 2,051 cells it is the faster one for up to 8 tokens, four times so for one, and the slower one for 16.
///
/// A token has the same bits alone and beside others. They hang on the kernels' cut of the cells
/// (`abi::sparse_attn_kv_part::PIECE` and `abi::sparse_attn_kv_fold::STEP`), and are not `sparse_attn_kv`'s. It takes
/// 165 KB of scratch a token at 2,051 cells.
///
/// # Safety
/// In every run, each of the cells of `chosen` whose mask is not −inf is a row of `k` and `v`: 0 <= cell < their dim 1.
/// The kernel reads there and does not check it; it does not read a cell whose mask is −inf.
pub unsafe fn sparse_attn_kv_split(ctx: &Rec, q: Tn, gate: Tn, k: Tn, v: Tn, chosen: &Chosen) -> Result<Tn, String> {
    let ne = attends(ctx, [q, gate, k, v], chosen, "sparse::sparse_attn_kv_split")?;
    let floats = sparse_attn_kv_part_floats(fits(chosen.n)?, fits(chosen.queries)?);
    let part = ctx.leaf(Ty::F32, &[floats as i64])?;
    let src = [(q, Eff::In), (gate, Eff::In), (k, Eff::In), (v, Eff::In), (chosen.cells, Eff::In),
               (chosen.mask, Eff::In), (part, Eff::Scratch)];
    ctx.node(Lk::SparseAttnKvSplit, Ty::F32, &ne, &src, Out::New, DstEff::Full, "sparse_attn_kv_split")
}

/// The shape of q and of the result for an attention over `chosen`, if its q, gate, k and v have the shapes that
/// `sparse_attn_kv` says.
fn attends(ctx: &Rec, [q, gate, k, v]: [Tn; 4], chosen: &Chosen, what: &str) -> Result<[i64; 4], String> {
    use sparse_attn_kv::{HEADS, HEAD_DIM, KEY_HEADS};
    same_recording(ctx, chosen.of, what)?;
    let [dq, dg, dk, dv] = [q, gate, k, v].map(|t| ctx.d(t));
    let ne = [HEAD_DIM as i64, HEADS as i64, chosen.queries, 1];
    let row = (KEY_HEADS * HEAD_DIM) as i64;
    let ok = dq.ty == Ty::F32 && dq.ne == ne && dq.contiguous() && dg.ty == Ty::F32 && dg.ne == ne && dg.nb[0] == 4
        && strided(&dg) && dk.ty == Ty::F16 && dk.ne == [row, dk.ne[1], 1, 1] && dk.ne[1] > 0 && dk.contiguous()
        && dv.ty == Ty::F16 && dv.ne == dk.ne && dv.contiguous();
    if !ok {
        return Err(format!("{what}: q F32 {ne:?} contiguous, gate the same at strides of whole floats, k and v F16 \
                            [{row}, rows] contiguous, for {} cells a query; got {dq:?}, {dg:?}, {dk:?}, {dv:?}",
                           chosen.n));
    }
    Ok(ne)
}
