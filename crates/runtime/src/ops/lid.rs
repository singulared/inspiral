//! The lid builders: the DSA lightning indexer's key pooling and its selection, exact (`lid`) and on the tensor cores
//! (`lid_wmma`). Their launches are ops.rs's.

use super::{fits, ins, LidParams};
use crate::kernels::indexer_splits;
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Out, Rec, Tn};
use crate::tensor::Ty;

/// The DSA indexer's key pooling as one Rust kernel, bit for bit with ggml's get_rows, add, soft_max, mul and sum_rows
/// (`kernels::indexer_pool`): key and gate the F16 caches (as `set_rows` returns them, so this runs after this chunk's
/// writes), ape F32 [hd, KP] (any shape of that many), cells I32 [KP · pools]; y F32 [hd, pools].
///
/// # Safety
/// In every run, each of `cells` is a row of both caches: 0 <= cell < dim 1 of `key`, and of `gate`, whose rows the
/// builder does not hold to `key`'s. The kernel does not check it.
pub unsafe fn indexer_pool(ctx: &Rec, key: Tn, gate: Tn, ape: Tn, cells: Tn) -> Result<Tn, String> {
    use inspiral_kernel_abi::indexer_pool::KP;
    let (dkey, dape, dcells) = (ctx.d(key), ctx.d(ape), ctx.d(cells));
    let hd = dkey.ne[0];
    let cache = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F16 && t.ne[0] == hd && t.nb[0] == 2 && t.nb[1] == dkey.nb[1] };
    let ok = cache(key) && cache(gate) && dkey.nb[1] % 2 == 0 && dape.ty == Ty::F32 && dape.contiguous()
        && dape.nelements() == hd * KP as i64 && dcells.ty == Ty::I32 && dcells.contiguous()
        && dcells.nelements() % KP as i64 == 0;
    if !ok {
        return Err(format!("lid::indexer_pool: key and gate F16 caches of rows of {hd}, whole elements apart, ape F32 \
                            [{hd}, {KP}], cells I32 [{KP} x pools]"));
    }
    let pools = dcells.nelements() / KP as i64;
    ctx.node(Lk::IndexerPool, Ty::F32, &[hd, pools, 1, 1], &ins(&[key, gate, ape, cells]), Out::New, DstEff::Full,
             "indexer_pool")
}

/// Whether a model's indexer has the shape the Rust kernels are built for: `lid` refuses any other.
pub fn lid_fits(n_head: Option<u64>, head_dim: Option<u64>) -> bool {
    use inspiral_kernel_abi::lid_select::{HEADS, HEAD_DIM};
    n_head == Some(HEADS as u64) && head_dim == Some(HEAD_DIM as u64)
}

/// The lightning indexer's selection in Rust: `sel` I32 [k, t] of ggml's chain (cast the mask, LIGHTNING_INDEXER,
/// argsort_top_k, cont), from what the model holds — q_idx F32 [128 · 32, t], the head weights F32 [32, t], the pool
/// cache F16 [128, p] past this chunk's writes, the queries' positions F32 [1, t]. A graph of 16 queries or more (a
/// prefill chunk) runs the fused kernel (`kernels::lid_select`), split for occupancy when the queries are few; fewer (a
/// decode plan) the score plane and the radix select (`kernels::lid_decode`). The plane, or the splits' candidates,
/// live in a scratch src its plan places. `p_slot` is the slot's pool count, the node's only width: the grid, the
/// plane's rows, the top-k and the scratch all take it, never the cache tensor's length, which over a pool of N slots
/// is N times wider. `pbase` I32 `[t]` is each query's first pool row in `cache`; the decode path's score kernel reads
/// it, the prefill kernel (16 queries or more) has none and must be given a view that starts at its slot.
///
/// # Safety
/// In every run of a graph of fewer than 16 queries, each query's slot lies in `cache`: 0 <= `pbase` and
/// `pbase` + `p_slot` <= p, the cache's rows. The kernel reads there and does not check it.
pub unsafe fn lid(ctx: &Rec, q: Tn, w: Tn, cache: Tn, pos: Tn, pbase: Tn, p_slot: i64, k: u32, layer: u32)
                  -> Result<Tn, String> {
    use inspiral_kernel_abi::lid_select::{HEADS, HEAD_DIM};
    let (dq, dw, dcache, dpos, dpbase) = (ctx.d(q), ctx.d(w), ctx.d(cache), ctx.d(pos), ctx.d(pbase));
    let t = dq.ne[1];
    if p_slot < 1 || p_slot > dcache.ne[1] || (k as i64) > p_slot {
        return Err(format!("lid::lid: width {p_slot} pools against a cache view of {}, top {k}", dcache.ne[1]));
    }
    if dpbase.ty != Ty::I32 || dpbase.nelements() != t || !dpbase.contiguous() {
        return Err("lid::lid: pbase I32 [t], contiguous".into());
    }
    let p = p_slot;
    let ok = dq.ty == Ty::F32 && dw.ty == Ty::F32 && dcache.ty == Ty::F16
        && dpos.ty == Ty::F32
        && dq.ne[0] == (HEADS * HEAD_DIM) as i64 && dw.ne[0] == HEADS as i64 && dw.ne[1] == t
        && dcache.ne[0] == HEAD_DIM as i64 && dpos.nelements() == t
        && [q, w, cache, pos].iter().all(|&x| ctx.d(x).contiguous());
    if !ok { return Err("lid::lid: q F32 [4096, t], w F32 [32, t], cache F16 [128, p], pos F32 [t], all contiguous".into()); }
    let decode = t < 16;
    let splits = if decode { 1 } else { indexer_splits(p, t) };
    // scratch: the decode plane f32 [p, t], or the splits' candidate ranks (u64, as pairs of I32)
    let scratch = if decode {
        ctx.leaf(Ty::F32, &[p * t])?
    } else {
        ctx.leaf(Ty::I32, &[if splits > 1 { 2 * t * splits as i64 * k as i64 } else { 1 }])?
    };
    let lk = Lk::Lid(LidParams { k, splits, layer, decode, p_slot: fits(p)? });
    let src = [(q, Eff::In), (cache, Eff::In), (w, Eff::In), (pos, Eff::In), (scratch, Eff::Scratch), (pbase, Eff::In)];
    ctx.node(lk, Ty::I32, &[k as i64, t], &src, Out::New, DstEff::Full, "lid")
}

/// The indexer on the tensor cores, the inexact form of `lid`: the same inputs and selection, the score plane by the
/// tensor-core kernel (`kernels::lid_wmma_plane`) for 256-query slabs, each slab's rows then through the decode path's
/// select. The plane is a scratch src of p × min(t, SLAB) f32. With 16 queries or more the kernel scores them in groups
/// of `lid_wmma::NQ` and takes the first one's `pbase` for all of a group, so those must be of one slot.
///
/// # Safety
/// In every run, with any number of queries, each query's slot lies in `cache`: 0 <= `pbase` and
/// `pbase` + `p_slot` <= p, the cache's rows. The kernel reads there and does not check it.
pub unsafe fn lid_wmma(ctx: &Rec, q: Tn, w: Tn, cache: Tn, pos: Tn, pbase: Tn, p_slot: i64, k: u32, layer: u32)
                       -> Result<Tn, String> {
    use inspiral_kernel_abi::lid_wmma::{HEADS, HEAD_DIM, SLAB};
    let (dq, dw, dcache, dpos, dpbase) = (ctx.d(q), ctx.d(w), ctx.d(cache), ctx.d(pos), ctx.d(pbase));
    let t = dq.ne[1];
    let ok = p_slot >= 1 && p_slot <= dcache.ne[1] && (k as i64) <= p_slot
        && dpbase.ty == Ty::I32 && dpbase.nelements() == t && dpbase.contiguous()
        && dq.ty == Ty::F32 && dw.ty == Ty::F32 && dcache.ty == Ty::F16
        && dpos.ty == Ty::F32 && dq.ne[0] == (HEADS * HEAD_DIM) as i64 && dw.ne[0] == HEADS as i64 && dw.ne[1] == t
        && dcache.ne[0] == HEAD_DIM as i64 && dpos.nelements() == t
        && [q, w, cache, pos].iter().all(|&x| ctx.d(x).contiguous());
    if !ok { return Err(format!("lid::lid_wmma: q F32 [4096, t], w F32 [32, t], cache F16 [128, p] (width {p_slot}, top {k}), pos F32 [t], pbase I32 [t], contiguous")); }
    let plane = ctx.leaf(Ty::F32, &[p_slot * t.min(SLAB as i64)])?;
    let lk = Lk::LidWmma(LidParams { k, splits: 1, layer, decode: t < 16, p_slot: fits(p_slot)? });
    let src = [(q, Eff::In), (cache, Eff::In), (w, Eff::In), (pos, Eff::In), (plane, Eff::Scratch), (pbase, Eff::In)];
    ctx.node(lk, Ty::I32, &[k as i64, t], &src, Out::New, DstEff::Full, "lid_wmma")
}
