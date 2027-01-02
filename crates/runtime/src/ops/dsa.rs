//! The dsa builders: the DSA layers' selection expansion and their sparse attention: plain, on the tensor cores, and
//! with a token's cells split over several blocks. Their launches are ops.rs's.

use super::copy::cast;
use super::{fits, ins};
use crate::kernels::sparse_attn_part_floats;
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Out, Rec, Tn};
use crate::tensor::Ty;

/// The sparse selection's expansion as one Rust kernel, bit for bit with a chain of ggml operations
/// (`kernels::sel_expand`; the kernel's doc in the abi crate names them): `mode` 0 the cells (I32), 1 the mask (F32, 0
/// or −inf), 2 visible (F32), each [select_k · kpool + kpool − 1, queries]. sel I32 [select_k, queries], pool cells I32
/// and F32 [kpool · pools], cbase F32 `[queries]` or None, tails I32 and F32 [kpool − 1, queries], pos F32 `[queries]`;
/// all contiguous.
///
/// # Safety
/// In every run, each of `sel` is a pool that lies whole in the pool cells: 0 <= sel and (sel + 1) · kpool <= the
/// elements of `pc_i`. The kernel reads the pool's cells and does not check it. The cells themselves it only passes on.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sel_expand(ctx: &Rec, mode: u32, sel: Tn, pc_i: Tn, cbase: Option<Tn>, pc_f: Tn, tail_i: Tn, tail_f: Tn,
                         pos: Tn, kpool: i64) -> Result<Tn, String> {
    let (dsel, dpc_i) = (ctx.d(sel), ctx.d(pc_i));
    let (select_k, q) = (dsel.ne[0], dsel.ne[1] * dsel.ne[2] * dsel.ne[3]);
    let is = |t: Tn, ty: Ty, n: i64| { let t = ctx.d(t); t.ty == ty && t.contiguous() && t.nelements() == n };
    let ok = mode <= 2 && kpool > 0 && is(sel, Ty::I32, select_k * q) && dpc_i.ty == Ty::I32
        && dpc_i.contiguous() && is(pc_f, Ty::F32, dpc_i.nelements())
        && cbase.is_none_or(|cb| is(cb, Ty::F32, q)) && is(tail_i, Ty::I32, (kpool - 1) * q)
        && is(tail_f, Ty::F32, (kpool - 1) * q) && is(pos, Ty::F32, q);
    if !ok { return Err(format!("dsa::sel_expand: mode {mode}; sel I32 [{select_k}, {q}], pool cells, cbase, tails and pos contiguous of their types")); }
    let ty = if mode == 0 { Ty::I32 } else { Ty::F32 };
    let mut srcs = vec![sel, pc_i, pc_f, tail_i, tail_f, pos];
    srcs.extend(cbase);
    ctx.node(Lk::SelExpand { mode, kpool: fits(kpool)? }, ty, &[select_k * kpool + kpool - 1, q, 1, 1], &ins(&srcs),
             Out::New, DstEff::Full, ["sel_cells", "sel_mask", "sel_valid"][mode as usize])
}

/// Record the fused `sparse_attn` kernel after checking the shapes, types and contiguity of the query,
/// cache, selected cells and mask. The kernel geometry is defined in `inspiral_kernel_abi::sparse_attn`.
///
/// # Safety
/// In every run, each of `cells` is a row of `kv`: 0 <= cell < `kv`'s dim 1, also where `mask` is −inf. The kernel does
/// not check it, and reads the rows of masked cells too.
pub unsafe fn sparse_attn(ctx: &Rec, q: Tn, kv: Tn, cells: Tn, mask: Tn, scale: f32, layer: u32) -> Result<Tn, String> {
    use inspiral_kernel_abi::sparse_attn::{HEADS, LATENT};
    let (dq, dkv, dcells, dmask) = (ctx.d(q), ctx.d(kv), ctx.d(cells), ctx.d(mask));
    let ok = dq.ty == Ty::F32 && dkv.ty == Ty::F16
        && dcells.ty == Ty::I32 && dmask.ty == Ty::F32
        && dq.ne[0] == LATENT as i64 && dq.ne[1] == HEADS as i64 && dkv.ne[0] == LATENT as i64
        && dcells.ne[0] == dmask.ne[0] && dcells.ne[1] == dmask.ne[1] && dq.ne[2] == dcells.ne[1]
        && [q, kv, cells, mask].iter().all(|&t| ctx.d(t).contiguous());
    if !ok { return Err("dsa::sparse_attn: q F32 [512, 64, n_tok], kv F16 [512, n_ctx], cells I32 and mask F32 [n_sel, n_tok], all contiguous".into()); }
    ctx.node(Lk::SparseAttn { scale, layer }, Ty::F32, &[dq.ne[0], dq.ne[1], dq.ne[2]],
             &ins(&[q, kv, cells, mask]), Out::New, DstEff::Full, "")
}

/// The sparse attention on the tensor cores: the query is cast to f16 by a node first (`cast`), then the kernel reads
/// it, the cache, the cells and the mask. Same contract and output as `sparse_attn`; the numbers differ in the last
/// bits (f16 query and weights).
///
/// # Safety
/// `sparse_attn`'s. In every run, each of `cells` is a row of `kv`: 0 <= cell < `kv`'s dim 1, also where `mask` is
/// −inf.
pub unsafe fn sparse_attn_wmma(ctx: &Rec, q: Tn, kv: Tn, cells: Tn, mask: Tn, scale: f32, layer: u32)
                               -> Result<Tn, String> {
    use inspiral_kernel_abi::sparse_attn_wmma::{HEADS, LATENT};
    let (dq, dkv, dcells, dmask) = (ctx.d(q), ctx.d(kv), ctx.d(cells), ctx.d(mask));
    let ok = dq.ty == Ty::F32 && dkv.ty == Ty::F16
        && dcells.ty == Ty::I32 && dmask.ty == Ty::F32
        && dq.ne[0] == LATENT as i64 && dq.ne[1] == HEADS as i64 && dkv.ne[0] == LATENT as i64
        && dcells.ne[0] == dmask.ne[0] && dcells.ne[1] == dmask.ne[1] && dq.ne[2] == dcells.ne[1]
        && [q, kv, cells, mask].iter().all(|&t| ctx.d(t).contiguous());
    if !ok { return Err("dsa::sparse_attn_wmma: q F32 [512, 64, n_tok], kv F16 [512, n_ctx], cells I32 and mask F32 [n_sel, n_tok], all contiguous".into()); }
    // the query's cast is `cast`'s (ggml's rounding)
    let q16 = cast(ctx, q, Ty::F16)?;
    ctx.node(Lk::SparseAttnWmma { scale, layer }, Ty::F32, &[dq.ne[0], dq.ne[1], dq.ne[2]],
             &ins(&[q16, kv, cells, mask]), Out::New, DstEff::Full, "")
}

/// The sparse attention of a decode round's few tokens: a token's cells are split over several blocks, where
/// `sparse_attn_wmma`'s one block a token leaves most of the GPU idle, and a second launch puts the pieces
/// together. q F32 [512, 64, n_tok], which the kernel rounds to f16, kv F16 [512, n_ctx], cells I32 and mask F32
/// [n_sel, n_tok], the mask 0 or −inf; all contiguous. Out F32 [512, n_tok, 64], a head's tokens beside each other,
/// unlike the other two; zeros for a token without a cell that counts.
///
/// A token has the same bits alone and beside others. They hang on the kernel's cut of the cells
/// (`abi::sparse_attn_part::PIECE`), and are not `sparse_attn_wmma`'s. It takes 1.3 MB of scratch a token at 2,051
/// cells. `layer` is where the run is counted, as the other two's.
///
/// # Safety
/// In every run, each of `cells` whose mask is not −inf is a row of `kv`: 0 <= cell < `kv`'s dim 1. The kernel does not
/// check it. Of the other cells it reads neither the number nor the row.
pub unsafe fn sparse_attn_split(ctx: &Rec, q: Tn, kv: Tn, cells: Tn, mask: Tn, scale: f32, layer: u32)
                                -> Result<Tn, String> {
    use inspiral_kernel_abi::sparse_attn_part::{HEADS, LATENT};
    let (latent, heads) = (LATENT as i64, HEADS as i64);
    let [n_sel, n_tok, ..] = ctx.d(cells).ne;
    let (dq, dkv) = (ctx.d(q), ctx.d(kv));
    let a_list = |t, ty| { let d = ctx.d(t); d.ty == ty && d.ne == [n_sel, n_tok, 1, 1] && d.contiguous() };
    // a cell that does not count has the cache's first row read in its place
    let ok = dq.ty == Ty::F32 && dq.ne == [latent, heads, n_tok, 1] && dq.contiguous()
        && dkv.ty == Ty::F16 && dkv.ne[0] == latent && dkv.ne[1] > 0 && dkv.ne[2..] == [1, 1] && dkv.contiguous()
        && a_list(cells, Ty::I32) && a_list(mask, Ty::F32) && n_sel > 0 && n_tok > 0;
    if !ok {
        return Err("dsa::sparse_attn_split: q F32 [512, 64, n_tok], kv F16 [512, n_ctx], cells I32 and mask F32 \
                    [n_sel, n_tok], all contiguous".into());
    }
    let part = ctx.leaf(Ty::F32, &[sparse_attn_part_floats(fits(n_sel)?, fits(n_tok)?) as i64])?;
    let src = [(q, Eff::In), (kv, Eff::In), (cells, Eff::In), (mask, Eff::In), (part, Eff::Scratch)];
    ctx.node(Lk::SparseAttnSplit { scale, layer }, Ty::F32, &[latent, n_tok, heads], &src, Out::New, DstEff::Full,
             "sparse_attn_split")
}
