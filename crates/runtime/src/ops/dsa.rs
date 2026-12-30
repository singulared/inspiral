//! The dsa builders: the DSA layers' selection expansion and their sparse attention, plain and on the tensor cores.
//! Their launches are ops.rs's.

use super::copy::cast;
use super::{fits, ins};
use crate::lk::{DstEff, Lk};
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
