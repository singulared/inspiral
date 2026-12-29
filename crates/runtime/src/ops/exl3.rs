//! The exl3 builders: the EXL3 weights' decode, the linears at decode, the dense linears' Hadamards and their folded
//! weights. The experts' grouped GEMMs are moe.rs's. Their launches are ops.rs's.

use super::ins;
use crate::kernels::{exl3_counters, exl3_part_floats, exl3_part_floats_ids};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Out, Rec, Tn};
use crate::tensor::Ty;

/// Refuses a trellis of a half rate, or of any other number of words a tile that is not 16K: the kernels take K, a whole
/// number of bits, and a launch has it from `ne[0] / 16`, where 40 words (2.5 bits) would be K 2 at the wrong stride.
pub(super) fn whole_rate(what: &str, trellis: &Desc) -> Result<(), String> {
    match trellis.ne[0] {
        words if words % 16 == 0 => Ok(()),
        words => Err(format!("{what}: a trellis of {words} words a tile, not a multiple of 16: the kernels take whole bit rates")),
    }
}

/// An EXL3 linear's weight, decoded: `trellis` I16 [16k, nts, kts(, n)] to F16 [16·kts = in, 16·nts = out(, n)], the
/// layout `mul_mat` takes. A node per use: the bandwidth spent to keep memory at one layer's weights.
pub unsafe fn exl3_dequant(ctx: &Rec, trellis: Tn) -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_dequant", &t)?;
    if t.ty != Ty::I16 || !t.contiguous() {
        return Err("exl3::exl3_dequant: a contiguous I16 trellis [16k, out/16, in/16(, n)]".into());
    }
    let (i, o) = (t.ne[2] * 16, t.ne[1] * 16);
    let ne: &[i64] = if t.ne[3] > 1 { &[i, o, t.ne[3]] } else { &[i, o] };
    ctx.node(Lk::Exl3Dequant, Ty::F16, ne, &ins(&[trellis]), Out::New, DstEff::Full, "")
}

/// An EXL3 linear at decode: x F32 [in, rows] with 1..=8 rows, into F32 [out, rows] — the whole of
/// y = H(H(x ⊙ suh)/√128 · W_hat)/√128 ⊙ svh in one launch of `exl3_linear` (kernels-rs/gpu/src/exl3.rs). `counters` is
/// a persistent tensor, zero before the first launch and left zero by every launch; the split-k partials live in a
/// scratch src its plan places.
pub unsafe fn exl3_linear(ctx: &Rec, x: Tn, trellis: Tn, suh: Tn, svh: Tn, counters: Tn) -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_linear", &t)?;
    let (dx, dsuh, dsvh, dcounters) = (ctx.d(x), ctx.d(suh), ctx.d(svh), ctx.d(counters));
    let (kts, nts) = (t.ne[2], t.ne[1]);
    let rows = dx.ne[1] * dx.ne[2] * dx.ne[3];
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && (1..=8).contains(&rows) && t.ne[3] == 1
        && t.ty == Ty::I16 && dsuh.ty == Ty::F32 && dsvh.ty == Ty::F32
        && dcounters.ty == Ty::I32 && dcounters.ne[0] >= exl3_counters(nts as u32, rows as u32) as i64
        && [x, trellis, suh, svh].iter().all(|&a| ctx.d(a).contiguous());
    if !ok { return Err("exl3::exl3_linear: x F32 [in, 1..=8] contiguous, a single I16 trellis, F32 scales, I32 counters".into()); }
    let part = ctx.leaf(Ty::F32, &[exl3_part_floats(kts as u32, nts as u32, rows as u32) as i64])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (suh, Eff::In), (svh, Eff::In), (counters, Eff::Restoring),
               (part, Eff::Scratch)];
    ctx.node(Lk::Exl3Linear, Ty::F32, &[16 * nts, rows], &src, Out::New, DstEff::Full, "exl3_linear")
}

/// An EXL3 expert stack at decode: x F32 [in, 1 or n_used, nt] (one input per token, or per slot), ids I32
/// [n_used, nt], into F32 [out, n_used, nt] — every slot through its own expert with `exl3_linear_ids`.
pub unsafe fn exl3_linear_ids(ctx: &Rec, x: Tn, ids: Tn, trellis: Tn, suh: Tn, svh: Tn, counters: Tn)
                              -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_linear_ids", &t)?;
    let (dx, dids, dcounters) = (ctx.d(x), ctx.d(ids), ctx.d(counters));
    let (kts, nts) = (t.ne[2], t.ne[1]);
    let (n_used, nt) = (dids.ne[0], dids.ne[1]);
    let slots = n_used * nt;
    let x_div = if dx.ne[1] == 1 { n_used } else { 1 };
    let groups = (nts + 31) / 32;
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && (dx.ne[1] == 1 || dx.ne[1] == n_used) && dx.ne[2] == nt
        && dids.ty == Ty::I32 && t.ty == Ty::I16 && dcounters.ne[0] >= slots * groups
        && [x, ids, trellis, suh, svh].iter().all(|&a| ctx.d(a).contiguous());
    if !ok { return Err(format!("exl3::exl3_linear_ids: x F32 [in, 1|n_used, nt], ids I32 [n_used, nt], contiguous; {slots} slots × {groups} groups of counters")); }
    let part = ctx.leaf(Ty::F32, &[exl3_part_floats_ids(kts as u32, nts as u32, slots as u32) as i64])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (suh, Eff::In), (svh, Eff::In), (counters, Eff::Restoring),
               (part, Eff::Scratch), (ids, Eff::In)];
    ctx.node(Lk::Exl3LinearIds { x_div: x_div as u32 }, Ty::F32, &[16 * nts, n_used, nt], &src, Out::New, DstEff::Full,
             "exl3_linear_ids")
}

/// The dense EXL3 linears' Hadamards at prefill: x F32 [d, ...] contiguous into H(x ⊙ pre)/√128 ⊙ post, H per 128-block
/// along d, `pre`/`post` F32 `[d]` or none -- one pass, where ggml's operations would take an f32 GEMM against H128 and
/// a `mul` per scale.
pub unsafe fn exl3_rot(ctx: &Rec, x: Tn, pre: Option<Tn>, post: Option<Tn>, f16_out: bool) -> Result<Tn, String> {
    let dx = ctx.d(x);
    let d = dx.ne[0];
    let scale_ok = |s: Option<Tn>| s.is_none_or(|s| {
        let s = ctx.d(s);
        s.ty == Ty::F32 && s.ne[0] == d && s.nelements() == d && s.contiguous()
    });
    let ok = dx.ty == Ty::F32 && d % 128 == 0 && dx.contiguous() && scale_ok(pre) && scale_ok(post);
    if !ok { return Err("exl3::exl3_rot: x F32 [d, ...] contiguous with d a multiple of 128, F32 [d] scales".into()); }
    let mut srcs = vec![x];
    let lk = Lk::Exl3Rot { pre: pre.is_some(), post: post.is_some(), f16: f16_out };
    srcs.extend(pre);
    srcs.extend(post);
    let ne = [dx.ne[0], dx.ne[1], dx.ne[2], dx.ne[3]];
    let ty = if f16_out { Ty::F16 } else { Ty::F32 };
    ctx.node(lk, ty, &ne, &ins(&srcs), Out::New, DstEff::Full, "exl3_rot")
}

/// A dense EXL3 linear's weight with its rotations folded in (`kernels::exl3_fold2`): F16 [in, out] in ggml's layout,
/// x · w the linear's output with no rotation of x or y.
pub unsafe fn exl3_fold(ctx: &Rec, trellis: Tn, suh: Tn, svh: Tn) -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_fold", &t)?;
    let (dsuh, dsvh) = (ctx.d(suh), ctx.d(svh));
    let (kts, nts) = (t.ne[2], t.ne[1]);
    let ok = t.ty == Ty::I16 && t.ne[3] == 1 && kts % 8 == 0 && nts % 8 == 0 && t.contiguous()
        && dsuh.ty == Ty::F32 && dsuh.nelements() == 16 * kts && dsuh.contiguous()
        && dsvh.ty == Ty::F32 && dsvh.nelements() == 16 * nts && dsvh.contiguous();
    if !ok { return Err(format!("exl3::exl3_fold: one trellis I16 [16K, nts, kts] with kts and nts multiples of 8, F32 scales; {kts} x {nts}")); }
    ctx.node(Lk::Exl3Fold, Ty::F16, &[16 * kts, 16 * nts], &ins(&[trellis, suh, svh]), Out::New, DstEff::Full,
             "exl3_fold")
}

/// `exl3_fold`'s weight stored transposed (`kernels::exl3_fold2t`): F16 [out, in], the outputs contiguous, for
/// `dense_gemm_rb`'s NN layout (Kyojin's); the same values bit for bit.
pub unsafe fn exl3_fold_t(ctx: &Rec, trellis: Tn, suh: Tn, svh: Tn) -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_fold_t", &t)?;
    let (dsuh, dsvh) = (ctx.d(suh), ctx.d(svh));
    let (kts, nts) = (t.ne[2], t.ne[1]);
    let ok = t.ty == Ty::I16 && t.ne[3] == 1 && kts % 8 == 0 && nts % 8 == 0 && t.contiguous()
        && dsuh.ty == Ty::F32 && dsuh.nelements() == 16 * kts && dsuh.contiguous()
        && dsvh.ty == Ty::F32 && dsvh.nelements() == 16 * nts && dsvh.contiguous();
    if !ok { return Err(format!("exl3::exl3_fold_t: one trellis I16 [16K, nts, kts] with kts and nts multiples of 8, F32 scales; {kts} x {nts}")); }
    ctx.node(Lk::Exl3FoldT, Ty::F16, &[16 * nts, 16 * kts], &ins(&[trellis, suh, svh]), Out::New, DstEff::Full,
             "exl3_fold_t")
}
