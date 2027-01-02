//! The exl3 builders: the EXL3 weights' decode, the linears at decode, the dense linears' Hadamards and their folded
//! weights. The experts' grouped GEMMs are moe.rs's. Their launches are ops.rs's.

use super::counters::Exl3Counters;
use super::{fits, ins};
use super::weights::{rate_of, same_recording, whole_rate, Exl3Dims, Exl3Matrix, Exl3Stack};
use crate::kernels::{exl3_counters, exl3_part_floats, exl3_part_floats_ids, exl3_shared_lds};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Out, Rec, Recording, Tn};
use crate::tensor::Ty;

/// The rates K of the kernels that take it.
const RATES: [i64; 4] = [2, 3, 4, 5];
/// Those of the dense linears, which have kernels of their own for 8.
const DENSE_RATES: [i64; 5] = [2, 3, 4, 5, 8];

/// An EXL3 linear's weight, decoded: `trellis` I16 [16k, nts, kts(, n)] to F16 [16·kts = in, 16·nts = out(, n)], the
/// layout `mul_mat` takes. A node per use: the bandwidth spent to keep memory at one layer's weights. K is 2 to 5.
pub unsafe fn exl3_dequant(ctx: &Rec, trellis: Tn) -> Result<Tn, String> {
    let t = ctx.d(trellis);
    whole_rate("exl3::exl3_dequant", &t)?;
    rate_of("exl3::exl3_dequant", t.ne[0] / 16, &RATES)?;
    if t.ty != Ty::I16 || !t.contiguous() {
        return Err("exl3::exl3_dequant: a contiguous I16 trellis [16k, out/16, in/16(, n)]".into());
    }
    let (i, o) = (t.ne[2] * 16, t.ne[1] * 16);
    let ne: &[i64] = if t.ne[3] > 1 { &[i, o, t.ne[3]] } else { &[i, o] };
    ctx.node(Lk::Exl3Dequant, Ty::F16, ne, &ins(&[trellis]), Out::New, DstEff::Full, "")
}

/// An EXL3 linear at decode: x F32 [in, rows] with 1..=8 rows, into F32 [out, rows] — the whole of
/// y = H(H(x ⊙ suh)/√128 · W_hat)/√128 ⊙ svh in one launch of `exl3_linear` (kernels-rs/gpu/src/exl3.rs). Every
/// launch finds `counters` zero and leaves them zero; the split-k partials live in a scratch src its plan places. K is
/// 2 to 5 or 8.
pub unsafe fn exl3_linear(ctx: &Rec, x: Tn, w: Exl3Matrix, counters: &Exl3Counters) -> Result<Tn, String> {
    let [trellis, suh, svh] = w.tensors(ctx, "exl3::exl3_linear")?;
    let Exl3Dims { k, kts, nts } = w.dims();
    rate_of("exl3::exl3_linear", k, &DENSE_RATES)?;
    let dx = ctx.d(x);
    let rows = dx.ne[1] * dx.ne[2] * dx.ne[3];
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && (1..=8).contains(&rows) && dx.contiguous()
        && counters.count() >= exl3_counters(fits(nts)?, fits(rows)?) as i64;
    if !ok { return Err("exl3::exl3_linear: x F32 [in, 1..=8] contiguous, counters for its groups".into()); }
    let counters = counters.tensor(ctx);
    let part = ctx.leaf(Ty::F32, &[exl3_part_floats(fits(kts)?, fits(nts)?, fits(rows)?) as i64])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (suh, Eff::In), (svh, Eff::In), (counters, Eff::Restoring),
               (part, Eff::Scratch)];
    ctx.node(Lk::Exl3Linear, Ty::F32, &[16 * nts, rows], &src, Out::New, DstEff::Full, "exl3_linear")
}

/// An EXL3 expert stack at decode: x F32 [in, 1 or n_used, nt] (one input per token, or per slot), ids I32
/// [n_used, nt], into F32 [out, n_used, nt] — every slot through its own expert with `exl3_linear_ids`. `counters` as
/// `exl3_linear`'s. K is 2 to 5: there is no such kernel for 8.
///
/// # Safety
/// In every run, each of `ids` is an expert of `w`: 0 <= id < `w.experts()`. The kernel does not check it, where the
/// experts' grouped GEMMs (moe.rs) clamp theirs.
pub unsafe fn exl3_linear_ids(ctx: &Rec, x: Tn, ids: Tn, w: Exl3Stack, counters: &Exl3Counters)
                              -> Result<Tn, String> {
    let [trellis, suh, svh] = w.tensors(ctx, "exl3::exl3_linear_ids")?;
    let Exl3Dims { k, kts, nts } = w.dims();
    rate_of("exl3::exl3_linear_ids", k, &RATES)?;
    let (dx, dids) = (ctx.d(x), ctx.d(ids));
    let (n_used, nt) = (dids.ne[0], dids.ne[1]);
    let slots = n_used * nt;
    let x_div = if dx.ne[1] == 1 { n_used } else { 1 };
    let groups = (nts + 31) / 32;
    let ok = dx.ty == Ty::F32 && dx.ne[0] == 16 * kts && (dx.ne[1] == 1 || dx.ne[1] == n_used) && dx.ne[2] == nt
        && dids.ty == Ty::I32 && counters.count() >= slots * groups
        && dx.contiguous() && dids.contiguous();
    if !ok {
        return Err(format!("exl3::exl3_linear_ids: x F32 [in, 1|n_used, nt], ids I32 [n_used, nt], contiguous; \
                            {slots} slots × {groups} groups of counters"));
    }
    let counters = counters.tensor(ctx);
    let part = ctx.leaf(Ty::F32, &[exl3_part_floats_ids(fits(kts)?, fits(nts)?, fits(slots)?) as i64])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (suh, Eff::In), (svh, Eff::In), (counters, Eff::Restoring),
               (part, Eff::Scratch), (ids, Eff::In)];
    ctx.node(Lk::Exl3LinearIds { x_div: fits(x_div)? }, Ty::F32, &[16 * nts, n_used, nt], &src, Out::New, DstEff::Full,
             "exl3_linear_ids")
}

/// The slots of an expert product by their experts, for `exl3_linear_shared`. `exl3_share` alone makes it.
///
/// The product takes each place of the table as it is, so nothing but the table's own launch may write to it. It is not
/// given out here. Its node can be had from a recording (`Rec::src`), but it is I32, which the builders that write a
/// tensor they are given refuse, as they do the counters (`Exl3Counters`).
pub struct SharedExperts {
    table: Tn,
    n_used: i64,
    rows: i64,
    of: Recording,
}

#[cfg(test)]
impl SharedExperts {
    /// The launch's output, for the tests of its node
    pub fn table(&self) -> Tn { self.table }
}

/// Which of the slots of `ids` I32 [n_used, nt], contiguous and 1 to 256 in all, name one expert
/// (`kernels::exl3_share`): one launch for all products through the same ids, those of a layer's gate, up and down.
pub fn exl3_share(ctx: &Rec, ids: Tn) -> Result<SharedExperts, String> {
    use inspiral_kernel_abi::exl3_share::{MAX_SLOTS, PLACE};
    let d = ctx.d(ids);
    let (n_used, rows) = (d.ne[0], d.ne[1]);
    let ok = d.ty == Ty::I32 && d.contiguous() && d.ne == [n_used, rows, 1, 1]
        && (1..=MAX_SLOTS as i64).contains(&d.nelements());
    if !ok { return Err(format!("exl3::exl3_share: ids I32 [n_used, nt], contiguous, 1 to {MAX_SLOTS}; got {d:?}")); }
    // SAFETY: the launch reads the ids, contiguous, and writes a place for each of them, contiguous: the output. An id
    // is only compared with the others and copied, whatever it is
    let table = unsafe {
        ctx.node(Lk::Exl3Share, Ty::I32, &[PLACE as i64, n_used, rows], &ins(&[ids]), Out::New, DstEff::Full,
                 "exl3_share")
    }?;
    Ok(SharedExperts { table, n_used, rows, of: ctx.recording() })
}

/// `exl3_linear_ids` through the ids of `shared`, bit for bit, with an expert that two slots use decoded once for both:
/// less time from two tokens on, if they share experts. x, `w` and `counters` are `exl3_linear_ids`'. Err for experts
/// of more than 8192 inputs whose split leaves a block too many of them (`kernels::exl3_shared_lds`).
///
/// # Safety
/// In every run, each of the ids that `shared` was made from is an expert of `w`: 0 <= id < `w.experts()`. Past the
/// last expert the kernel reads outside `w`, and for a negative id it writes no output.
pub unsafe fn exl3_linear_shared(ctx: &Rec, x: Tn, shared: &SharedExperts, w: Exl3Stack, counters: &Exl3Counters)
                                 -> Result<Tn, String> {
    let what = "exl3::exl3_linear_shared";
    same_recording(ctx, shared.of, what)?;
    let [trellis, suh, svh] = w.tensors(ctx, what)?;
    let Exl3Dims { k, kts, nts } = w.dims();
    rate_of(what, k, &RATES)?;
    let dx = ctx.d(x);
    let &SharedExperts { table, n_used, rows, .. } = shared;
    let (slots, groups) = (n_used * rows, (nts + 31) / 32);
    let x_div = if dx.ne[1] == 1 { n_used } else { 1 };
    let ok = dx.ty == Ty::F32 && dx.contiguous() && (dx.ne[1] == 1 || dx.ne[1] == n_used)
        && dx.ne == [16 * kts, dx.ne[1], rows, 1] && counters.count() >= slots * groups;
    if !ok {
        return Err(format!("{what}: x F32 [{}, 1|{n_used}, {rows}], contiguous; {slots} slots × {groups} groups of \
                            counters", 16 * kts));
    }
    exl3_shared_lds(fits(kts)?, fits(nts)?).map_err(|e| format!("{what}: {e}"))?;
    let counters = counters.tensor(ctx);
    let part = ctx.leaf(Ty::F32, &[exl3_part_floats_ids(fits(kts)?, fits(nts)?, fits(slots)?) as i64])?;
    let src = [(x, Eff::In), (trellis, Eff::In), (suh, Eff::In), (svh, Eff::In), (counters, Eff::Restoring),
               (part, Eff::Scratch), (table, Eff::In)];
    ctx.node(Lk::Exl3LinearShared { x_div: fits(x_div)? }, Ty::F32, &[16 * nts, n_used, rows], &src, Out::New,
             DstEff::Full, "exl3_linear_shared")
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
/// x · w the linear's output with no rotation of x or y. K is 2 to 5 or 8.
pub unsafe fn exl3_fold(ctx: &Rec, w: Exl3Matrix) -> Result<Tn, String> {
    let [trellis, suh, svh] = w.tensors(ctx, "exl3::exl3_fold")?;
    let Exl3Dims { k, kts, nts } = w.dims();
    rate_of("exl3::exl3_fold", k, &DENSE_RATES)?;
    if kts % 8 != 0 || nts % 8 != 0 { return Err(format!("exl3::exl3_fold: kts and nts multiples of 8; {kts} x {nts}")); }
    ctx.node(Lk::Exl3Fold, Ty::F16, &[16 * kts, 16 * nts], &ins(&[trellis, suh, svh]), Out::New, DstEff::Full,
             "exl3_fold")
}

/// `exl3_fold`'s weight stored transposed (`kernels::exl3_fold2t`): F16 [out, in], the outputs contiguous, for
/// `dense_gemm_rb`'s NN layout (Kyojin's); the same values bit for bit, at the same K.
pub unsafe fn exl3_fold_t(ctx: &Rec, w: Exl3Matrix) -> Result<Tn, String> {
    let [trellis, suh, svh] = w.tensors(ctx, "exl3::exl3_fold_t")?;
    let Exl3Dims { k, kts, nts } = w.dims();
    rate_of("exl3::exl3_fold_t", k, &DENSE_RATES)?;
    if kts % 8 != 0 || nts % 8 != 0 { return Err(format!("exl3::exl3_fold_t: kts and nts multiples of 8; {kts} x {nts}")); }
    ctx.node(Lk::Exl3FoldT, Ty::F16, &[16 * nts, 16 * kts], &ins(&[trellis, suh, svh]), Out::New, DstEff::Full,
             "exl3_fold_t")
}
