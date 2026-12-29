//! The hc builders: an mHC site's mix and post, and the mean over the streams that ends the model. Their launches are
//! ops.rs's.

use super::ins;
use crate::lk::{DstEff, Lk};
use crate::rec::{Desc, Out, Rec, Tn};
use crate::tensor::Ty;

/// An mHC site's input side (`kernels::hc_mix`): x F32 [d, HC, nt] (the streams), fn F16 [HC·d, MIX], scale F32 `[3]`,
/// base F32 `[MIX]` into F32 [d + HC + HC·HC, nt], the packed row of `ggml_dsv4_hc_mix` in this project's ggml fork.
pub unsafe fn hc_mix(ctx: &Rec, x: Tn, fnw: Tn, scale: Tn, base: Tn, rms_eps: f32, eps: f32, iters: u32)
                     -> Result<Tn, String> {
    use inspiral_kernel_abi::hc_mix::{DEC_ROWS, HC, MIX, SLICES};
    let (dx, dfnw, dscale, dbase) = (ctx.d(x), ctx.d(fnw), ctx.d(scale), ctx.d(base));
    let (d, hc, nt) = (dx.ne[0], dx.ne[1], dx.ne[2]);
    let f32c = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.contiguous() };
    let f16c = dfnw.ty == Ty::F16 && dfnw.contiguous();
    let ok = f32c(x) && hc == HC as i64 && f16c && dfnw.ne[0] == hc * d && dfnw.ne[1] == MIX as i64 && f32c(scale)
        && dscale.nelements() == 3 && f32c(base) && dbase.nelements() == MIX as i64 && iters > 0;
    if !ok { return Err(format!("hc::hc_mix: x F32 [d, {HC}, nt], fn F16 [{HC}·d, {MIX}], scale [3], base [{MIX}]; x [{d}, {hc}, {nt}]")); }
    // a decode step's few rows take the split-K variant, its partials a graph tensor between the two nodes
    if nt <= DEC_ROWS as i64 {
        let part = ctx.node(Lk::HcMixPart, Ty::F32, &[MIX as i64 + 1, nt, SLICES as i64], &ins(&[x, fnw]), Out::New,
                            DstEff::Full, "hc_mix_part")?;
        return ctx.node(Lk::HcMixFin { rms_eps, eps, iters }, Ty::F32, &[d + hc + hc * hc, nt],
                        &ins(&[x, part, scale, base]), Out::New, DstEff::Full, "hc_mix");
    }
    ctx.node(Lk::HcMix { rms_eps, eps, iters }, Ty::F32, &[d + hc + hc * hc, nt], &ins(&[x, fnw, scale, base]),
             Out::New, DstEff::Full, "hc_mix")
}

/// The mean over the mHC streams that ends the model, ggml's add chain and scale as one Rust kernel, bit for bit
/// (`kernels::hc_mean`): x F32 [d, hc, rows] contiguous; y F32 [d, rows].
pub unsafe fn hc_mean(ctx: &Rec, x: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    if !(t.ty == Ty::F32 && t.contiguous()) { return Err("hc::hc_mean: x F32 [d, hc, rows] contiguous".into()); }
    ctx.node(Lk::HcMean, Ty::F32, &[t.ne[0], t.ne[2] * t.ne[3], 1, 1], &ins(&[x]), Out::New, DstEff::Full, "hc_mean")
}

/// ggml's mHC post as a Rust kernel, bit for bit (`kernels::hc_post`): y = x · post + Σ res · comb per stream. x F32 or
/// F16 [d, rows] (f16 read exactly as a cast to f32 would convert it) and residual F32 [d, hc, rows], each row of d
/// contiguous, post [hc, rows] and comb [hc, hc, rows] F32, all at strides of whole elements; y F32 [d, hc, rows]
/// contiguous.
/// The launch has d, hc and rows from the residual alone, so it would read a source of another shape at wrong places,
/// or past its end.
pub unsafe fn hc_post(ctx: &Rec, x: Tn, residual: Tn, post: Tn, comb: Tn) -> Result<Tn, String> {
    let [dx, r, p, c] = [x, residual, post, comb].map(|t| ctx.d(t));
    let ([d, rows, ..], hc) = (dx.ne, r.ne[1]);
    let of = |t: &Desc, ne: [i64; 4]| t.ne == ne && t.nb.iter().all(|&nb| nb % t.ty.size() == 0);
    let ok = matches!(dx.ty, Ty::F32 | Ty::F16) && [r, p, c].iter().all(|t| t.ty == Ty::F32)
        && of(&dx, [d, rows, 1, 1]) && dx.nb[0] == dx.ty.size() && of(&r, [d, hc, rows, 1]) && r.nb[0] == 4
        && of(&p, [hc, rows, 1, 1]) && of(&c, [hc, hc, rows, 1]);
    if !ok {
        return Err(format!("hc::hc_post: x F32/F16 [d, rows], residual F32 [d, hc, rows], post F32 [hc, rows], comb \
                            F32 [hc, hc, rows], rows of x and residual contiguous, strides of whole elements; got \
                            {dx:?}, {r:?}, {p:?}, {c:?}"));
    }
    ctx.node(Lk::HcPost, Ty::F32, &[d, hc, rows, 1], &ins(&[x, residual, post, comb]), Out::New, DstEff::Full,
             "hc_post")
}
