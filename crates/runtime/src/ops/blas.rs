//! The blas builders: the matrix products that a BLAS library computes (hipBLAS as ggml calls it, hipBLASLt, rocBLAS).
//! Their launches are ops.rs's.

use super::copy::{to_f16, widen};
use super::ins;
use crate::lk::{DstEff, Lk};
use crate::rec::{Out, Rec, Tn};
use crate::tensor::Ty;

/// ggml's `mul_mat(a, b)` for two f32 tensors where ggml hands it to hipBLAS (on gfx1151: f32 at more than 8 columns;
/// decode attention's two products), made as ggml makes it (`hipblas::sgemm_like_ggml`), so it has ggml's bits.
/// a [k, m, batch] with contiguous rows and batches at one stride, b [k, n, batch] likewise, no broadcast;
/// y F32 [m, n, batch] contiguous. Anything else is refused, not approximated.
pub unsafe fn sgemm(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    #[cfg(not(any(test, feature = "test-support")))] crate::hipblas::get()?;
    let (ta, tb) = (ctx.d(a), ctx.d(b));
    let ok = ta.ty == Ty::F32 && tb.ty == Ty::F32 && ta.nb[0] == 4 && tb.nb[0] == 4 && ta.ne[0] == tb.ne[0]
        && ta.ne[2] == tb.ne[2] && ta.ne[3] == 1 && tb.ne[3] == 1 && ta.nb[1] % 4 == 0 && tb.nb[1] % 4 == 0
        && (tb.ne[2] == 1 || (ta.contiguous_2() && tb.contiguous_2())) && tb.ne[1] > 8;
    if !ok { return Err(format!("blas::sgemm: a F32 [k, m, B] and b F32 [k, n > 8, B] as ggml hands to hipBLAS; got a {:?} b {:?}", ta.ne, tb.ne)); }
    ctx.node(Lk::Sgemm, Ty::F32, &[ta.ne[1], tb.ne[1], tb.ne[2], 1], &ins(&[a, b]), Out::New, DstEff::Full, "sgemm")
}

/// ggml's `mul_mat(w, x)` for an F16 weight where ggml hands it to hipBLAS (gfx1151: more than 16 columns; 9-16 here
/// too, where ggml would take `mmf`), as ggml makes it. It is three nodes, so that their f16 buffers are intermediates
/// the plan's layout reuses (as scratch leaves they would take memory of their own): x into f16 as ggml's convert does
/// (`to_f16`), `hipblas::hgemm_like_ggml` (`hgemm`: 16-bit compute, an f16 result), the result into f32 (`widen`).
/// w F16 `[k, m, B]` with contiguous rows (B heads at one stride), x F32 `[k, n > 8, B]` at any strides, no broadcast;
/// y F32 [m, n, B] contiguous.
pub unsafe fn mm_f16(ctx: &Rec, w: Tn, x: Tn) -> Result<Tn, String> {
    widen(ctx, hgemm(ctx, w, to_f16(ctx, x)?)?)
}

/// `hipblas::hgemm_like_ggml` on w F16 `[k, m, B]` (contiguous rows, B heads at one stride) and x16 F16 `[k, n > 8, B]`
/// contiguous: y16 F16 [m, n, B].
pub unsafe fn hgemm(ctx: &Rec, w: Tn, x16: Tn) -> Result<Tn, String> {
    #[cfg(not(any(test, feature = "test-support")))] crate::hipblas::get()?;
    let (tw, tx) = (ctx.d(w), ctx.d(x16));
    let ok = tw.ty == Ty::F16 && tx.ty == Ty::F16 && tw.nb[0] == 2 && tw.nb[1] % 2 == 0 && tw.nb[2] % 2 == 0
        && tx.contiguous() && tw.ne[0] == tx.ne[0] && tw.ne[2] == tx.ne[2] && tw.ne[3] == 1 && tx.ne[3] == 1
        && tx.ne[1] > 8;
    if !ok { return Err(format!("blas::hgemm: w F16 [k, m, B] and x F16 [k, n > 8, B] contiguous; got w {:?} x {:?}", tw.ne, tx.ne)); }
    ctx.node(Lk::Hgemm, Ty::F16, &[tw.ne[1], tx.ne[1], tx.ne[2], 1], &ins(&[w, x16]), Out::New, DstEff::Full, "hgemm")
}

/// A dense linear's GEMM through hipBLASLt (`blaslt::run`): w F16 [k, n] (k fastest, as ggml's `mul_mat` takes it) and
/// x F16 [k, rows...], y F32 [n, rows...] = x · w with f32 accumulation (ggml's rocBLAS path for an f16 weight
/// accumulates in f16 on this chip and converts x and y on each side).
pub unsafe fn dense_gemm(ctx: &Rec, w: Tn, x: Tn) -> Result<Tn, String> {
    let (dw, dx) = (ctx.d(w), ctx.d(x));
    let (k, n) = (dw.ne[0], dw.ne[1]);
    let ok = dw.ty == Ty::F16 && dw.ne[2] == 1 && dw.ne[3] == 1 && dx.ty == Ty::F16 && dx.ne[0] == k
        && dw.contiguous() && dx.contiguous();
    if !ok {
        return Err(format!("blas::dense_gemm: w F16 [k, n] and x F16 [k, ...] contiguous; w [{k}, {n}], x [{}, ...]",
                           dx.ne[0]));
    }
    ctx.node(Lk::DenseGemm, Ty::F32, &[n, dx.ne[1], dx.ne[2], dx.ne[3]], &ins(&[w, x]), Out::New, DstEff::Full,
             "dense_gemm")
}

/// A dense linear's prefill GEMM through rocBLAS, f16 x into f16 y [n, ...]. `nn` false: w F16 [k, n] (ggml's layout,
/// TN), the shape's solution tuned at load if it has one (`rocblas::tune_in_model`); true: w F16 [n, k] from
/// `exl3_fold_t` (Kyojin's NN), the library's default heuristic. `f32acc`: f32 accumulation (Kyojin's HHS), else f16
/// (ggml's). Both operands contiguous.
pub unsafe fn dense_gemm_rb(ctx: &Rec, w: Tn, x: Tn, nn: bool, f32acc: bool) -> Result<Tn, String> {
    let (dw, dx) = (ctx.d(w), ctx.d(x));
    let (k, n) = if nn { (dw.ne[1], dw.ne[0]) } else { (dw.ne[0], dw.ne[1]) };
    let ok = dw.ty == Ty::F16 && dw.ne[2] == 1 && dw.ne[3] == 1 && dx.ty == Ty::F16 && dx.ne[0] == k
        && dw.contiguous() && dx.contiguous();
    if !ok { return Err(format!("blas::dense_gemm_rb: w F16 ({}) and x F16 [k, ...] contiguous; k {k}, n {n}, x [{}, ...]",
                                if nn { "[n, k]" } else { "[k, n]" }, dx.ne[0])); }
    ctx.node(Lk::DenseGemmRb { nn, f32acc }, Ty::F16, &[n, dx.ne[1], dx.ne[2], dx.ne[3]], &ins(&[w, x]), Out::New,
             DstEff::Full, "dense_gemm_rb")
}
