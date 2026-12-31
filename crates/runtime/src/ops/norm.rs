//! The norm builders: RMS norm, alone, gated or in a pair, L2 norm in two forms and LayerNorm. Their launches are
//! ops.rs's.

use super::{fits, ins, product, row_stride, strided};
use crate::lk::{DstEff, Lk};
use crate::rec::{Out, Rec, Tn};
use crate::tensor::Ty;

/// ggml's `rms_norm(x) · w` as one Rust kernel, bit for bit (`kernels::rms_norm`). x F32, rows of `ne[0]` at one stride
/// (a view such as mHC's collapsed rows will do), w F32 `[ne[0]]`; y F32 of x's shape, contiguous.
pub fn rms_norm(ctx: &Rec, x: Tn, w: Tn, eps: f32) -> Result<Tn, String> {
    rms_norm_node(ctx, x, w, None, eps, "rms_norm")
}

/// KDA's output gate, `rms_norm(x) · w ⊙ sigmoid(gate)` as one kernel, ggml's rms_norm·w and its fused sigmoid·mul bit
/// for bit; x and w as for `rms_norm`, gate F32 contiguous of x's shape.
pub fn rms_norm_gate(ctx: &Rec, x: Tn, w: Tn, gate: Tn, eps: f32) -> Result<Tn, String> {
    rms_norm_node(ctx, x, w, Some(gate), eps, "rms_norm_gate")
}

/// rms_norm's node, or rms_norm_gate's with the gate, named `name`.
fn rms_norm_node(ctx: &Rec, x: Tn, w: Tn, gate: Option<Tn>, eps: f32, name: &str) -> Result<Tn, String> {
    let t = ctx.d(x);
    let dw = ctx.d(w);
    let ok = row_stride(t.ty, &t.ne, &t.nb).is_some() && dw.ty == Ty::F32 && dw.contiguous()
        && dw.nelements() == t.ne[0] && fits::<u32>(t.ne[0]).is_ok() && product::<u32>(&t.ne[1..]).is_ok();
    if !ok {
        return Err(format!("norm::rms_norm: x F32, its rows at one stride of whole floats, their count and length a \
                            u32, w F32 [{}] contiguous; got {t:?}, {dw:?}", t.ne[0]));
    }
    let gated = |g: Tn| { let g = ctx.d(g); g.ty == Ty::F32 && g.contiguous() && g.same_shape(&t) };
    if !gate.is_none_or(gated) { return Err("norm::rms_norm_gate: gate F32, contiguous, of x's shape".into()); }
    let src = gate.map_or_else(|| ins(&[x, w]), |g| ins(&[x, w, g]));
    // SAFETY: the launch goes over x's rows of `ne[0]` floats, at the stride they lie at, over as many floats of w for
    // each, and over the output and the gate, which are contiguous and of x's shape
    unsafe { ctx.node(Lk::RmsNorm { eps }, Ty::F32, &t.ne, &src, Out::New, DstEff::Full, name) }
}

/// ggml's l2_norm as one Rust kernel, bit for bit (`kernels::l2_norm`): x F32 with `ne[0]` < 1024 and contiguous rows,
/// at any strides beyond (KDA's q and k as one 4D view of the conv output); y F32 of x's shape, contiguous.
pub fn l2_norm(ctx: &Rec, x: Tn, eps: f32) -> Result<Tn, String> {
    l2_norm_node(ctx, x, Lk::L2Norm { eps }, "l2_norm")
}

/// Each row of x divided by `sqrt(Σx² + eps)` (`kernels::l2_norm_add_eps`), x as for `l2_norm`. A dim of x at a stride
/// of 0 gives the same rows again: Gated DeltaNet's q and k, a key head for each of its value heads. One view takes q
/// and k together with up to two value heads for each key head, as a view may not have more bytes than what it is of.
pub fn l2_norm_add_eps(ctx: &Rec, x: Tn, eps: f32) -> Result<Tn, String> {
    l2_norm_node(ctx, x, Lk::L2NormAddEps { eps }, "l2_norm_add_eps")
}

/// The node of either form, `lk`, named `name`.
fn l2_norm_node(ctx: &Rec, x: Tn, lk: Lk, name: &str) -> Result<Tn, String> {
    let t = ctx.d(x);
    let ok = t.ty == Ty::F32 && t.nb[0] == 4 && t.ne[0] < 1024 && t.nb[1..].iter().all(|&nb| nb % 4 == 0)
        && strided(&t);
    if !ok {
        return Err(format!("norm::{name}: x F32, fewer than 1024 contiguous columns, sizes and strides a u32; {t:?}"));
    }
    // SAFETY: the launch goes over x's dims at x's own strides, whole floats that fit, and writes the output, which is
    // contiguous and of x's shape
    unsafe { ctx.node(lk, Ty::F32, &t.ne, &ins(&[x]), Out::New, DstEff::Full, name) }
}

/// ggml's norm, then its mul by w and add of b, as one Rust kernel, bit for bit (`kernels::layer_norm`): x F32 with
/// `ne[0]` < 1024 and contiguous rows, at any strides beyond; w and b F32 `[ne[0]]`; y F32 of x's shape, contiguous.
pub fn layer_norm(ctx: &Rec, x: Tn, w: Tn, b: Tn, eps: f32) -> Result<Tn, String> {
    let t = ctx.d(x);
    let vec = |v: Tn| { let v = ctx.d(v); v.ty == Ty::F32 && v.contiguous() && v.nelements() == t.ne[0] };
    let ok = t.ty == Ty::F32 && t.nb[0] == 4 && t.ne[0] < 1024 && t.nb[1..].iter().all(|&nb| nb % 4 == 0)
        && strided(&t) && vec(w) && vec(b);
    if !ok {
        return Err(format!("norm::layer_norm: x F32, fewer than 1024 contiguous columns, sizes and strides a u32; w \
                            and b F32 [{}]; {t:?}", t.ne[0]));
    }
    // SAFETY: the launch goes over x's dims at x's own strides, whole floats that fit, over `ne[0]` floats of w and of
    // b for each row, and writes the output, which is contiguous and of x's shape
    unsafe { ctx.node(Lk::LayerNorm { eps }, Ty::F32, &t.ne, &ins(&[x, w, b]), Out::New, DstEff::Full, "layer_norm") }
}

/// NextN's front, rms_norm(x0)·w0 and rms_norm(x1)·w1 side by side in one row (ggml's two norms and their concat), bit
/// for bit (`kernels::rms_norm_pair`). x0 and x1 F32 [d, rows] (rows at one stride each), w0 and w1 F32 `[d]`;
/// y F32 [2 · d, rows].
pub fn rms_norm_pair(ctx: &Rec, x0: Tn, w0: Tn, x1: Tn, w1: Tn, eps: f32) -> Result<Tn, String> {
    let (dx0, dx1) = (ctx.d(x0), ctx.d(x1));
    let (d, rows): (i64, i64) = (dx0.ne[0], product(&dx0.ne[1..])?);
    let vec = |w: Tn| { let w = ctx.d(w); w.ty == Ty::F32 && w.contiguous() && w.nelements() == d };
    let ok = [dx0, dx1].iter().all(|x| row_stride(x.ty, &x.ne, &x.nb).is_some()) && dx1.ne[0] == d
        && product::<i64>(&dx1.ne[1..])? == rows && fits::<u32>(d).is_ok() && fits::<u32>(rows).is_ok()
        && vec(w0) && vec(w1);
    if !ok {
        return Err(format!("norm::rms_norm_pair: x0, x1 F32 [{d}, {rows}], the rows of each at one stride of whole \
                            floats, their count and length a u32, w0, w1 F32 [{d}]; got {dx0:?}, {dx1:?}"));
    }
    let src = ins(&[x0, w0, x1, w1]);
    // SAFETY: the launch goes over `rows` rows of d floats of x0 and of x1, which have that many, each at the stride
    // they lie at, over d floats of w0 and of w1 for each, and writes 2 · d floats a row of the output
    unsafe {
        ctx.node(Lk::RmsNormPair { eps }, Ty::F32, &[2 * d, rows, 1, 1], &src, Out::New, DstEff::Full, "rms_norm_pair")
    }
}
