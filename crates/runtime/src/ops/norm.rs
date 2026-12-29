//! The norm builders: RMS norm, alone, gated or in a pair, L2 norm and LayerNorm. Their launches are ops.rs's.

use super::ins;
use crate::lk::{DstEff, Lk};
use crate::rec::{Desc, Out, Rec, Tn};
use crate::tensor::Ty;

/// ggml's `rms_norm(x) · w` as one Rust kernel, bit for bit (`kernels::rms_norm`). x F32, rows of `ne[0]` at one stride
/// (a view such as mHC's collapsed rows will do), w F32 `[ne[0]]`; y F32 of x's shape, contiguous.
pub unsafe fn rms_norm(ctx: &Rec, x: Tn, w: Tn, eps: f32) -> Result<Tn, String> {
    rms_norm_node(ctx, x, w, None, eps, "rms_norm")
}

/// KDA's output gate, `rms_norm(x) · w ⊙ sigmoid(gate)` as one kernel, ggml's rms_norm·w and its fused sigmoid·mul bit
/// for bit; x and w as for `rms_norm`, gate F32 contiguous of x's shape.
pub unsafe fn rms_norm_gate(ctx: &Rec, x: Tn, w: Tn, gate: Tn, eps: f32) -> Result<Tn, String> {
    rms_norm_node(ctx, x, w, Some(gate), eps, "rms_norm_gate")
}

/// rms_norm's node, or rms_norm_gate's with the gate, named `name`.
unsafe fn rms_norm_node(ctx: &Rec, x: Tn, w: Tn, gate: Option<Tn>, eps: f32, name: &str) -> Result<Tn, String> {
    let t = ctx.d(x);
    let dw = ctx.d(w);
    let one_stride = t.nb[0] == 4 && (t.ne[2] == 1 || t.nb[2] == t.nb[1] * t.ne[1] as usize)
        && (t.ne[3] == 1 || t.nb[3] == t.nb[2] * t.ne[2] as usize);
    let ok = t.ty == Ty::F32 && one_stride && dw.ty == Ty::F32 && dw.nelements() == t.ne[0]
        && dw.contiguous();
    if !ok { return Err(format!("norm::rms_norm: x F32 rows at one stride, w F32 [{}] contiguous", t.ne[0])); }
    match gate {
        None => ctx.node(Lk::RmsNorm { eps }, Ty::F32, &t.ne, &ins(&[x, w]), Out::New, DstEff::Full, name),
        Some(g) => {
            let dg = ctx.d(g);
            let ok = dg.ty == Ty::F32 && dg.contiguous() && dg.same_shape(&t);
            if !ok { return Err("norm::rms_norm_gate: gate F32, contiguous, of x's shape".into()); }
            ctx.node(Lk::RmsNorm { eps }, Ty::F32, &t.ne, &ins(&[x, w, g]), Out::New, DstEff::Full, name)
        }
    }
}

/// ggml's l2_norm as one Rust kernel, bit for bit (`kernels::l2_norm`): x F32 with `ne[0]` < 1024 and contiguous rows,
/// at any strides beyond (KDA's q and k as one 4D view of the conv output); y F32 of x's shape, contiguous.
pub unsafe fn l2_norm(ctx: &Rec, x: Tn, eps: f32) -> Result<Tn, String> {
    let t = ctx.d(x);
    let ok = t.ty == Ty::F32 && t.nb[0] == 4 && t.ne[0] < 1024 && t.nb[1..].iter().all(|&nb| nb % 4 == 0);
    if !ok { return Err("norm::l2_norm: x F32, fewer than 1024 contiguous columns".into()); }
    ctx.node(Lk::L2Norm { eps }, Ty::F32, &t.ne, &ins(&[x]), Out::New, DstEff::Full, "l2_norm")
}

/// ggml's norm, then its mul by w and add of b, as one Rust kernel, bit for bit (`kernels::layer_norm`): x F32 with
/// `ne[0]` < 1024 and contiguous rows, at any strides beyond; w and b F32 `[ne[0]]`; y F32 of x's shape, contiguous.
pub unsafe fn layer_norm(ctx: &Rec, x: Tn, w: Tn, b: Tn, eps: f32) -> Result<Tn, String> {
    let t = ctx.d(x);
    let vec = |v: Tn| { let v = ctx.d(v); v.ty == Ty::F32 && v.contiguous() && v.nelements() == t.ne[0] };
    let ok = t.ty == Ty::F32 && t.nb[0] == 4 && t.ne[0] < 1024 && t.nb[1..].iter().all(|&nb| nb % 4 == 0)
        && vec(w) && vec(b);
    if !ok { return Err(format!("norm::layer_norm: x F32, fewer than 1024 contiguous columns; w and b F32 [{}]", t.ne[0])); }
    ctx.node(Lk::LayerNorm { eps }, Ty::F32, &t.ne, &ins(&[x, w, b]), Out::New, DstEff::Full, "layer_norm")
}

/// Rows of `ne[0]` floats at one stride (`nb[1]`) through all of t's rows; the stride in floats.
fn row_stride(t: &Desc) -> Option<u32> {
    let ok = t.ty == Ty::F32 && t.nb[0] == 4 && (t.ne[2] == 1 || t.nb[2] == t.nb[1] * t.ne[1] as usize)
        && (t.ne[3] == 1 || t.nb[3] == t.nb[2] * t.ne[2] as usize);
    ok.then(|| if t.ne[1] * t.ne[2] * t.ne[3] == 1 { t.ne[0] as u32 } else { (t.nb[1] / 4) as u32 })
}

/// NextN's front, rms_norm(x0)·w0 and rms_norm(x1)·w1 side by side in one row (ggml's two norms and their concat), bit
/// for bit (`kernels::rms_norm_pair`). x0 and x1 F32 [d, rows] (rows at one stride each), w0 and w1 F32 `[d]`;
/// y F32 [2 · d, rows].
pub unsafe fn rms_norm_pair(ctx: &Rec, x0: Tn, w0: Tn, x1: Tn, w1: Tn, eps: f32) -> Result<Tn, String> {
    let (dx0, dx1) = (ctx.d(x0), ctx.d(x1));
    let (d, rows) = (dx0.ne[0], dx0.ne[1] * dx0.ne[2] * dx0.ne[3]);
    let vec = |w: Tn| { let w = ctx.d(w); w.ty == Ty::F32 && w.contiguous() && w.nelements() == d };
    let ok = row_stride(&dx0).is_some() && row_stride(&dx1).is_some() && dx1.ne[0] == d && dx1.nelements() == d * rows
        && vec(w0) && vec(w1);
    if !ok { return Err(format!("norm::rms_norm_pair: x0, x1 F32 [{d}, {rows}] rows at one stride, w0, w1 F32 [{d}]")); }
    ctx.node(Lk::RmsNormPair { eps }, Ty::F32, &[2 * d, rows, 1, 1], &ins(&[x0, w0, x1, w1]), Out::New, DstEff::Full,
             "rms_norm_pair")
}
