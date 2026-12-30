//! The copy builders: copies and casts between f32 and f16, set_rows, cont and concat. Their launches are ops.rs's.

use super::ins;
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Out, Rec, Tn};
use crate::tensor::Ty;

/// x F32 [k, n, B] at any strides into f16, contiguous (`kernels::permute3_h`: ggml's `convert_nc`, bit for bit).
pub unsafe fn to_f16(ctx: &Rec, x: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    if t.ty != Ty::F32 || t.nb[0] % 4 != 0 || t.nb[1] % 4 != 0 || t.nb[2] % 4 != 0 || t.ne[3] != 1 {
        return Err(format!("copy::to_f16: x F32 [k, n, B] with float strides; got {:?}", t.ne));
    }
    ctx.node(Lk::ToF16, Ty::F16, &[t.ne[0], t.ne[1], t.ne[2], 1], &ins(&[x]), Out::New, DstEff::Full, "to_f16")
}

/// An f32 or f16 tensor's element size, else None.
fn esize(t: &Desc) -> Option<usize> {
    match t.ty { Ty::F32 => Some(4), Ty::F16 => Some(2), _ => None }
}

/// Shape and element strides as the copy kernels take them (None if a stride is not a whole number of elements).
fn shape(t: &Desc) -> Option<([u32; 4], [u32; 4])> {
    let e = esize(t)?;
    if t.nb.iter().any(|&nb| nb % e != 0) || t.ne.iter().any(|&n| n <= 0 || n > u32::MAX as i64) { return None; }
    Some((t.ne.map(|n| n as u32), t.nb.map(|nb| (nb / e) as u32)))
}

/// ggml's `cpy(a, b)`, a's elements into b (the same count, b often a view of a cache) converted to b's type, f32 or
/// f16 on both sides at any strides (`kernels::copy`); in place on b, as ggml's is.
pub unsafe fn copy(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    let (da, db) = (ctx.d(a), ctx.d(b));
    if shape(&da).is_none() || shape(&db).is_none() || da.nelements() != db.nelements() {
        return Err(format!("copy::copy: f32/f16 tensors of one element count; a {:?} b {:?}", da.ne, db.ne));
    }
    ctx.node(Lk::Copy, db.ty, &db.ne, &[(a, Eff::In), (b, Eff::Out)], Out::Alias(1), DstEff::Full,
             "copy")
}

/// ggml's `cast(a, ty)` (and `cont` of f16), a's elements into a new contiguous tensor of type `ty` (f32 or f16).
pub unsafe fn cast(ctx: &Rec, a: Tn, ty: Ty) -> Result<Tn, String> {
    let da = ctx.d(a);
    if shape(&da).is_none() || !matches!(ty, Ty::F32 | Ty::F16) {
        return Err(format!("copy::cast: an f32/f16 tensor into f32 or f16; a {:?}", da.ne));
    }
    ctx.node(Lk::Copy, ty, &da.ne, &ins(&[a]), Out::New, DstEff::Full, "cast")
}

/// `x` cast to f16, a node per call; Rec::cast_f16's memo makes the dense linears that read the same activation
/// share its cast (ggml's `mul_mat` converts it once per linear). `cast` reads any strides, so no cont first.
/// Rec::cast_f16's miss: `cast`'s node through `r`, recorded alone. It is here so that rec.rs's code holds no unsafe.
/// Safe, since it checks where `cast`'s launch reads, which `cast` leaves to its caller.
pub(crate) fn cast_f16(r: &Rec, x: Tn) -> Result<Tn, String> {
    r.within_root(x).map_err(|e| format!("cast_f16: {e}"))?;
    // SAFETY: `x`'s elements are whole ones within its root's bytes, and the output is a new tensor of the plan's, of
    // as many elements
    unsafe { cast(r, x, Ty::F16) }
}

/// ggml's `set_rows(a, b, idx)`: b's f32 rows (contiguous) into a (f32 or f16) at rows idx (i32 or i64; idx [b's rows,
/// broadcast over b's dims 2 and 3]), converted to a's type (`kernels::set_rows`); in place on a, as ggml's is.
/// Refused: an idx empty in dim 1 or 2 (no broadcast fits it) or with dim 3 other than 1 (ggml asserts it). Where two
/// of b's rows go to one row of a, each element of it is one of the two, and which one is not defined.
///
/// # Safety
/// In every run, each of `idx` is a row of `a`: 0 <= idx < a's dim 1. The kernel writes there and does not check it.
pub unsafe fn set_rows(ctx: &Rec, a: Tn, b: Tn, idx: Tn) -> Result<Tn, String> {
    let (ta, tb, ti) = (ctx.d(a), ctx.d(b), ctx.d(idx));
    let ie = match ti.ty { Ty::I32 => 4, Ty::I64 => 8, _ => 0 };
    let ok = shape(&ta).is_some() && tb.ty == Ty::F32 && tb.nb[0] == 4 && tb.nb.iter().all(|&nb| nb % 4 == 0) && ie > 0
        && ti.nb.iter().all(|&nb| nb % ie == 0) && ta.ne[0] == tb.ne[0] && ta.ne[2] == tb.ne[2] && ta.ne[3] == tb.ne[3] && ti.ne[0] == tb.ne[1]
        && ti.ne[1] > 0 && ti.ne[2] > 0 && ti.ne[3] == 1 && tb.ne[2] % ti.ne[1] == 0 && tb.ne[3] % ti.ne[2] == 0
        && tb.nelements() <= u32::MAX as i64;
    if !ok { return Err(format!("copy::set_rows: f32 rows into f32/f16 at i32/i64 rows; a {:?} b {:?} idx {:?}", ta.ne, tb.ne, ti.ne)); }
    ctx.node(Lk::SetRows, ta.ty, &ta.ne, &[(a, Eff::OutPart), (b, Eff::In), (idx, Eff::In)], Out::Alias(0),
             DstEff::Part, "set_rows")
}

/// y F16 contiguous into f32, exactly (`kernels::widen_h`).
pub unsafe fn widen(ctx: &Rec, y: Tn) -> Result<Tn, String> {
    let dy = ctx.d(y);
    if dy.ty != Ty::F16 || !dy.contiguous() { return Err("copy::widen: y F16 contiguous".into()); }
    ctx.node(Lk::Widen, Ty::F32, &dy.ne, &ins(&[y]), Out::New, DstEff::Full, "widen")
}

/// ggml's cont of an f32 view of up to three dimensions (a permute, say) as a Rust kernel (`kernels::permute3`, or
/// `transpose` for a permute of the first two axes); any other f32 or f16 view through the strided copy (`cast`). A
/// copy, so its bits are the view's; y of the view's type and shape, contiguous.
pub unsafe fn cont(ctx: &Rec, x: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    if t.ty == Ty::F32 && t.ne[3] == 1 && t.nb.iter().all(|&nb| nb % 4 == 0) {
        return ctx.node(Lk::Cont, Ty::F32, &[t.ne[0], t.ne[1], t.ne[2], 1], &ins(&[x]), Out::New, DstEff::Full, "cont");
    }
    cast(ctx, x, t.ty)
}

/// ggml's `concat(a, b, 1)` of two f32 matrices of one row length, a's rows then b's, into a new contiguous
/// [ne0, a's rows + b's rows] (`kernels::copy` twice, each side at its own strides). A copy, so its bits are the
/// inputs'.
pub unsafe fn concat_rows(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    let (da, db) = (ctx.d(a), ctx.d(b));
    let matrix = |t: Tn| { let t = ctx.d(t); t.ty == Ty::F32 && t.ne[2] == 1 && t.ne[3] == 1 && shape(&t).is_some() };
    if !matrix(a) || !matrix(b) || da.ne[0] != db.ne[0] {
        return Err(format!("copy::concat_rows: two f32 matrices of one row length; a {:?} b {:?}", da.ne, db.ne));
    }
    ctx.node(Lk::ConcatRows, Ty::F32, &[da.ne[0], da.ne[1] + db.ne[1], 1, 1], &ins(&[a, b]), Out::New,
             DstEff::Full, "concat_rows")
}
