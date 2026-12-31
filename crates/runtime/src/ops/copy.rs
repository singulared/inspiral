//! The copy builders: copies and casts between f32 and f16, set_rows, cont and concat. Their launches are ops.rs's.

use super::{fits, ins, shape, strided};
use crate::lk::{DstEff, Eff, Lk};
use crate::rec::{Desc, Out, Rec, Tn};
use crate::tensor::Ty;

/// x F32 [k, n, B] at any strides into f16, contiguous (`kernels::permute3_h`: ggml's `convert_nc`, bit for bit). k at
/// most 2^32 − 256: a longer row is an Err, here or at the run.
pub fn to_f16(ctx: &Rec, x: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    if t.ty != Ty::F32 || t.ne[3] != 1 || !strided(&t) {
        return Err(format!("copy::to_f16: x F32 [k, n, B] with float strides, sizes and strides a u32; got {t:?}"));
    }
    let ne = [t.ne[0], t.ne[1], t.ne[2], 1];
    // SAFETY: the launch reads x's elements, each at x's own strides, whole floats that fit, and writes the output,
    // which is contiguous and of x's shape
    unsafe { ctx.node(Lk::ToF16, Ty::F16, &ne, &ins(&[x]), Out::New, DstEff::Full, "to_f16") }
}

/// Whether the copy kernels take `t`'s type, dims and strides (ops.rs's `shape`).
fn copyable(t: &Desc) -> bool { shape(t.ty, &t.ne, &t.nb).is_some() }

/// `copyable`, and at most a u32 of elements, as one launch goes over them.
fn copied_whole(t: &Desc) -> bool { copyable(t) && fits::<u32>(t.nelements()).is_ok() }

/// ggml's `cpy(a, b)`, a's elements into b (the same count, b often a view of a cache) converted to b's type, f32 or
/// f16 on both sides at any strides (`kernels::copy`); in place on b, as ggml's is. At most 2^32 − 256 elements: more
/// are an Err, here or at the run. The launch reads and writes in no order: where b's elements lie over a's, or over
/// one another, what b holds after it is not defined. The types checked are those of a and b alone: whoever answers for
/// an index (`# Safety` in the builder that takes it) answers for a copy over it too, through another tensor over its
/// bytes, or into an f32 one that it is made of (`dsa::sel_expand`'s cbase, for the cells of `dsa::sparse_attn`).
pub fn copy(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    let (da, db) = (ctx.d(a), ctx.d(b));
    if !copied_whole(&da) || !copied_whole(&db) || da.nelements() != db.nelements() {
        return Err(format!("copy::copy: f32/f16 tensors of one element count, a u32; a {da:?} b {db:?}"));
    }
    let src = [(a, Eff::In), (b, Eff::Out)];
    // SAFETY: the launch goes over as many elements of a, in a's shape, as of b, in b's, each at its tensor's own
    // strides, whole elements that fit, and of its tensor's type; the output is b
    unsafe { ctx.node(Lk::Copy, db.ty, &db.ne, &src, Out::Alias(1), DstEff::Full, "copy") }
}

/// ggml's `cast(a, ty)` (and `cont` of f16), a's elements, at any strides, into a new contiguous tensor of type `ty`
/// (f32 or f16). At most 2^32 − 256 elements: more are an Err, here or at the run. A node per call: the dense linears
/// that read one activation share its cast by `Rec::cast_f16` (ggml's `mul_mat` converts it once per linear).
pub fn cast(ctx: &Rec, a: Tn, ty: Ty) -> Result<Tn, String> {
    let da = ctx.d(a);
    if !copied_whole(&da) || !matches!(ty, Ty::F32 | Ty::F16) {
        return Err(format!("copy::cast: an f32/f16 tensor, its count a u32, into f32 or f16; {da:?} into {ty:?}"));
    }
    // SAFETY: the launch goes over a's elements at a's own strides, whole elements that fit, and writes as many of the
    // output, which is contiguous, of a's shape and of the type the launch takes from it
    unsafe { ctx.node(Lk::Copy, ty, &da.ne, &ins(&[a]), Out::New, DstEff::Full, "cast") }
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
    let ok = copyable(&ta) && tb.ty == Ty::F32 && tb.nb[0] == 4 && tb.nb.iter().all(|&nb| nb % 4 == 0) && ie > 0
        && ti.nb.iter().all(|&nb| nb % ie == 0) && ta.ne[0] == tb.ne[0] && ta.ne[2] == tb.ne[2] && ta.ne[3] == tb.ne[3] && ti.ne[0] == tb.ne[1]
        && ti.ne[1] > 0 && ti.ne[2] > 0 && ti.ne[3] == 1 && tb.ne[2] % ti.ne[1] == 0 && tb.ne[3] % ti.ne[2] == 0
        && tb.nelements() <= u32::MAX as i64;
    if !ok { return Err(format!("copy::set_rows: f32 rows into f32/f16 at i32/i64 rows; a {:?} b {:?} idx {:?}", ta.ne, tb.ne, ti.ne)); }
    ctx.node(Lk::SetRows, ta.ty, &ta.ne, &[(a, Eff::OutPart), (b, Eff::In), (idx, Eff::In)], Out::Alias(0),
             DstEff::Part, "set_rows")
}

/// y F16 contiguous into f32, exactly (`kernels::widen_h`), at most 2^32 − 256 elements: more are an Err, here or at
/// the run.
pub fn widen(ctx: &Rec, y: Tn) -> Result<Tn, String> {
    let dy = ctx.d(y);
    if dy.ty != Ty::F16 || !dy.contiguous() || fits::<u32>(dy.nelements()).is_err() {
        return Err(format!("copy::widen: y F16, contiguous, its count a u32; {dy:?}"));
    }
    // SAFETY: the launch goes over `nelements` elements of y and of the output, each of that many and contiguous
    unsafe { ctx.node(Lk::Widen, Ty::F32, &dy.ne, &ins(&[y]), Out::New, DstEff::Full, "widen") }
}

/// ggml's cont of an f32 view of up to three dimensions (a permute, say) as a Rust kernel (`kernels::permute3`, or
/// `transpose` for a permute of the first two axes); any other f32 or f16 view through the strided copy (`cast`). A
/// copy, so its bits are the view's; y of the view's type and shape, contiguous. A size or a stride past a u32 is
/// `cast`'s Err. One at the run is a row that takes more threads than a launch has: past 2^32 − 256 floats, and in a
/// `transpose` past 2^29 − 32.
pub fn cont(ctx: &Rec, x: Tn) -> Result<Tn, String> {
    let t = ctx.d(x);
    if t.ty != Ty::F32 || t.ne[3] != 1 || !strided(&t) { return cast(ctx, x, t.ty); }
    // SAFETY: the launch reads x's elements, each at x's own strides, whole floats that fit, or, where those are a
    // contiguous tensor's with its first two dims swapped, as that tensor's; it writes the output, which is contiguous
    // and of x's shape
    unsafe { ctx.node(Lk::Cont, Ty::F32, &t.ne, &ins(&[x]), Out::New, DstEff::Full, "cont") }
}

/// ggml's `concat(a, b, 1)` of two f32 matrices of one row length, a's rows then b's, into a new contiguous
/// [ne0, a's rows + b's rows] (`kernels::copy` twice, each side at its own strides). A copy, so its bits are the
/// inputs'. At most 2^32 − 256 floats each: more are an Err, here or at the run.
pub fn concat_rows(ctx: &Rec, a: Tn, b: Tn) -> Result<Tn, String> {
    let (da, db) = (ctx.d(a), ctx.d(b));
    let matrix = |t: &Desc| t.ty == Ty::F32 && t.ne[2] == 1 && t.ne[3] == 1 && copied_whole(t);
    if !matrix(&da) || !matrix(&db) || da.ne[0] != db.ne[0] {
        return Err(format!("copy::concat_rows: two f32 matrices of one row length, the count of each a u32; a {da:?} \
                            b {db:?}"));
    }
    let ne = [da.ne[0], da.ne[1] + db.ne[1], 1, 1];
    // SAFETY: a launch goes over a's floats and one over b's, each at its tensor's own strides, whole floats that fit;
    // they write a's rows and b's of the output, which is contiguous and has as many rows as both, b's after a's
    unsafe { ctx.node(Lk::ConcatRows, Ty::F32, &ne, &ins(&[a, b]), Out::New, DstEff::Full, "concat_rows") }
}
