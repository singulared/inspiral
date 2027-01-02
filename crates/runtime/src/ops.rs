//! The launches behind inspiral's graph nodes, without ggml. A launch takes a sink, the node's output, its sources
//! (`T::NONE` where absent) and the node's params where its plan is finished, and hands the sink what kernels.rs's
//! launcher makes of them (`lower_into`), or the numbers and operands of one product for a BLAS library (`lower_blas`):
//! the tensors' addresses are placeholders there, which it may offset within their tensor and pass on, and never reads,
//! compares or tests. A node's note (the per-layer counts) goes on its first launch (`lower_noted`). The contract is
//! below, before the builders (ops/); the shape checks are the builders'. Some are made again here
//! (`stride_of`, `bits`): a launch at a wrong stride or rate would run, and give wrong results without an error. So
//! would one of a size cut to the 32 bits its kernel takes, so each goes there through `fits`, `product` or `step`.

use std::any::type_name;
use std::ffi::c_void;

use super::funnel::{lower_blas, lower_into, lower_noted, Gemm, NoteOp, Sink};
use super::kernels;
use super::tensor::{Ty, T};
use super::{lk::Eff, rec::{Desc, Tn}, rocblas};

/// A launch: `(sink, output, sources, params)`, called where the plan is finished.
pub type Lower = fn(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String>;

/// Param word `i`, little-endian.
fn word(p: &[u8], i: usize) -> u32 { u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]]) }

fn real(p: &[u8], i: usize) -> f32 { f32::from_bits(word(p, i)) }

/// `word` and `real` for lk.rs's tests, which read every Lk's params back the way the launches read them, and the
/// launches of this file as its source spells them.
#[cfg(test)]
pub(super) mod readers {
    pub(crate) fn word(p: &[u8], i: usize) -> u32 { super::word(p, i) }

    pub(crate) fn real(p: &[u8], i: usize) -> f32 { super::real(p, i) }

    /// Each launch of this file in its order, by its fn's name: a `pub fn` that takes a sink
    pub(crate) fn launches() -> Vec<&'static str> {
        include_str!("ops.rs").lines().filter_map(|l| {
            let (name, args) = l.strip_prefix("pub fn ")?.split_once('(')?;
            args.starts_with("sink: Sink, d: &T, s: &[T], ").then_some(name)
        }).collect()
    }
}

/// The floats from one row of `ne[0]` floats to the next, where a launch takes one stride for the rows of dims 1 to 3:
/// `ne[0]` for one row or none. None for another type, for rows at more than one stride and for a stride that is not
/// whole floats or not a u32. A dim of 1 may have any stride, as no row is a step along it.
fn row_stride(ty: Ty, ne: &[i64; 4], nb: &[usize; 4]) -> Option<u32> {
    if ty != Ty::F32 || nb[0] != 4 { return None; }
    let (mut stride, mut rows) = (None::<usize>, 1usize);
    for (&n, &b) in ne[1..].iter().zip(&nb[1..]).filter(|&(&n, _)| n != 1 && !ne[1..].contains(&0)) {
        if stride.get_or_insert(b).checked_mul(rows) != Some(b) { return None; }
        rows = rows.checked_mul(usize::try_from(n).ok()?)?;
    }
    let bytes = stride.unwrap_or(4 * ne[0] as usize);
    if bytes % 4 == 0 { u32::try_from(bytes / 4).ok() } else { None }
}

/// `row_stride` of a source where its launch is made, and Err where that is None: checked again, after the builder, and
/// for a test's node, which has none.
fn stride_of(t: &T) -> Result<u32, String> {
    let stride = row_stride(t.ty, &t.ne, &t.nb);
    stride.ok_or_else(|| format!("rows of {:?} {:?} at strides {:?}, not one stride of whole floats", t.ty, t.ne, t.nb))
}

/// K, the bits of a weight, from the 16K words of a trellis's tile. Err for a count that is not 16K: a kernel would
/// read a half rate (40 words) at the stride of the K below it. The builders refuse one too (weights.rs), but a test's
/// node has none.
fn bits(trellis: &T) -> Result<u32, String> {
    let words = trellis.ne[0];
    let k = if words > 0 && words % 16 == 0 { u32::try_from(words / 16).ok() } else { None };
    k.ok_or_else(|| format!("a trellis of {words} words a tile: the kernels take 16K, K a whole number of bits"))
}

/// `n` -- a count of elements, rows or heads, or a stride in elements -- in the type a launch takes it in, 32 bits. Err
/// for one that does not fit: cut to its low word it would launch a part of the work, or reach other elements, and
/// nothing would say so. No cast in a lowering or a builder cuts a size (`no_size_is_cut`).
fn fits<N: TryFrom<i64>>(n: i64) -> Result<N, String> {
    N::try_from(n).map_err(|_| format!("a size of {n}, which the launch's {} does not hold", type_name::<N>()))
}

/// `fits` of the product of `dims`, the rows of a tensor or its slots. Err where the product itself is past an i64 too.
fn product<N: TryFrom<i64>>(dims: &[i64]) -> Result<N, String> {
    let all = dims.iter().try_fold(1i64, |n, &m| n.checked_mul(m));
    fits(all.ok_or_else(|| format!("a size of the product of {dims:?}, more than an i64 holds"))?)
}

/// The elements of `size` B from one step along a dim of `n` to the next, `nb` B on. None for a stride that is not
/// whole elements, or not a u32. A dim of 1 may have any stride, as no step is taken along it (`Desc::permute` leaves
/// some that only ggml's `int` explains): its low word goes into the launch, whose kernel takes no step by it.
fn stride_in(n: i64, nb: usize, size: usize) -> Option<u32> {
    if n <= 1 { return Some((nb / size) as u32); }
    if nb % size == 0 { u32::try_from(nb / size).ok() } else { None }
}

/// `stride_in` of a source's or an output's dim `k`, in its own elements, where its launch is made.
fn step(t: &T, k: usize) -> Result<u32, String> {
    stride_in(t.ne[k], t.nb[k], t.ty.size()).ok_or_else(|| {
        format!("dim {k} of {:?} {:?} at strides {:?}: not whole elements apart, or more than a u32 of them", t.ty,
                t.ne, t.nb)
    })
}

/// Whether a launch takes `d`'s dims and strides as they are (`fits`, `stride_in`), for a builder that hands them on.
fn strided(d: &Desc) -> bool {
    (0..4).all(|k| fits::<u32>(d.ne[k]).is_ok() && stride_in(d.ne[k], d.nb[k], d.ty.size()).is_some())
}

/// Shape and element strides as the copy kernels take them. None for a type but f32 and f16, for an empty tensor, for a
/// dim past a u32, and for a stride that `stride_in` refuses.
fn shape(ty: Ty, ne: &[i64; 4], nb: &[usize; 4]) -> Option<([u32; 4], [u32; 4])> {
    let e = match ty { Ty::F32 => 4, Ty::F16 => 2, _ => return None };
    if ne.iter().any(|&n| n <= 0) { return None; }
    let (mut dims, mut strides) = ([0; 4], [0; 4]);
    for k in 0..4 {
        (dims[k], strides[k]) = (u32::try_from(ne[k]).ok()?, stride_in(ne[k], nb[k], e)?);
    }
    Some((dims, strides))
}

/// `shape` of a source or an output where its launch is made.
fn shape_of(t: &T) -> Option<([u32; 4], [u32; 4])> { shape(t.ty, &t.ne, &t.nb) }

pub fn exl3_dequant(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_dequant_t(t.u16(), d.u16_mut(), fits(t.ne[2])?, fits(t.ne[1])?,
                                             bits(t)?, fits(t.ne[3])?))
}

pub fn exl3_linear(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[1];
    lower_into(sink, kernels::exl3_linear(fits(d.ne[1])?, s[0].f32(), t.u16(), s[2].f32(), s[3].f32(), d.f32_mut(),
                                          s[5].f32_mut(), s[4].u32_mut(), fits(t.ne[2])?, fits(t.ne[1])?,
                                          bits(t)?))
}

pub fn exl3_linear_ids(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[1];
    let slots = product(&d.ne[1..3])?;
    lower_into(sink, kernels::exl3_linear_ids(slots, s[0].f32(), t.u16(), s[2].f32(), s[3].f32(), d.f32_mut(),
                                              s[5].f32_mut(), s[4].u32_mut(), s[6].i32(), fits(t.ne[2])?,
                                              fits(t.ne[1])?, bits(t)?, word(p, 0)))
}

pub fn exl3_share(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::exl3_share(product(&d.ne[1..3])?, s[0].i32(), d.i32_mut()))
}

pub fn exl3_linear_shared(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[1];
    let slots = product(&d.ne[1..3])?;
    lower_into(sink, kernels::exl3_linear_shared(slots, s[0].f32(), t.u16(), s[2].f32(), s[3].f32(), d.f32_mut(),
                                                 s[5].f32_mut(), s[4].u32_mut(), s[6].i32(), fits(t.ne[2])?,
                                                 fits(t.ne[1])?, bits(t)?, word(p, 0)))
}

pub fn exl3_rot(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let flags = word(p, 0);
    let pre = if flags & 1 != 0 { s[1].f32() } else { std::ptr::null() };
    let post = if flags & 2 != 0 { s[1 + (flags & 1) as usize].f32() } else { std::ptr::null() };
    let n = d.ne[0];
    let rows = d.nelements() / n;
    let (y, y16) = if flags & 4 != 0 { (std::ptr::null_mut(), d.u16_mut()) } else { (d.f32_mut(), std::ptr::null_mut()) };
    lower_into(sink, kernels::exl3_rot(s[0].f32(), pre, post, y, y16, fits(n)?, fits(rows)?))
}

pub fn exl3_moe_gemm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[1];
    let slots = product(&d.ne[1..3])?;
    lower_into(sink, kernels::exl3_moe_gemm(s[0].f32(), t.u16(), s[2].i32(), s[5].f32(), s[6].f32(), s[3].i32_mut(),
                                            s[4].u16_mut(), d.f32_mut(), slots, fits(t.ne[3])?, fits(t.ne[2])?,
                                            fits(t.ne[1])?, bits(t)?, word(p, 0), word(p, 1) != 0))
}

pub fn hc_mix_part(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix_part(x.f32(), s[1].u16(), d.f32_mut(), fits(x.ne[2])?, fits(x.ne[0])?))
}

pub fn hc_mix_fin(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix_fin(x.f32(), s[1].f32(), s[2].f32(), s[3].f32(), d.f32_mut(), fits(x.ne[2])?,
                                         fits(x.ne[0])?, real(p, 0), real(p, 1), word(p, 2)))
}

pub fn hc_mix(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix(x.f32(), s[1].u16(), s[2].f32(), s[3].f32(), d.f32_mut(), fits(x.ne[2])?,
                                     fits(x.ne[0])?, real(p, 0), real(p, 1), word(p, 2)))
}

pub fn exl3_fold(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_fold2(t.u16(), s[1].f32(), s[2].f32(), d.u16_mut(), fits(t.ne[2])?, fits(t.ne[1])?,
                                         bits(t)?))
}

pub fn exl3_fold_t(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_fold2t(t.u16(), s[1].f32(), s[2].f32(), d.u16_mut(), fits(t.ne[2])?,
                                          fits(t.ne[1])?, bits(t)?))
}

pub fn rms_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let rows = product(&x.ne[1..])?;
    lower_into(sink, kernels::rms_norm(x.f32(), s[1].f32(), s[2].f32_or_null(), d.f32_mut(), rows, fits(x.ne[0])?,
                                       stride_of(x)?, real(p, 0)))
}

pub fn kda_gate(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, a, b) = (&s[0], &s[2], &s[3]);
    let b_stride = if b.ne[1] == 1 { fits(b.ne[0])? } else { step(b, 1)? };
    lower_into(sink, kernels::kda_gate(x.f32(), s[1].f32(), a.f32(), d.f32_mut(), fits(x.nelements())?,
                                       fits(x.ne[0])?, word(p, 0), real(p, 1), b.f32(), b_stride,
                                       fits(a.nelements())?))
}

pub fn l2_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let strides = [step(x, 1)?, step(x, 2)?, step(x, 3)?];
    lower_into(sink, kernels::l2_norm(x.f32(), d.f32_mut(), fits(x.ne[0])?, fits(x.ne[1])?, fits(x.ne[2])?,
                                      fits(x.ne[3])?, strides, real(p, 0)))
}

pub fn l2_norm_add_eps(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let strides = [step(x, 1)?, step(x, 2)?, step(x, 3)?];
    lower_into(sink, kernels::l2_norm_add_eps(x.f32(), d.f32_mut(), fits(x.ne[0])?, fits(x.ne[1])?, fits(x.ne[2])?,
                                              fits(x.ne[3])?, strides, real(p, 0)))
}

pub fn gdn_gate(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, b) = (&s[0], &s[3]);
    lower_into(sink, kernels::gdn_gate(x.f32(), s[1].f32(), s[2].f32(), b.f32(), d.f32_mut(), fits(x.ne[0])?,
                                       product(&x.ne[1..])?, word(p, 0), [stride_of(x)?, stride_of(b)?]))
}

pub fn layer_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let strides = [step(x, 1)?, step(x, 2)?, step(x, 3)?];
    lower_into(sink, kernels::layer_norm(x.f32(), s[1].f32(), s[2].f32(), d.f32_mut(), fits(x.ne[0])?, fits(x.ne[1])?,
                                         fits(x.ne[2])?, fits(x.ne[3])?, strides, real(p, 0)))
}

pub fn rms_norm_pair(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x0, x1) = (&s[0], &s[2]);
    lower_into(sink, kernels::rms_norm_pair(x0.f32(), s[1].f32(), x1.f32(), s[3].f32(), d.f32_mut(), fits(d.ne[1])?,
                                            fits(x0.ne[0])?, stride_of(x0)?, stride_of(x1)?,
                                            real(p, 0)))
}

pub fn embed_q8(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (t, ids) = (&s[0], &s[1]);
    lower_into(sink, kernels::embed_q8(t.data as *const u8, fits(t.nb[1] as i64)?, ids.i32(), d.f32_mut(),
                                       fits(d.ne[2])?, fits(d.ne[0])?, fits(d.ne[1])?))
}

pub fn hc_mean(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mean(x.f32(), d.f32_mut(), fits(x.ne[0])?, fits(x.ne[1])?,
                                      product(&x.ne[2..])?))
}

pub fn add(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::add_f32(s[0].f32(), s[1].f32(), d.f32_mut(), fits(d.nelements())?))
}

pub fn gather_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, idx) = (&s[0], &s[1]);
    let stride = if x.ne[1] == 1 { fits(x.ne[0])? } else { step(x, 1)? };
    for g in kernels::gather_rows(x.data, idx.i32(), d.f32_mut(), fits(x.ne[0])?, fits(d.ne[1])?, stride,
                                  x.ty == Ty::F16)? {
        lower_into(sink, g)?;
    }
    Ok(())
}

pub fn sgemm(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (a, b) = (&s[0], &s[1]);
    let f = |nb: usize| (nb / 4) as i64;
    // ggml: the batch stride of a is s02 (s03 when ne02 == 1), of b s12 (s13 when ne12 == 1)
    let (sa, sb) = (if a.ne[2] == 1 { f(a.nb[3]) } else { f(a.nb[2]) }, if b.ne[2] == 1 { f(b.nb[3]) } else { f(b.nb[2]) });
    let gemm = Gemm::Hip { half: false, m: fits(a.ne[1])?, n: fits(b.ne[1])?, k: fits(a.ne[0])?,
                           lda: fits(f(a.nb[1]))?, stride_a: sa, ldb: fits(f(b.nb[1]))?, stride_b: sb,
                           batch: fits(b.ne[2])? };
    lower_blas(sink, gemm, a.data, b.data, d.data)
}

pub fn to_f16(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::permute3_h(x.f32(), d.u16_mut(), [fits(x.ne[0])?, fits(x.ne[1])?, fits(x.ne[2])?],
                                         [step(x, 0)?, step(x, 1)?, step(x, 2)?]))
}

pub fn hgemm(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let (k, m, n, b) = (w.ne[0], w.ne[1], x.ne[1], x.ne[2]);
    // ggml: A's batch stride s02 (s03 when ne02 == 1), B contiguous after its conversion
    let sa = if w.ne[2] == 1 { w.nb[3] / 2 } else { w.nb[2] / 2 } as i64;
    let gemm = Gemm::Hip { half: true, m: fits(m)?, n: fits(n)?, k: fits(k)?, lda: fits((w.nb[1] / 2) as i64)?,
                           stride_a: sa, ldb: fits(k)?, stride_b: k * n, batch: fits(b)? };
    lower_blas(sink, gemm, w.data, x.data, d.data)
}

pub fn copy(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let a = &s[0];
    let ((nx, sx), (ny, sy)) = (shape_of(a).ok_or("copy: x's shape")?, shape_of(d).ok_or("copy: y's shape")?);
    lower_into(sink, kernels::copy(a.data, a.ty == Ty::F16, nx, sx, d.data, d.ty == Ty::F16, ny, sy))
}

pub fn set_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (b, idx) = (&s[1], &s[2]);
    lower_into(sink, kernels::set_rows(b.f32(), idx.data, idx.ty == Ty::I64, d.data, d.ty == Ty::F16,
                                       [fits(b.ne[0])?, fits(b.ne[1])?, fits(b.ne[2])?, fits(b.ne[3])?],
                                       [step(b, 1)?, step(b, 2)?, step(b, 3)?],
                                       [fits(idx.ne[1])?, fits(idx.ne[2])?],
                                       [step(idx, 0)?, step(idx, 1)?, step(idx, 2)?],
                                       [step(d, 1)?, step(d, 2)?, step(d, 3)?]))
}

pub fn scale(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::scale(s[0].f32(), d.f32_mut(), real(p, 0), 0.0, fits(s[0].nelements())?))
}

pub fn mmv(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let strides = [step(w, 1)?, step(x, 1)?, step(d, 1)?, step(w, 2)?, step(x, 2)?, step(d, 2)?];
    lower_into(sink, kernels::mmv(w.ty == Ty::F16, w.data, x.f32(), d.f32_mut(), fits(w.ne[0])?, fits(w.ne[1])?,
                                  fits(x.ne[1])?, fits(x.ne[2])?, strides))
}

pub fn widen(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::widen_h(s[0].u16(), d.f32_mut(), fits(s[0].nelements())?))
}

pub fn softmax_rows(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, m) = (&s[0], &s[1]);
    lower_into(sink, kernels::softmax_rows(x.f32(), m.f32(), d.f32_mut(), product(&x.ne[1..])?,
                                           fits(x.ne[0])?, word(p, 1), stride_of(m)?, real(p, 0)))
}

pub fn cont(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    // the transpose of a contiguous [ne1, ne0, ne2] (a permute of its first two axes): through LDS tiles, both sides
    // coalesced, where the plain copy would read one float per 4·ne1 bytes
    if x.nb[1] == 4 && x.nb[0] == 4 * x.ne[1] as usize && x.nb[2] == x.nb[0] * x.ne[0] as usize {
        return lower_into(sink, kernels::transpose(x.f32(), d.f32_mut(), fits(x.ne[1])?, fits(x.ne[0])?,
                                                   fits(x.ne[2])?));
    }
    lower_into(sink, kernels::permute3(x.f32(), d.f32_mut(), [fits(x.ne[0])?, fits(x.ne[1])?, fits(x.ne[2])?],
                                       [step(x, 0)?, step(x, 1)?, step(x, 2)?]))
}

pub fn concat_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (a, b) = (&s[0], &s[1]);
    let (na, sa) = shape_of(a).ok_or("concat_rows: a's shape")?;
    let (nb, sb) = shape_of(b).ok_or("concat_rows: b's shape")?;
    let row: u32 = fits(d.ne[0])?;
    // the strides of its two dims of 1 are read by nothing, and may wrap
    let part = |n: [u32; 4]| ([n[0], n[1], 1, 1], [1, row, row.wrapping_mul(n[1]), row.wrapping_mul(n[1])]);
    let (ya, yb) = (part(na), part(nb));
    let y = d.f32_mut();
    lower_into(sink, kernels::copy(a.data, false, na, sa, y as *mut c_void, false, ya.0, ya.1))?;
    lower_into(sink, kernels::copy(b.data, false, nb, sb, y.wrapping_add(row as usize * na[1] as usize) as *mut c_void,
                                   false, yb.0, yb.1))
}

pub fn sel_expand(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let sel = &s[0];
    lower_into(sink, kernels::sel_expand(word(p, 0) as usize, sel.i32(), s[1].i32(), s[6].f32_or_null(), s[2].f32(),
                                         s[3].i32(), s[4].f32(), s[5].f32(), d.u32_mut(), fits(sel.ne[0])?,
                                         word(p, 1), fits(d.ne[1])?))
}

pub fn gdn_scan(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (q, v, b) = (&s[0], &s[2], &s[4]);
    let strides = [step(q, 1)?, step(q, 2)?, step(v, 1)?, step(v, 2)?, step(b, 1)?, step(b, 2)?];
    let scale = 1.0f32 / (v.ne[0] as f32).sqrt();             // ggml's `1.0f / sqrtf((float) S_v)`
    lower_into(sink, kernels::gdn_scan(q.f32(), s[1].f32(), v.f32(), s[3].f32(), b.f32(), s[5].f32(), d.f32_mut(),
                                       fits(v.ne[1])?, fits(v.ne[2])?, strides, scale, word(p, 0)))
}

pub fn indexer_pool(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::indexer_pool(s[0].u16(), s[1].u16(), step(&s[0], 1)?, s[2].f32(), s[3].i32(),
                                           d.f32_mut(), fits(d.ne[0])?, fits(d.ne[1])?))
}

pub fn kda_conv_win(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let win = &s[0];
    lower_into(sink, kernels::kda_conv_win(win.f32(), s[1].f32(), d.f32_mut(), fits(win.ne[1])?, fits(win.ne[2])?))
}

pub fn kda_conv(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::kda_conv(x.data, s[1].f32(), s[2].f32(), d.f32_mut(), fits(d.ne[0])?, fits(d.ne[1])?,
                                       x.ty == Ty::F16))
}

pub fn kda_keep(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::kda_keep(x.data, s[1].f32(), d.f32_mut(), fits(x.ne[0])?, word(p, 0),
                                       x.ty == Ty::F16))
}

pub fn hc_post(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, r, p, cb) = (&s[0], &s[1], &s[2], &s[3]);
    let strides = [step(x, 1)?, step(r, 1)?, step(r, 2)?, step(p, 0)?, step(p, 1)?, step(cb, 0)?, step(cb, 1)?,
                   step(cb, 2)?];
    lower_into(sink, kernels::hc_post(x.data, r.f32(), p.f32(), cb.f32(), d.f32_mut(), fits(r.ne[0])?, fits(r.ne[1])?,
                                      fits(r.ne[2])?, strides, x.ty == Ty::F16))
}

/// Each row of x once for each branch: permute3 with a stride of 0 between the branches.
pub fn spread(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::permute3(x.f32(), d.f32_mut(), [fits(d.ne[0])?, fits(d.ne[1])?, fits(d.ne[2])?],
                                       [1, 0, stride_of(x)?]))
}

pub fn gated_residual_down(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, down) = (&s[0], &s[2]);
    lower_into(sink, kernels::gated_residual_down(x.f32(), s[1].u16(), down.u16(), s[3].u16_or_null(), d.f32_mut(),
                                                  fits(x.ne[0])?, fits(down.ne[1])?, fits(x.ne[2])?, real(p, 0)))
}

pub fn gated_residual_up(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (up, low) = (&s[2], &s[3]);
    lower_into(sink, kernels::gated_residual_up(s[0].f32(), s[1].u16(), up.u16(), low.f32(), d.f32_mut(),
                                                fits(d.ne[0])?, fits(up.ne[0])?, fits(d.ne[1])?, fits(low.ne[0])?))
}

pub fn gated_residual_write(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let reads = &s[1];
    lower_into(sink, kernels::gated_residual_write(s[0].f32(), reads.f32(), s[2].f32(), d.f32_mut(), fits(d.ne[0])?,
                                                   fits(d.ne[2])?, fits(reads.ne[0])?))
}

pub fn gated_residual_scales(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::gated_residual_scales(x.f32(), s[1].u16(), s[2].u16(), d.f32_mut(), fits(x.ne[0])?,
                                                    fits(x.ne[2])?, real(p, 0)))
}

pub fn gated_residual_wide(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, reads) = (&s[0], &s[2]);
    lower_into(sink, kernels::gated_residual_wide(x.f32(), s[1].u16(), reads.f32(), d.u16_mut(), fits(x.ne[0])?,
                                                  fits(x.ne[2])?, fits(reads.ne[0])?))
}

pub fn gated_residual_low(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::gated_residual_low(s[0].f32(), d.u16_mut(), fits(d.ne[0])?, fits(d.ne[1])?))
}

pub fn gated_residual_gates(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let reads = &s[3];
    lower_into(sink, kernels::gated_residual_gates(s[0].f32(), s[1].u16(), s[2].f32(), reads.f32(), d.f32_mut(),
                                                   fits(d.ne[0])?, fits(d.ne[1])?, fits(reads.ne[0])?))
}

pub fn ngram_gates(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, key, value) = (&s[0], &s[1], &s[2]);
    lower_into(sink, kernels::ngram_gates(x.f32(), key.f32(), value.f32(), [s[3].f32(), s[4].f32()], d.f32_mut(),
                                          fits(x.ne[0])?, fits(x.ne[2])?, [stride_of(key)?, stride_of(value)?],
                                          real(p, 0)))
}

/// The tokens' windows gathered, [positions, row, rows], or one row of them all, [row, positions - 1 + rows].
pub fn ngram_conv(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let win = &s[1];
    let [inner, outer] = [step(win, 0)?, step(win, 1)?];
    let strides = if word(p, 0) != 0 { [inner, outer, step(win, 2)?] } else { [outer, inner, outer] };
    lower_into(sink, kernels::ngram_conv(s[0].f32(), win.f32(), s[2].u16(), s[3].f32(), d.f32_mut(), fits(d.ne[0])?,
                                         fits(d.ne[2])?, strides))
}

pub fn moe_router(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let rows = product(&x.ne[1..])?;
    lower_into(sink, kernels::moe_router(x.f32(), s[1].f32(), d.u32_mut(), rows, word(p, 0), real(p, 1), real(p, 2),
                                         d.ty == Ty::I32))
}

pub fn moe_combine(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::moe_combine(x.f32(), s[1].f32(), s[2].f32_or_null(), d.f32_mut(), fits(x.ne[0])?,
                                          fits(x.ne[1])?, product(&x.ne[2..])?))
}

pub fn softmax_router(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let logits = &s[0];
    lower_into(sink, kernels::softmax_router(logits.f32(), d.i32_mut(), s[1].f32_mut(), fits(d.ne[1])?,
                                             step(logits, 1)?, fits(d.ne[0])?))
}

pub fn moe_combine_gated(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, gate) = (&s[0], &s[3]);
    lower_into(sink, kernels::moe_combine_gated(x.f32(), s[1].f32(), s[2].f32(), gate.f32(), d.f32_mut(),
                                                fits(x.ne[0])?, fits(x.ne[1])?, fits(x.ne[2])?, step(gate, 1)?))
}

pub fn swiglu(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::swiglu(s[0].data, s[1].data, d.data, fits(d.nelements())?, real(p, 0),
                                     d.ty == Ty::F16))
}

pub fn dense_gemm(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let (k, n) = (w.ne[0] as u64, w.ne[1] as u64);
    let m = (x.nelements() as u64).checked_div(k).ok_or("dense_gemm: a weight of no inputs")?;
    lower_blas(sink, Gemm::Lt { k, n, m }, w.data, x.data, d.data)
}

pub fn dense_gemm_rb(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let (nn, f32acc) = (p[0] != 0, p[1] != 0);
    let (k, n) = if nn { (w.ne[1], w.ne[0]) } else { (w.ne[0], w.ne[1]) };
    let m = x.nelements().checked_div(k).ok_or("dense_gemm_rb: a weight of no inputs")?;
    let g = rocblas::Gemm { k: fits(k)?, n: fits(n)?, m: fits(m)?, ldx: fits(k)?, out: rocblas::F16,
                            compute: if f32acc { rocblas::F32 } else { rocblas::F16 }, w_nk: nn };
    lower_blas(sink, Gemm::Roc(g), w.data, x.data, d.data)
}

pub fn exl3_moe_gu(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[2];
    // the launches take gate's dims and K for up's trellis too
    if s[3].ne != t.ne { return Err(format!("exl3_moe_gu: gate's trellis {:?} and up's {:?}", t.ne, s[3].ne)); }
    let slots = product(&d.ne[1..3])?;
    lower_into(sink, kernels::exl3_moe_gu(s[0].f32(), s[1].i32(), [s[2].u16(), s[3].u16()], [s[4].f32(), s[5].f32()],
                                          [s[6].f32(), s[7].f32()], s[8].i32_mut(), s[9].u16_mut(), d.f32_mut(), slots,
                                          fits(t.ne[3])?, fits(t.ne[2])?, fits(t.ne[1])?, bits(t)?,
                                          word(p, 0)))
}

pub fn exl3_moe_down(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[2];
    let slots = product(&d.ne[1..3])?;
    lower_into(sink, kernels::exl3_moe_down(s[0].f32(), s[1].i32(), t.u16(), s[3].f32(), s[4].f32(), s[5].i32(),
                                            s[6].u16_mut(), d.f32_mut(), slots, fits(t.ne[3])?, fits(t.ne[2])?,
                                            fits(t.ne[1])?, bits(t)?, real(p, 0)))
}

pub fn sparse_attn(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let attn = kernels::sparse_attn(d.f32_mut(), s[0].f32(), s[1].u16(), s[2].i32(), s[3].f32(), fits(s[2].ne[0])?,
                                    fits(s[0].ne[1])?, fits(s[0].ne[2])?, real(p, 0));
    lower_noted(sink, attn, NoteOp::SparseAttn, word(p, 1))
}

pub fn sparse_attn_wmma(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let attn = kernels::sparse_attn_wmma(d.f32_mut(), s[0].u16(), s[1].u16(), s[2].i32(), s[3].f32(),
                                         fits(s[2].ne[0])?, fits(s[0].ne[2])?, real(p, 0));
    lower_noted(sink, attn, NoteOp::SparseAttn, word(p, 1))
}

pub fn sparse_attn_split(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let cells = &s[2];
    let attn = kernels::sparse_attn_split(s[0].f32(), s[1].u16(), cells.i32(), s[3].f32(), s[4].f32_mut(), d.f32_mut(),
                                          fits(cells.ne[0])?, fits(cells.ne[1])?, real(p, 0));
    lower_noted(sink, attn, NoteOp::SparseAttn, word(p, 1))
}

pub fn rms_norm_rope(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, rates) = (&s[0], &s[2]);
    lower_into(sink, kernels::rms_norm_rope(x.f32(), s[1].f32(), rates.f32(), s[3].f32(), d.f32_mut(), fits(x.ne[0])?,
                                            fits(x.ne[1])?, fits(x.ne[2])?, fits(rates.ne[0])?,
                                            [step(x, 1)?, step(x, 2)?], real(p, 0)))
}

pub fn rows_mean(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::rows_mean(x.u16(), s[1].i32(), d.f32_mut(), step(x, 1)?, fits(d.ne[0])?, fits(d.ne[1])?))
}

pub fn block_choice(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (k, blocks, grouped) = (word(p, 0), word(p, 1), word(p, 2) != 0);
    let slabs = kernels::block_choice(s[0].f32(), s[1].u16(), s[2].f32(), blocks, fits(d.ne[1])?, k, s[3].f32_mut(),
                                      d.i32_mut(), s[4].data as *const u32, grouped);
    for slab in slabs { lower_into(sink, slab)?; }
    Ok(())
}

pub fn sparse_attn_kv(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (gate, cells) = (&s[1], &s[4]);
    lower_into(sink, kernels::sparse_attn_kv(s[0].f32(), gate.f32(), s[2].u16(), s[3].u16(), cells.i32(), s[5].f32(),
                                             d.f32_mut(), fits(cells.ne[0])?, fits(cells.ne[1])?,
                                             [step(gate, 1)?, step(gate, 2)?]))
}

pub fn sparse_attn_kv_split(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (gate, cells) = (&s[1], &s[4]);
    lower_into(sink, kernels::sparse_attn_kv_split(s[0].f32(), gate.f32(), s[2].u16(), s[3].u16(), cells.i32(),
                                                   s[5].f32(), s[6].f32_mut(), d.f32_mut(), fits(cells.ne[0])?,
                                                   fits(cells.ne[1])?, [step(gate, 1)?, step(gate, 2)?]))
}

pub fn kda_win(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::kda_win(d.f32_mut(), s[0].f32(), s[1].f32(), s[2].i32(), fits(d.ne[2])?, fits(d.ne[1])?,
                                      fits(d.ne[0])?, word(p, 0)))
}

pub fn kda_scan(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (n, h) = (d.ne[0], d.ne[1]);
    let scale = 1.0f32 / (n as f32).sqrt();                 // ggml's `1.0f / sqrtf((float) S_v)`
    let scan = kernels::kda_scan(s[0].f32(), s[1].f32(), s[2].f32(), s[3].f32(), s[4].f32(), s[5].f32_mut(),
                                 s[6].f32_mut(), d.f32_mut(), s[7].i32(), word(p, 0), fits(h)?, product(&[n, n, h])?,
                                 scale, step(&s[2], 2)?, word(p, 2));
    lower_noted(sink, scan, NoteOp::Kda, word(p, 1))
}

pub fn kda_put(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let _ = d;
    lower_into(sink, kernels::kda_put(s[0].f32_mut(), s[1].f32_mut(), s[2].f32(), s[3].f32(), s[4].i32(), word(p, 0),
                                      fits(s[3].ne[1])?, fits(s[3].ne[0])?, word(p, 1), word(p, 2) != 0))
}

/// The indexer node's parameters, 20 of the 48 bytes: the top k, the prefill kernel's splits, the layer (for the
/// launch counts), the decode path, and the slot's width in pools.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LidParams { pub k: u32, pub splits: u32, pub layer: u32, pub decode: bool, pub p_slot: u32 }

impl LidParams {
    pub fn to_bytes(self) -> [u8; 20] {
        let mut b = [0u8; 20];
        for (i, v) in [self.k, self.splits, self.layer, self.decode as u32, self.p_slot].iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
    pub fn from_bytes(b: &[u8]) -> LidParams {
        LidParams { k: word(b, 0), splits: word(b, 1), layer: word(b, 2), decode: word(b, 3) != 0, p_slot: word(b, 4) }
    }
}

pub fn lid_wmma(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let LidParams { k, layer, decode, p_slot: w, .. } = LidParams::from_bytes(p);
    let t = fits(s[0].ne[1])?;
    let slabs = kernels::lid_wmma_select(s[0].f32(), s[1].u16(), s[2].f32(), s[3].f32(), w, t, k, s[4].f32_mut(),
                                         d.i32_mut(), s[5].data as *const u32, !decode);
    // the node counts once, on its first launch
    for (i, slab) in slabs.enumerate() {
        if i == 0 { lower_noted(sink, slab, NoteOp::Indexer, layer)? } else { lower_into(sink, slab)? }
    }
    Ok(())
}

pub fn lid(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let LidParams { k, splits, layer, decode, p_slot: w } = LidParams::from_bytes(p);
    let (q, cache, hw, pos, scratch) = (s[0].f32(), s[1].u16(), s[2].f32(), s[3].f32(), s[4].data);
    let t = fits(s[0].ne[1])?;
    // host-only checks, no sync: a width past the cache, or a plane not sized for it, would read or write out of bounds
    if w == 0 || w as i64 > s[1].ne[1] || (decode && s[4].nelements() != w as i64 * t as i64) {
        return Err(format!("width {w} pools, a cache of {} rows, a scratch of {} for {t} queries", s[1].ne[1], s[4].nelements()));
    }
    let sel = d.i32_mut();
    if decode {
        let ds = kernels::lid_decode(q, cache, hw, pos, w, t, k, scratch as *mut f32, sel, s[5].data as *const u32);
        lower_noted(sink, ds, NoteOp::Indexer, layer)
    } else {
        let cand = if splits > 1 { scratch as *mut u64 } else { std::ptr::null_mut() };
        let ds = kernels::lid_select(q, cache, hw, pos, w, t, k, splits, sel, cand, false);
        lower_noted(sink, ds, NoteOp::Indexer, layer)
    }
}

// inspiral's kernels as nodes of a recording: the builders, each a launch's node (the executor runs them, exec.rs).
//
// The contract a launch keeps (tests, the effect checks and the audit hold parts of it; review holds the rest):
//   * its run issues it on the run's stream alone — never stream 0, never one cached from an earlier call: the stream
//     is non-blocking, so work anywhere else is unordered;
//   * no host sync, no allocation and no module load in a run (but the host's plan of a shape hipBLASLt has not met,
//     and a wait before a product whose library's last one went to another stream);
//   * the launch is a pure function of `dst`, its srcs and the node's params, made where the plan is finished;
//   * read the srcs and write `dst`, plus any scratch — which is itself a src, placed by its plan; a kernel may also
//     write a persistent src in place when each element is read and written by the same thread (the KDA scan's
//     state), when nothing in the launch reads what it writes (`kda_put`), or when it counts there with atomics and
//     leaves every count zero (the counters of `exl3_linear`, `exl3_linear_ids` and `exl3_linear_shared`).
//
// The kernels' module is loaded with the GPU backend (`kernels::load`, from `Backend::new`), before any node is built:
// a builder needs nothing from it, and a launch finds it loaded or fails.
//
// A builder checks what a recording holds: its tensors' types, shapes and strides. It cannot check their contents,
// which are there only when the plan runs. Some kernels take an index from there and use it as it is, so a wrong one
// reads or writes other memory. The builders of those have a `# Safety` text that says which values the index may have.
// Their caller answers for that in every run of the plan, whatever the run is fed, and whatever else writes there: a
// host copy, or a launch of a safe builder (`copy`). A rule whose breach gives wrong numbers and stays inside the
// sources is in the builder's own text, not under `# Safety`.
//
// `Rec::node`, which records a launch, is `unsafe`: its condition is that the launch stays inside the extents that its
// tensors declare. A safe builder shows that its checks are enough for it, in the `SAFETY` text at that call. An
// `unsafe` builder without a `# Safety` text has no known rule: it stays `unsafe` until that is shown for it too.
//
// A builder makes its node through the recorder: `Rec::node` with the typed launch (`Lk`, whose params are the bytes
// that the launch reads by position), what the launch does to each source (`Eff`) and to its output (`DstEff`), where
// the output lives (`Out`) and its name; its scratch through `Rec::leaf`. A builder reads its tensors as the recorder
// holds them, each one's type, shape and strides a `Desc` (`Rec::d`), its types `Ty`s.

/// `srcs` as a launch's sources, each read (`Eff::In`): what most launches do to all of theirs.
fn ins(srcs: &[Tn]) -> Vec<(Tn, Eff)> { srcs.iter().map(|&t| (t, Eff::In)).collect() }

pub mod elem;
pub mod norm;
pub mod copy;
pub mod counters;
pub mod exl3;
pub mod moe;
pub mod weights;
pub mod kda;
pub mod lid;
pub mod dsa;
pub mod hc;
pub mod residual;
pub mod ngram;
pub mod sparse;
pub mod blas;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::readers::launches;

    /// The launches of this file, each a `pub fn` over a sink, an output, its sources and its params: 73, no name twice
    /// (a tape names a launch by it)
    #[test]
    fn every_launch_is_named_once() {
        let all = launches();
        assert_eq!((all.len(), all.iter().collect::<BTreeSet<_>>().len()), (73, 73));
    }
}

#[cfg(test)]
mod lid_params_tests {
    use crate::ops::LidParams;

    #[test]
    fn the_indexer_params_round_trip() {
        for p in [LidParams { k: 512, splits: 1, layer: 3, decode: true, p_slot: 65536 },
                  LidParams { k: 2, splits: 7, layer: 45, decode: false, p_slot: 2 },
                  LidParams { k: u32::MAX, splits: 0, layer: 0, decode: false, p_slot: u32::MAX }] {
            assert_eq!(LidParams::from_bytes(&p.to_bytes()), p);
        }
        // the layout the launch reads: five little-endian u32 in this order
        let b = LidParams { k: 1, splits: 2, layer: 3, decode: true, p_slot: 5 }.to_bytes();
        assert_eq!(b, [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0]);
    }
}

/// Every builder's node held to its typed launch (`lk::roundtrip`). A case builds one node through its builder, on a
/// Rec (no data, no backend), over tensors that pass the builder's checks, and writes the node as one line
/// (`rec_line`) -- its launch, params, descriptor, sources, memory and name -- which must be the case's frozen line.
/// Each node the builder made carries its case's Lk: that launch and exactly its params(). The case declares what the
/// launch does to its sources and its output: `effects_table`'s table says the same, and the Rec must have recorded
/// the node with them.
#[cfg(test)]
mod lk {
    use std::array::from_fn;
    use std::collections::{BTreeSet, HashMap};
    use std::fmt::{Display, Write};
    use std::hint::black_box;
    use std::iter::once;
    use std::num::NonZeroU64;
    use std::ptr::{null_mut, without_provenance_mut};

    use inspiral_kernel_abi::indexer_pool::KP;

    use super::blas::{dense_gemm, dense_gemm_rb, hgemm, mm_f16, sgemm};
    use super::counters::Exl3Counters;
    use super::copy::{cast, concat_rows, cont, copy, set_rows, to_f16, widen};
    use super::dsa::{sel_expand, sparse_attn, sparse_attn_split, sparse_attn_wmma};
    use super::elem::{add, embed_q8, gather_rows, mmv, scale, softmax_rows, swiglu};
    use super::exl3::{exl3_dequant, exl3_fold, exl3_fold_t, exl3_linear, exl3_linear_ids, exl3_linear_shared, exl3_rot,
                      exl3_share, SharedExperts};
    use super::hc::{hc_mean, hc_mix, hc_post};
    use super::kda::{gdn_gate, gdn_scan, kda_conv, kda_conv_win, kda_gate, kda_keep, kda_put, kda_scan, kda_win};
    use super::lid::{indexer_pool, lid, lid_wmma};
    use super::moe::{exl3_moe_down, exl3_moe_ffn_fits, exl3_moe_gemm, exl3_moe_gu, moe_combine, moe_combine_gated,
                     moe_router, softmax_router, Gu, Routing};
    use super::ngram::{ngram_embedding, ngram_embedding_lanes, ngram_keep, ngram_put, NgramEmbedding, NgramRows};
    use super::norm::{l2_norm, l2_norm_add_eps, layer_norm, rms_norm, rms_norm_gate, rms_norm_pair};
    use super::residual::{gated_residual_mix, gated_residual_mix_blas, gated_residual_read, gated_residual_read_blas,
                          gated_residual_write, spread, stream_rows, Branches, GatedResidual, Mixer};
    use super::sparse::{block_choice, chosen_cells, rms_norm_rope, rows_mean, sparse_attn_kv, sparse_attn_kv_split,
                        Choice, Chosen, NormRope};
    use super::weights::{Exl3Dims, Exl3Matrix, Exl3Stack};
    use crate::SOURCES;
    use crate::exec::{Op as TapeOp, Step, NONE};
    use crate::funnel::{tapped, Dispatch};
    use crate::kernels;
    use crate::lk::{DstEff, Eff, Lk};
    use crate::ops::LidParams;
    use crate::ops::readers::launches;
    use crate::rec::{digests, golden, passed_as_declared, Desc, DevPtr, Ext, ExtKey, Import, Mem, Name, Op, Out, PlanId,
                     Planned, Rec, Tn};
    use crate::tests::{engine_thread, non_test, tally};
    use crate::tensor::{MAX_SRC, T};
    use crate::tensor::Ty::{self, F16, F32, I16, I32, I64, I8, Q8_0};

    /// The parts of goldens/steps.tsv, in their order, each a case's place there. A part's name selects its cases and
    /// nothing else: no launch reads the environment
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Run { Here, Defaults, MoeGemm1 }

    /// What a launch declares: each source's effect, In where it lists none, its output's place and effect
    #[derive(Clone, Copy)]
    struct Decl {
        eff: &'static [(usize, Eff)],
        out: Out<'static>,
        dst: DstEff,
    }

    /// Every source read, a fresh output written whole: every builder's that `effects_table` does not name
    const NEW: Decl = Decl { eff: &[], out: Out::New, dst: DstEff::Full };

    /// A case's tensors, made by the Rec the builders take, each under its label
    struct Tensors {
        r: Rec,
        labels: HashMap<Tn, String>,
    }

    impl Tensors {
        /// `t` under `label`
        fn label(&mut self, label: &str, t: Tn) -> Tn {
            self.labels.insert(t, label.to_string());
            t
        }

        /// A fresh tensor
        fn t(&mut self, label: &str, ty: Ty, ne: &[i64]) -> Tn {
            let t = self.r.leaf(ty, ne).expect("a tensor of 1 to 4 dims");
            self.label(label, t)
        }

        /// `n` counters, their node in the recording under "counters"
        fn counters(&mut self, n: usize) -> Exl3Counters {
            // SAFETY: nothing copies, runs over or reads them
            let c = unsafe { Exl3Counters::fake(1 << 40, n) };
            self.label("counters", c.tensor(&self.r));
            c
        }

        /// A view of `of` shaped `ne`, `offs` bytes in: rows `nb1` apart, the dims past them at one stride
        fn rows(&mut self, label: &str, of: Tn, ne: &[i64], nb1: usize, offs: usize) -> Tn {
            let mut n = [1; 4];
            n[..ne.len()].copy_from_slice(ne);
            let nb2 = nb1 * n[1] as usize;
            let t = self.r.view_4d(of, n, [nb1, nb2, nb2 * n[2] as usize], offs).expect("a view");
            self.label(label, t)
        }

        /// A view of `of` shaped `ne` at strides `nb` of its own, 8 bytes in
        fn strided(&mut self, label: &str, of: Tn, ne: [i64; 4], nb: [usize; 3]) -> Tn {
            let t = self.r.view_4d(of, ne, nb, 8).expect("a view");
            self.label(label, t)
        }

        /// The tensor that `label` was given to
        fn labelled(&self, label: &str) -> Tn {
            *self.labels.iter().find(|(_, l)| *l == label).expect("a label").0
        }

        /// `of`'s first two dims swapped: a view whose dim 0 is not at its type's size
        fn transposed(&mut self, label: &str, of: Tn) -> Tn {
            let t = self.r.permute(of, [1, 0, 2, 3]).expect("a permute");
            self.label(label, t)
        }
    }

    /// One builder's node, built and held to what it must be
    struct Case {
        /// the builder, then what the case reaches of it
        what: &'static str,
        run: Run,
        /// the launches the builder makes, those its node reads first (a node of its own: hc_mix's part, a cast)
        lks: &'static [Lk],
        /// what the node the builder returns declares (a node it reads first declares NEW)
        decl: Decl,
        /// the builder, over the case's tensors
        call: fn(&mut Tensors) -> Result<Tn, String>,
        /// the node (`rec_line`), frozen: taken from the `now:` lines this test prints for each line that differs
        line: &'static str,
    }

    /// The indexer's params (`indexer`'s): the top 24 of a slot of 300 pools at layer 11, at decode and at prefill
    /// (one split: 300 pools sort whole), at decode of 32,768 pools too (one split still, where indexer_splits would
    /// take 8), and at prefill in 2, 3 and 5 splits (indexer_splits', ⌈80 / t⌉ against p / 2,048: the second the
    /// smaller at 4,096 pools of 20 queries, the fewest pools that split, the first at 8,192 of 27 and at 12,288 of
    /// 18, 5 the most a prefill's 16 queries or more take)
    const DECODE: LidParams = LidParams { k: 24, splits: 1, layer: 11, decode: true, p_slot: 300 };
    const WIDE: LidParams = LidParams { p_slot: 32768, ..DECODE };
    const PREFILL: LidParams = LidParams { decode: false, ..DECODE };
    const SPLIT2: LidParams = LidParams { splits: 2, p_slot: 4096, ..PREFILL };
    const SPLIT3: LidParams = LidParams { splits: 3, p_slot: 8192, ..PREFILL };
    const SPLIT5: LidParams = LidParams { splits: 5, p_slot: 12288, ..PREFILL };
    /// The model's: the top 512 of 32,768 pools (one split: a chunk's queries fill the device)
    const MODEL: LidParams = LidParams { k: 512, p_slot: 32768, ..PREFILL };

    /// The table: each builder, each case reaching another of its params' branches or outputs, or another branch of
    /// its launch's lowering (ops.rs's fn and kernels.rs's launcher: a kernel's entry by a type or a width, a stride's
    /// form for one row, a launch for each grid of rows), which `lowered_steps_as_frozen` freezes. Across a builder's
    /// cases, what the line holds (the output's dims, the params, a scratch's size, a view's offset) and each quantity
    /// the builder forms it from differ, in some case, from every other size, param and constant the builder can read,
    /// unless a check of the builder makes the two equal: so a builder reading the wrong one, or forming a sum or
    /// product of the wrong ones, changes a line. To that end: an input the builder takes at any rank (rows as
    /// ne[1] · ne[2] · ne[3]) has four dims, none 1, in some case, so that dropping one changes the line; an input it
    /// checks only by its count (a weight, a gate, a scale, beta, pos, pbase, cells, a cbase or a tail) has, in some
    /// case, no dim that is a quantity of the line or of what forms it (a count that is such a quantity spread over
    /// two dims); one it does not check at all (kda_keep's `after`) is of another size than the one it stands for,
    /// the ids the exl3 builders read two dims of have a third and
    /// sparse_attn's q, whose cast copies four, a fourth; a branch has a case each way (cast and swiglu in either type,
    /// cont's own kernel and its casts, set_rows into a cache and into a view of one); a threshold (hc_mix's DEC_ROWS
    /// rows, the indexer's 16 queries, a stack of trellises) has a case at it and one next to it on its other side; a
    /// flag is set alone and apart from each other flag; a quantity a builder passes to a size function has an image
    /// under it that differs from every other readable quantity's; and a kda, lid, dsa or hc launch or an expert GEMM
    /// whose launcher bounds or rounds a size has a case at the model's own, at a chunk whose last block is filled in
    /// part where the rows are rounded, so that one which refused it, or took a block too few there, changes a line
    fn cases() -> Vec<Case> {
        vec![
            Case { what: "exl3_dequant of one trellis", run: Run::Here, lks: &[Lk::Exl3Dequant], decl: NEW,
                   call: |b| unsafe {
                       let trellis = b.t("trellis", I16, &[80, 2, 96]);
                       exl3_dequant(&b.r, trellis)
                   },
                   line: "exl3_dequant p=- d=F16[1536,32,1,1][2,3072,98304,98304] s0=trellis v=- n=" },
            Case { what: "exl3_dequant of a stack of 2, one tile of outputs", run: Run::Here, lks: &[Lk::Exl3Dequant],
                   decl: NEW,
                   call: |b| unsafe {
                       let trellis = b.t("trellis", I16, &[48, 1, 160, 2]);
                       exl3_dequant(&b.r, trellis)
                   },
                   line: "exl3_dequant p=- d=F16[2560,16,2,1][2,5120,81920,163840] s0=trellis v=- n=" },
            Case { what: "exl3_dequant of a stack of 4, one tile of inputs", run: Run::Here, lks: &[Lk::Exl3Dequant],
                   decl: NEW,
                   call: |b| unsafe {
                       let trellis = b.t("trellis", I16, &[80, 2, 1, 4]);
                       exl3_dequant(&b.r, trellis)
                   },
                   line: "exl3_dequant p=- d=F16[16,32,4,1][2,32,1024,4096] s0=trellis v=- n=" },
            Case { what: "exl3_linear at 1 row", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe {
                       let (x, trellis) = (b.t("x", F32, &[384, 1]), b.t("trellis", I16, &[32, 40, 24]));
                       let (suh, svh, counters) = (b.t("suh", F32, &[384]), b.t("svh", F32, &[640]), b.counters(12));
                       exl3_linear(&b.r, x, Exl3Matrix::new(&b.r, trellis, suh, svh)?, &counters)
                   },
                   line: "exl3_linear p=- d=F32[640,1,1,1][4,2560,2560,2560] s0=x s1=trellis s2=suh s3=svh s4=counters \
                          s5=leaf:F32[3072,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 6 rows over two dims, two chunks", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe {
                       let (x, trellis) = (b.t("x", F32, &[384, 3, 2]), b.t("trellis", I16, &[32, 40, 24]));
                       let (suh, svh, counters) = (b.t("suh", F32, &[384]), b.t("svh", F32, &[640]), b.counters(12));
                       exl3_linear(&b.r, x, Exl3Matrix::new(&b.r, trellis, suh, svh)?, &counters)
                   },
                   line: "exl3_linear p=- d=F32[640,6,1,1][4,2560,15360,15360] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[18432,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 8 rows over three dims", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe {
                       let (x, trellis) = (b.t("x", F32, &[384, 2, 2, 2]), b.t("trellis", I16, &[32, 40, 24]));
                       let (suh, svh, counters) = (b.t("suh", F32, &[384]), b.t("svh", F32, &[640]), b.counters(12));
                       exl3_linear(&b.r, x, Exl3Matrix::new(&b.r, trellis, suh, svh)?, &counters)
                   },
                   line: "exl3_linear p=- d=F32[640,8,1,1][4,2560,20480,20480] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[24576,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 2 rows", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 2, [64, 1536, 256]) },
                   line: "exl3_linear p=- d=F32[24576,2,1,1][4,98304,196608,196608] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[196608,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 3 rows, more groups than the block cap", run: Run::Defaults,
                   lks: &[Lk::Exl3Linear], decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 3, [80, 9680, 256]) },
                   line: "exl3_linear p=- d=F32[154880,3,1,1][4,619520,1858560,1858560] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[930816,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 4 rows, one chunk", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 4, [48, 256, 768]) },
                   line: "exl3_linear p=- d=F32[4096,4,1,1][4,16384,65536,65536] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[393216,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear at 5 rows, two uneven chunks", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 5, [32, 40, 24]) },
                   line: "exl3_linear p=- d=F32[640,5,1,1][4,2560,12800,12800] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[18432,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear of K 8 at 1 row, 8192 outputs", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 1, [128, 512, 128]) },
                   line: "exl3_linear p=- d=F32[8192,1,1,1][4,32768,32768,32768] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[65536,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear of K 8 at 2 rows, 4096 inputs", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 2, [128, 128, 256]) },
                   line: "exl3_linear p=- d=F32[2048,2,1,1][4,8192,16384,16384] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[131072,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear of K 8 at 3 rows, a last group in part", run: Run::Defaults,
                   lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 3, [128, 40, 128]) },
                   line: "exl3_linear p=- d=F32[640,3,1,1][4,2560,7680,7680] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[49152,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear of K 8 at 4 rows, one chunk", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 4, [128, 32, 128]) },
                   line: "exl3_linear p=- d=F32[512,4,1,1][4,2048,8192,8192] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[32768,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear of K 8 at 7 rows, two uneven chunks", run: Run::Defaults, lks: &[Lk::Exl3Linear],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear(b, 7, [128, 128, 32]) },
                   line: "exl3_linear p=- d=F32[2048,7,1,1][4,8192,57344,57344] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[65536,1,1,1] v=- n=exl3_linear" },
            Case { what: "exl3_linear_ids, an input a token", run: Run::Defaults,
                   lks: &[Lk::Exl3LinearIds { x_div: 5 }],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear_ids(b, 1) },
                   line: "exl3_linear_ids p=05 d=F32[640,5,3,1][4,2560,12800,38400] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[61440,1,1,1] s6=ids v=- n=exl3_linear_ids" },
            Case { what: "exl3_linear_ids, an input a slot", run: Run::Defaults,
                   lks: &[Lk::Exl3LinearIds { x_div: 1 }],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear_ids(b, 5) },
                   line: "exl3_linear_ids p=01 d=F32[640,5,3,1][4,2560,12800,38400] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[61440,1,1,1] s6=ids v=- n=exl3_linear_ids" },
            Case { what: "exl3_linear_ids at a split its slots decide", run: Run::Defaults,
                   lks: &[Lk::Exl3LinearIds { x_div: 8 }],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe {
                       let (x, ids) = (b.t("x", F32, &[4096, 1, 3]), b.t("ids", I32, &[8, 3]));
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[48, 128, 256, 9]), b.t("suh", F32, &[4096, 9]),
                                                  b.t("svh", F32, &[2048, 9]));
                       let counters = b.counters(100);
                       exl3_linear_ids(&b.r, x, ids, Exl3Stack::new(&b.r, trellis, suh, svh)?, &counters)
                   },
                   line: "exl3_linear_ids p=08 d=F32[2048,8,3,1][4,8192,65536,196608] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[196608,1,1,1] s6=ids v=- n=exl3_linear_ids" },
            Case { what: "exl3_share, 3 tokens of 5", run: Run::Here, lks: &[Lk::Exl3Share], decl: NEW,
                   call: |b| {
                       let ids = b.t("ids", I32, &[5, 3]);
                       exl3_share(&b.r, ids).map(|shared| shared.table())
                   },
                   line: "exl3_share p=- d=I32[4,5,3,1][4,16,80,240] s0=ids v=- n=exl3_share" },
            Case { what: "exl3_share, the most slots", run: Run::Here, lks: &[Lk::Exl3Share], decl: NEW,
                   call: |b| {
                       let ids = b.t("ids", I32, &[8, 32]);
                       exl3_share(&b.r, ids).map(|shared| shared.table())
                   },
                   line: "exl3_share p=- d=I32[4,8,32,1][4,16,128,4096] s0=ids v=- n=exl3_share" },
            Case { what: "exl3_linear_shared, an input a token", run: Run::Defaults,
                   lks: &[Lk::Exl3Share, Lk::Exl3LinearShared { x_div: 5 }],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear_shared(b, 1) },
                   line: "exl3_linear_shared p=05 d=F32[640,5,3,1][4,2560,12800,38400] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[61440,1,1,1] s6=(exl3_share p=- d=I32[4,5,3,1][4,16,80,240] s0=ids \
                          v=- n=exl3_share) v=- n=exl3_linear_shared" },
            Case { what: "exl3_linear_shared, an input a slot", run: Run::Defaults,
                   lks: &[Lk::Exl3Share, Lk::Exl3LinearShared { x_div: 1 }],
                   decl: Decl { eff: &[(4, Eff::Restoring), (5, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { linear_shared(b, 5) },
                   line: "exl3_linear_shared p=01 d=F32[640,5,3,1][4,2560,12800,38400] s0=x s1=trellis s2=suh s3=svh \
                          s4=counters s5=leaf:F32[61440,1,1,1] s6=(exl3_share p=- d=I32[4,5,3,1][4,16,80,240] s0=ids \
                          v=- n=exl3_share) v=- n=exl3_linear_shared" },
            Case { what: "exl3_rot, no scale", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: false, post: false, f16: false }], decl: NEW,
                   call: |b| unsafe { rot(b, false, false, false) },
                   line: "exl3_rot p=- d=F32[256,3,5,7][4,1024,3072,15360] s0=x v=- n=exl3_rot" },
            Case { what: "exl3_rot, no scale, f16", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: false, post: false, f16: true }], decl: NEW,
                   call: |b| unsafe { rot(b, false, false, true) },
                   line: "exl3_rot p=04 d=F16[256,3,5,7][2,512,1536,7680] s0=x v=- n=exl3_rot" },
            Case { what: "exl3_rot, pre, f16", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: true, post: false, f16: true }], decl: NEW,
                   call: |b| unsafe { rot(b, true, false, true) },
                   line: "exl3_rot p=05 d=F16[256,3,5,7][2,512,1536,7680] s0=x s1=pre v=- n=exl3_rot" },
            Case { what: "exl3_rot, pre, f32", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: true, post: false, f16: false }], decl: NEW,
                   call: |b| unsafe { rot(b, true, false, false) },
                   line: "exl3_rot p=01 d=F32[256,3,5,7][4,1024,3072,15360] s0=x s1=pre v=- n=exl3_rot" },
            Case { what: "exl3_rot, post in slot 1", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: false, post: true, f16: false }], decl: NEW,
                   call: |b| unsafe { rot(b, false, true, false) },
                   line: "exl3_rot p=02 d=F32[256,3,5,7][4,1024,3072,15360] s0=x s1=post v=- n=exl3_rot" },
            Case { what: "exl3_rot, pre and post, f16", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: true, post: true, f16: true }], decl: NEW,
                   call: |b| unsafe { rot(b, true, true, true) },
                   line: "exl3_rot p=07 d=F16[256,3,5,7][2,512,1536,7680] s0=x s1=pre s2=post v=- n=exl3_rot" },
            Case { what: "exl3_rot of two chunks of columns", run: Run::Here,
                   lks: &[Lk::Exl3Rot { pre: false, post: false, f16: false }], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[4096, 3]);
                       exl3_rot(&b.r, x, None, None, false)
                   },
                   line: "exl3_rot p=- d=F32[4096,3,1,1][4,16384,49152,49152] s0=x v=- n=exl3_rot" },
            Case { what: "exl3_moe_gemm, an input a token", run: Run::Defaults,
                   lks: &[Lk::Exl3MoeGemm { x_div: 5, v2: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch), (4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { moe(b, 1, 48, 80, true) },
                   line: "exl3_moe_gemm p=0500000001 d=F32[1280,5,3,1][4,5120,25600,76800] s0=x s1=trellis s2=ids \
                          s3=leaf:I32[32,1,1,1] s4=leaf:F16[2880,1,1,1] s5=suh s6=svh v=- n=exl3_moe" },
            Case { what: "exl3_moe_gemm, an input a slot", run: Run::Defaults,
                   lks: &[Lk::Exl3MoeGemm { x_div: 1, v2: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch), (4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { moe(b, 5, 48, 80, true) },
                   line: "exl3_moe_gemm p=0100000001 d=F32[1280,5,3,1][4,5120,25600,76800] s0=x s1=trellis s2=ids \
                          s3=leaf:I32[32,1,1,1] s4=leaf:F16[2880,1,1,1] s5=suh s6=svh v=- n=exl3_moe" },
            Case { what: "exl3_moe_gemm of K 4, which exl3_moe_gemm2 does not take", run: Run::Defaults,
                   lks: &[Lk::Exl3MoeGemm { x_div: 5, v2: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch), (4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { moe(b, 1, 64, 24, true) },
                   line: "exl3_moe_gemm p=0500000001 d=F32[384,5,3,1][4,1536,7680,23040] s0=x s1=trellis s2=ids \
                          s3=leaf:I32[32,1,1,1] s4=leaf:F16[2880,1,1,1] s5=suh s6=svh v=- n=exl3_moe" },
            Case { what: "exl3_moe_gemm of 4,096 slots of 4,096 inputs", run: Run::Defaults,
                   lks: &[Lk::Exl3MoeGemm { x_div: 8, v2: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch), (4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe {
                       let (x, ids) = (b.t("x", F32, &[4096, 1, 512]), b.t("ids", I32, &[8, 512]));
                       let trellis = b.t("trellis", I16, &[48, 128, 256, 288]);
                       let (suh, svh) = (b.t("suh", F32, &[4096, 288]), b.t("svh", F32, &[2048, 288]));
                       exl3_moe_gemm(&b.r, x, ids, Exl3Stack::new(&b.r, trellis, suh, svh)?, true)
                   },
                   line: "exl3_moe_gemm p=0800000001 d=F32[2048,8,512,1][4,8192,65536,33554432] s0=x s1=trellis s2=ids \
                          s3=leaf:I32[4738,1,1,1] s4=leaf:F16[16777216,1,1,1] s5=suh s6=svh v=- n=exl3_moe" },
            Case { what: "exl3_moe_gemm of K 3 without v2, an input a token", run: Run::MoeGemm1,
                   lks: &[Lk::Exl3MoeGemm { x_div: 5, v2: false }],
                   decl: Decl { eff: &[(3, Eff::Scratch), (4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { moe(b, 1, 48, 80, false) },
                   line: "exl3_moe_gemm p=05 d=F32[1280,5,3,1][4,5120,25600,76800] s0=x s1=trellis s2=ids \
                          s3=leaf:I32[32,1,1,1] s4=leaf:F16[2880,1,1,1] s5=suh s6=svh v=- n=exl3_moe" },
            Case { what: "hc_mix below DEC_ROWS rows, split", run: Run::Here,
                   lks: &[Lk::HcMixPart, Lk::HcMixFin { rms_eps: 1e-6, eps: 2e-5, iters: 20 }], decl: NEW,
                   call: |b| unsafe { mix(b, 4096, 5) },
                   line: "hc_mix_fin p=bd378635acc5a73714 d=F32[4116,5,1,1][4,16464,82320,82320] s0=x \
                          s1=(hc_mix_part p=- d=F32[25,5,64,1][4,100,500,32000] s0=x s1=fn v=- n=hc_mix_part) \
                          s2=scale s3=base v=- n=hc_mix" },
            Case { what: "hc_mix at DEC_ROWS rows, split", run: Run::Here,
                   lks: &[Lk::HcMixPart, Lk::HcMixFin { rms_eps: 1e-6, eps: 2e-5, iters: 20 }], decl: NEW,
                   call: |b| unsafe { mix(b, 2048, 8) },
                   line: "hc_mix_fin p=bd378635acc5a73714 d=F32[2068,8,1,1][4,8272,66176,66176] s0=x \
                          s1=(hc_mix_part p=- d=F32[25,8,64,1][4,100,800,51200] s0=x s1=fn v=- n=hc_mix_part) \
                          s2=scale s3=base v=- n=hc_mix" },
            Case { what: "hc_mix past DEC_ROWS rows", run: Run::Here,
                   lks: &[Lk::HcMix { rms_eps: 1e-6, eps: 2e-5, iters: 20 }], decl: NEW,
                   call: |b| unsafe { mix(b, 32, 9) },
                   line: "hc_mix p=bd378635acc5a73714 d=F32[52,9,1,1][4,208,1872,1872] s0=x s1=fn s2=scale s3=base v=- \
                          n=hc_mix" },
            Case { what: "hc_mix of whole blocks of the model's width", run: Run::Here,
                   lks: &[Lk::HcMix { rms_eps: 1e-6, eps: 2e-5, iters: 20 }], decl: NEW,
                   call: |b| unsafe { mix(b, 4096, 64) },
                   line: "hc_mix p=bd378635acc5a73714 d=F32[4116,64,1,1][4,16464,1053696,1053696] s0=x s1=fn s2=scale \
                          s3=base v=- n=hc_mix" },
            Case { what: "hc_mix of a chunk of the model, its last block filled in part", run: Run::Here,
                   lks: &[Lk::HcMix { rms_eps: 1e-6, eps: 2e-5, iters: 20 }], decl: NEW,
                   call: |b| unsafe { mix(b, 4096, 1027) },
                   line: "hc_mix p=bd378635acc5a73714 d=F32[4116,1027,1,1][4,16464,16908528,16908528] s0=x s1=fn \
                          s2=scale s3=base v=- n=hc_mix" },
            Case { what: "exl3_fold", run: Run::Here, lks: &[Lk::Exl3Fold], decl: NEW,
                   call: |b| unsafe {
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[48, 40, 24]), b.t("suh", F32, &[384]),
                                                  b.t("svh", F32, &[640]));
                       exl3_fold(&b.r, Exl3Matrix::new(&b.r, trellis, suh, svh)?)
                   },
                   line: "exl3_fold p=- d=F16[384,640,1,1][2,768,491520,491520] s0=trellis s1=suh s2=svh v=- \
                          n=exl3_fold" },
            Case { what: "exl3_fold_t", run: Run::Here, lks: &[Lk::Exl3FoldT], decl: NEW,
                   call: |b| unsafe {
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[48, 40, 24]), b.t("suh", F32, &[384]),
                                                  b.t("svh", F32, &[640]));
                       exl3_fold_t(&b.r, Exl3Matrix::new(&b.r, trellis, suh, svh)?)
                   },
                   line: "exl3_fold_t p=- d=F16[640,384,1,1][2,1280,491520,491520] s0=trellis s1=suh s2=svh v=- \
                          n=exl3_fold_t" },
            Case { what: "exl3_fold of K 8", run: Run::Here, lks: &[Lk::Exl3Fold], decl: NEW,
                   call: |b| unsafe {
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[128, 40, 24]), b.t("suh", F32, &[384]),
                                                  b.t("svh", F32, &[640]));
                       exl3_fold(&b.r, Exl3Matrix::new(&b.r, trellis, suh, svh)?)
                   },
                   line: "exl3_fold p=- d=F16[384,640,1,1][2,768,491520,491520] s0=trellis s1=suh s2=svh v=- \
                          n=exl3_fold" },
            Case { what: "exl3_fold_t of K 8", run: Run::Here, lks: &[Lk::Exl3FoldT], decl: NEW,
                   call: |b| unsafe {
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[128, 40, 24]), b.t("suh", F32, &[384]),
                                                  b.t("svh", F32, &[640]));
                       exl3_fold_t(&b.r, Exl3Matrix::new(&b.r, trellis, suh, svh)?)
                   },
                   line: "exl3_fold_t p=- d=F16[640,384,1,1][2,1280,491520,491520] s0=trellis s1=suh s2=svh v=- \
                          n=exl3_fold_t" },
            Case { what: "rms_norm over rows of a wider tensor", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[80, 30]);
                       let (x, w) = (b.rows("x", all, &[64, 3, 5, 2], 320, 48), b.t("w", F32, &[16, 4]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[64,3,5,2][4,256,768,3840] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm_gate", run: Run::Here, lks: &[Lk::RmsNorm { eps: 3e-6 }], decl: NEW,
                   call: |b| {
                       let (x, w) = (b.t("x", F32, &[64, 3, 5, 2]), b.t("w", F32, &[16, 4]));
                       let gate = b.t("gate", F32, &[64, 3, 5, 2]);
                       rms_norm_gate(&b.r, x, w, gate, 3e-6)
                   },
                   line: "rms_norm p=9c534936 d=F32[64,3,5,2][4,256,768,3840] s0=x s1=w s2=gate v=- n=rms_norm_gate" },
            Case { what: "rms_norm of one row of a wider tensor", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[80, 3]);
                       let (x, w) = (b.rows("x", all, &[48], 320, 16), b.t("w", F32, &[6, 8]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[48,1,1,1][4,192,192,192] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm over one row a plane of a wider tensor", run: Run::Here,
                   lks: &[Lk::RmsNorm { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[80, 11]);
                       let (x, w) = (b.rows("x", all, &[64, 1, 5, 2], 320, 48), b.t("w", F32, &[16, 4]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[64,1,5,2][4,256,256,1280] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm of rows of 1280 columns", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| {
                       let (x, w) = (b.t("x", F32, &[1280, 3]), b.t("w", F32, &[640, 2]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[1280,3,1,1][4,5120,15360,15360] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm_gate of rows of 1280 columns", run: Run::Here, lks: &[Lk::RmsNorm { eps: 3e-6 }],
                   decl: NEW,
                   call: |b| {
                       let (x, w) = (b.t("x", F32, &[1280, 3]), b.t("w", F32, &[640, 2]));
                       let gate = b.t("gate", F32, &[1280, 3]);
                       rms_norm_gate(&b.r, x, w, gate, 3e-6)
                   },
                   line: "rms_norm p=9c534936 d=F32[1280,3,1,1][4,5120,15360,15360] s0=x s1=w s2=gate v=- \
                          n=rms_norm_gate" },
            Case { what: "kda_gate", run: Run::Here, lks: &[Lk::KdaGate { head_dim: 5, lower: -0.75 }], decl: NEW,
                   call: |b| unsafe {
                       let (x, dt_bias, a) = (b.t("x", F32, &[30, 4, 7, 9]), b.t("dt_bias", F32, &[15, 2]),
                                              b.t("a", F32, &[3, 2]));
                       let fgb = b.t("fgb", F32, &[10, 253]);
                       let beta = b.rows("beta", fgb, &[6, 252], 40, 12);
                       kda_gate(&b.r, x, dt_bias, a, beta, 5, -0.75)
                   },
                   line: "kda_gate p=05000000000040bf d=F32[9072,1,1,1][4,36288,36288,36288] s0=x s1=dt_bias s2=a \
                          s3=beta v=- n=kda_gate" },
            Case { what: "kda_gate over one row, its beta in a wider one", run: Run::Here,
                   lks: &[Lk::KdaGate { head_dim: 5, lower: -0.75 }], decl: NEW,
                   call: |b| unsafe {
                       let (x, dt_bias, a) = (b.t("x", F32, &[30]), b.t("dt_bias", F32, &[15, 2]),
                                              b.t("a", F32, &[3, 2]));
                       let fgb = b.t("fgb", F32, &[10, 2]);
                       let beta = b.rows("beta", fgb, &[6], 40, 12);
                       kda_gate(&b.r, x, dt_bias, a, beta, 5, -0.75)
                   },
                   line: "kda_gate p=05000000000040bf d=F32[36,1,1,1][4,144,144,144] s0=x s1=dt_bias s2=a s3=beta v=- \
                          n=kda_gate" },
            Case { what: "kda_gate of a chunk of the model", run: Run::Here,
                   lks: &[Lk::KdaGate { head_dim: 128, lower: -5.0 }], decl: NEW,
                   call: |b| unsafe {
                       let (x, dt_bias, a) = (b.t("x", F32, &[8192, 1027]), b.t("dt_bias", F32, &[8192]),
                                              b.t("a", F32, &[64]));
                       let fgb = b.t("fgb", F32, &[320, 1027]);
                       let beta = b.rows("beta", fgb, &[64, 1027], 1280, 1024);
                       kda_gate(&b.r, x, dt_bias, a, beta, 128, -5.0)
                   },
                   line: "kda_gate p=800000000000a0c0 d=F32[8478912,1,1,1][4,33915648,33915648,33915648] s0=x \
                          s1=dt_bias s2=a s3=beta v=- n=kda_gate" },
            Case { what: "l2_norm", run: Run::Here, lks: &[Lk::L2Norm { eps: 1e-12 }], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[16, 2, 3, 5]);
                       l2_norm(&b.r, x, 1e-12)
                   },
                   line: "l2_norm p=ccbc8c2b d=F32[16,2,3,5][4,64,128,384] s0=x v=- n=l2_norm" },
            Case { what: "l2_norm_add_eps", run: Run::Here, lks: &[Lk::L2NormAddEps { eps: 2e-6 }], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[16, 2, 3, 5]);
                       l2_norm_add_eps(&b.r, x, 2e-6)
                   },
                   line: "l2_norm_add_eps p=bd370636 d=F32[16,2,3,5][4,64,128,384] s0=x v=- n=l2_norm_add_eps" },
            Case { what: "l2_norm_add_eps of the q and k of a chunk of Qwen4, each key head twice", run: Run::Here,
                   lks: &[Lk::L2NormAddEps { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let conv = b.t("conv", F32, &[8192, 1027]);
                       let qk = b.r.view_4d(conv, [128, 2, 32, 1027], [0, 512, 32768], 0)?;
                       let qk = b.label("qk", qk);
                       l2_norm_add_eps(&b.r, qk, 1e-6)
                   },
                   line: "l2_norm_add_eps p=bd378635 d=F32[128,2,32,1027][4,512,1024,32768] s0=qk v=- \
                          n=l2_norm_add_eps" },
            Case { what: "gdn_gate", run: Run::Here, lks: &[Lk::GdnGate { head_dim: 5 }], decl: NEW,
                   call: |b| {
                       let (dt_bias, a) = (b.t("dt_bias", F32, &[3, 2]), b.t("a", F32, &[2, 3]));
                       let (wide, wider) = (b.t("wide", F32, &[11, 253]), b.t("wider", F32, &[17, 253]));
                       let x = b.rows("x", wide, &[6, 4, 7, 9], 44, 8);
                       let beta = b.rows("beta", wider, &[6, 252], 68, 12);
                       gdn_gate(&b.r, x, dt_bias, a, beta, 5)
                   },
                   line: "gdn_gate p=05 d=F32[9072,1,1,1][4,36288,36288,36288] s0=x s1=dt_bias s2=a s3=beta v=- \
                          n=gdn_gate" },
            Case { what: "gdn_gate over one row", run: Run::Here, lks: &[Lk::GdnGate { head_dim: 5 }], decl: NEW,
                   call: |b| {
                       let (dt_bias, a) = (b.t("dt_bias", F32, &[3, 2]), b.t("a", F32, &[2, 3]));
                       let ab = b.t("ab", F32, &[12]);
                       let (x, beta) = (b.rows("x", ab, &[6], 48, 0), b.rows("beta", ab, &[6], 48, 24));
                       gdn_gate(&b.r, x, dt_bias, a, beta, 5)
                   },
                   line: "gdn_gate p=05 d=F32[36,1,1,1][4,144,144,144] s0=x s1=dt_bias s2=a s3=beta v=- n=gdn_gate" },
            Case { what: "gdn_gate of a chunk of Qwen4", run: Run::Here, lks: &[Lk::GdnGate { head_dim: 128 }],
                   decl: NEW,
                   call: |b| {
                       let (dt_bias, a) = (b.t("dt_bias", F32, &[32]), b.t("a", F32, &[32]));
                       let ab = b.t("ab", F32, &[64, 1027]);
                       let (x, beta) = (b.rows("x", ab, &[32, 1027], 256, 0),
                                        b.rows("beta", ab, &[32, 1027], 256, 128));
                       gdn_gate(&b.r, x, dt_bias, a, beta, 128)
                   },
                   line: "gdn_gate p=80 d=F32[4239456,1,1,1][4,16957824,16957824,16957824] s0=x s1=dt_bias s2=a \
                          s3=beta v=- n=gdn_gate" },
            Case { what: "spread of rows with gaps", run: Run::Here, lks: &[Lk::Spread], decl: NEW,
                   call: |b| {
                       let wide = b.t("wide", F32, &[51, 105]);
                       let x = b.rows("x", wide, &[48, 3, 5, 7], 204, 8);
                       spread(&b.r, x).map(|y| y.tensor())
                   },
                   line: "spread p=- d=F32[48,4,105,1][4,192,768,80640] s0=x v=- n=spread" },
            Case { what: "spread of a chunk of Qwen4", run: Run::Here, lks: &[Lk::Spread], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[2048, 1027]);
                       spread(&b.r, x).map(|y| y.tensor())
                   },
                   line: "spread p=- d=F32[2048,4,1027,1][4,8192,32768,33652736] s0=x v=- n=spread" },
            Case { what: "stream_rows of the last token of Qwen4", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[2048, 4, 1027]);
                       let last = b.r.view_3d(all, [2048, 4, 1], 8192, 32768, 1026 * 32768)?;
                       let x = b.label("x", last);
                       stream_rows(&b.r, x).map(|y| y.tensor())
                   },
                   line: "cont p=- d=F32[2048,4,1,1][4,8192,32768,32768] s0=x v=- n=cont" },
            Case { what: "stream_rows of rows with gaps", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| {
                       let wide = b.t("wide", F32, &[51, 25]);
                       let x = b.strided("x", wide, [48, 4, 5, 1], [204, 1020, 5100]);
                       stream_rows(&b.r, x).map(|y| y.tensor())
                   },
                   line: "cont p=- d=F32[48,4,5,1][4,192,768,3840] s0=x v=- n=cont" },
            Case { what: "gated_residual_read", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 3e-6 }, Lk::GatedResidualUp], decl: NEW,
                   call: |b| {
                       let (x, w) = stream(b, 80, 32, 11, 3e-6)?;
                       gated_residual_read(&b.r, x, &w).map(|(input, _)| input)
                   },
                   line: "gated_residual_up p=- d=F32[80,11,1,1][4,320,3520,3520] s0=x s1=norm s2=up \
                          s3=(gated_residual_down p=9c534936 d=F32[40,11,1,1][4,160,1760,1760] s0=x s1=norm s2=down \
                          s3=inject v=- n=gated_residual_down) v=- n=gated_residual_up" },
            Case { what: "gated_residual_read of one token of Qwen4", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 1e-6 }, Lk::GatedResidualUp], decl: NEW,
                   call: |b| {
                       let (x, w) = stream(b, 2048, 256, 1, 1e-6)?;
                       gated_residual_read(&b.r, x, &w).map(|(input, _)| input)
                   },
                   line: "gated_residual_up p=- d=F32[2048,1,1,1][4,8192,8192,8192] s0=x s1=norm s2=up \
                          s3=(gated_residual_down p=bd378635 d=F32[264,1,1,1][4,1056,1056,1056] s0=x s1=norm s2=down \
                          s3=inject v=- n=gated_residual_down) v=- n=gated_residual_up" },
            Case { what: "gated_residual_read of a chunk of Qwen4", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 1e-6 }, Lk::GatedResidualUp], decl: NEW,
                   call: |b| {
                       let (x, w) = stream(b, 2048, 256, 1027, 1e-6)?;
                       gated_residual_read(&b.r, x, &w).map(|(input, _)| input)
                   },
                   line: "gated_residual_up p=- d=F32[2048,1027,1,1][4,8192,8413184,8413184] s0=x s1=norm s2=up \
                          s3=(gated_residual_down p=bd378635 d=F32[264,1027,1,1][4,1056,1084512,1084512] s0=x \
                          s1=norm s2=down s3=inject v=- n=gated_residual_down) v=- n=gated_residual_up" },
            Case { what: "gated_residual_mix", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 3e-6 }, Lk::GatedResidualUp], decl: NEW,
                   call: |b| {
                       let (x, _) = stream(b, 80, 32, 11, 3e-6)?;
                       let w = mixer(b, 80, 32, 3e-6)?;
                       gated_residual_mix(&b.r, x, &w)
                   },
                   line: "gated_residual_up p=- d=F32[80,11,1,1][4,320,3520,3520] s0=x s1=norm s2=up \
                          s3=(gated_residual_down p=9c534936 d=F32[36,11,1,1][4,144,1584,1584] s0=x s1=norm s2=down \
                          v=- n=gated_residual_down) v=- n=gated_residual_up" },
            Case { what: "gated_residual_read_blas", run: Run::Here, lks: &[
                       Lk::GatedResidualScales { eps: 3e-6 }, Lk::GatedResidualWide, Lk::DenseGemm,
                       Lk::GatedResidualLow, Lk::DenseGemm, Lk::GatedResidualGates], decl: NEW,
                   call: |b| {
                       let (x, w) = stream(b, 272, 32, 11, 3e-6)?;
                       gated_residual_read_blas(&b.r, x, &w).map(|(input, _)| input)
                   },
                   line: "gated_residual_gates p=- d=F32[272,11,1,1][4,1088,11968,11968] s0=x s1=norm \
                          s2=(dense_gemm p=- d=F32[1088,11,1,1][4,4352,47872,47872] s0=up s1=(gated_residual_low \
                          p=- d=F16[32,11,1,1][2,64,704,704] s0=(dense_gemm p=- d=F32[32,11,1,1][4,128,1408,1408] \
                          s0=down s1=(gated_residual_wide p=- d=F16[1088,11,1,1][2,2176,23936,23936] s0=x s1=norm \
                          s2=(gated_residual_scales p=9c534936 d=F32[8,11,1,1][4,32,352,352] s0=x s1=norm s2=inject \
                          v=- n=gated_residual_scales) v=- n=gated_residual_wide) v=- n=dense_gemm) v=- \
                          n=gated_residual_low) v=- n=dense_gemm) s3=(gated_residual_scales p=9c534936 \
                          d=F32[8,11,1,1][4,32,352,352] s0=x s1=norm s2=inject v=- n=gated_residual_scales) v=- \
                          n=gated_residual_gates" },
            Case { what: "gated_residual_read_blas of a chunk of Qwen4", run: Run::Here, lks: &[
                       Lk::GatedResidualScales { eps: 1e-6 }, Lk::GatedResidualWide, Lk::DenseGemm,
                       Lk::GatedResidualLow, Lk::DenseGemm, Lk::GatedResidualGates], decl: NEW,
                   call: |b| {
                       let (x, w) = stream(b, 2048, 256, 1027, 1e-6)?;
                       gated_residual_read_blas(&b.r, x, &w).map(|(input, _)| input)
                   },
                   line: "gated_residual_gates p=- d=F32[2048,1027,1,1][4,8192,8413184,8413184] s0=x s1=norm \
                          s2=(dense_gemm p=- d=F32[8192,1027,1,1][4,32768,33652736,33652736] s0=up \
                          s1=(gated_residual_low p=- d=F16[256,1027,1,1][2,512,525824,525824] s0=(dense_gemm p=- \
                          d=F32[256,1027,1,1][4,1024,1051648,1051648] s0=down s1=(gated_residual_wide p=- \
                          d=F16[8192,1027,1,1][2,16384,16826368,16826368] s0=x s1=norm s2=(gated_residual_scales \
                          p=bd378635 d=F32[8,1027,1,1][4,32,32864,32864] s0=x s1=norm s2=inject v=- \
                          n=gated_residual_scales) v=- n=gated_residual_wide) v=- n=dense_gemm) v=- \
                          n=gated_residual_low) v=- n=dense_gemm) s3=(gated_residual_scales p=bd378635 \
                          d=F32[8,1027,1,1][4,32,32864,32864] s0=x s1=norm s2=inject v=- n=gated_residual_scales) \
                          v=- n=gated_residual_gates" },
            Case { what: "gated_residual_mix_blas", run: Run::Here, lks: &[
                       Lk::GatedResidualScales { eps: 3e-6 }, Lk::GatedResidualWide, Lk::DenseGemm,
                       Lk::GatedResidualLow, Lk::DenseGemm, Lk::GatedResidualGates], decl: NEW,
                   call: |b| {
                       let (x, _) = stream(b, 80, 264, 11, 3e-6)?;
                       let w = mixer(b, 80, 264, 3e-6)?;
                       gated_residual_mix_blas(&b.r, x, &w)
                   },
                   line: "gated_residual_gates p=- d=F32[80,11,1,1][4,320,3520,3520] s0=x s1=norm s2=(dense_gemm \
                          p=- d=F32[320,11,1,1][4,1280,14080,14080] s0=up s1=(gated_residual_low p=- \
                          d=F16[264,11,1,1][2,528,5808,5808] s0=(dense_gemm p=- \
                          d=F32[264,11,1,1][4,1056,11616,11616] s0=down s1=(gated_residual_wide p=- \
                          d=F16[320,11,1,1][2,640,7040,7040] s0=x s1=norm s2=(gated_residual_scales p=9c534936 \
                          d=F32[8,11,1,1][4,32,352,352] s0=x s1=norm s2=down v=- n=gated_residual_scales) v=- \
                          n=gated_residual_wide) v=- n=dense_gemm) v=- n=gated_residual_low) v=- n=dense_gemm) \
                          s3=(gated_residual_scales p=9c534936 d=F32[8,11,1,1][4,32,352,352] s0=x s1=norm s2=down \
                          v=- n=gated_residual_scales) v=- n=gated_residual_gates" },
            Case { what: "gated_residual_write after gated_residual_read_blas", run: Run::Here,
                   lks: &[Lk::GatedResidualScales { eps: 3e-6 }, Lk::GatedResidualWrite], decl: NEW,
                   call: |b| {
                       let ((x, w), out) = (stream(b, 272, 32, 15, 3e-6)?, b.t("out", F32, &[272, 3, 5]));
                       let (_, site) = gated_residual_read_blas(&b.r, x, &w)?;
                       gated_residual_write(&b.r, site, out).map(|y| y.tensor())
                   },
                   line: "gated_residual_write p=- d=F32[272,4,15,1][4,1088,4352,65280] s0=x \
                          s1=(gated_residual_scales p=9c534936 d=F32[8,15,1,1][4,32,480,480] s0=x s1=norm s2=inject \
                          v=- n=gated_residual_scales) s2=out v=- n=gated_residual_write" },
            Case { what: "gated_residual_write", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 3e-6 }, Lk::GatedResidualWrite], decl: NEW,
                   call: |b| {
                       let ((x, w), out) = (stream(b, 272, 32, 15, 3e-6)?, b.t("out", F32, &[272, 3, 5]));
                       let (_, site) = gated_residual_read(&b.r, x, &w)?;
                       gated_residual_write(&b.r, site, out).map(|y| y.tensor())
                   },
                   line: "gated_residual_write p=- d=F32[272,4,15,1][4,1088,4352,65280] s0=x s1=(gated_residual_down \
                          p=9c534936 d=F32[40,15,1,1][4,160,2400,2400] s0=x s1=norm s2=down s3=inject v=- \
                          n=gated_residual_down) s2=out v=- n=gated_residual_write" },
            Case { what: "gated_residual_write of a chunk of Qwen4", run: Run::Here,
                   lks: &[Lk::GatedResidualDown { eps: 1e-6 }, Lk::GatedResidualWrite], decl: NEW,
                   call: |b| {
                       let ((x, w), out) = (stream(b, 2048, 256, 1027, 1e-6)?, b.t("out", F32, &[2048, 1027]));
                       let (_, site) = gated_residual_read(&b.r, x, &w)?;
                       gated_residual_write(&b.r, site, out).map(|y| y.tensor())
                   },
                   line: "gated_residual_write p=- d=F32[2048,4,1027,1][4,8192,32768,33652736] s0=x \
                          s1=(gated_residual_down p=bd378635 d=F32[264,1027,1,1][4,1056,1084512,1084512] s0=x \
                          s1=norm s2=down s3=inject v=- n=gated_residual_down) s2=out v=- n=gated_residual_write" },
            Case { what: "layer_norm", run: Run::Here, lks: &[Lk::LayerNorm { eps: 1e-5 }], decl: NEW,
                   call: |b| {
                       let (x, w, bias) = (b.t("x", F32, &[16, 3, 5, 7]), b.t("w", F32, &[8, 2]),
                                           b.t("b", F32, &[2, 8]));
                       layer_norm(&b.r, x, w, bias, 1e-5)
                   },
                   line: "layer_norm p=acc52737 d=F32[16,3,5,7][4,64,192,960] s0=x s1=w s2=b v=- n=layer_norm" },
            Case { what: "rms_norm_pair", run: Run::Here, lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let (x0, w0) = (b.t("x0", F32, &[20, 6, 7, 9]), b.t("w0", F32, &[4, 5]));
                       let (x1, w1) = (b.t("x1", F32, &[20, 14, 27]), b.t("w1", F32, &[5, 4]));
                       rms_norm_pair(&b.r, x0, w0, x1, w1, 1e-6)
                   },
                   line: "rms_norm_pair p=bd378635 d=F32[40,378,1,1][4,160,60480,60480] s0=x0 s1=w0 s2=x1 s3=w1 v=- \
                          n=rms_norm_pair" },
            Case { what: "rms_norm_pair over rows of two wider tensors", run: Run::Here,
                   lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let (all0, all1) = (b.t("all0", F32, &[24, 7]), b.t("all1", F32, &[28, 7]));
                       let (x0, w0) = (b.rows("x0", all0, &[20, 6], 96, 8), b.t("w0", F32, &[4, 5]));
                       let (x1, w1) = (b.rows("x1", all1, &[20, 6], 112, 12), b.t("w1", F32, &[5, 4]));
                       rms_norm_pair(&b.r, x0, w0, x1, w1, 1e-6)
                   },
                   line: "rms_norm_pair p=bd378635 d=F32[40,6,1,1][4,160,960,960] s0=x0 s1=w0 s2=x1 s3=w1 v=- \
                          n=rms_norm_pair" },
            Case { what: "rms_norm_pair of one row of 1280 columns of wider tensors", run: Run::Here,
                   lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let (all0, all1) = (b.t("all0", F32, &[1300, 2]), b.t("all1", F32, &[1310, 2]));
                       let (x0, w0) = (b.rows("x0", all0, &[1280], 5200, 8), b.t("w0", F32, &[640, 2]));
                       let (x1, w1) = (b.rows("x1", all1, &[1280], 5240, 12), b.t("w1", F32, &[2, 640]));
                       rms_norm_pair(&b.r, x0, w0, x1, w1, 1e-6)
                   },
                   line: "rms_norm_pair p=bd378635 d=F32[2560,1,1,1][4,10240,10240,10240] s0=x0 s1=w0 s2=x1 s3=w1 \
                          v=- n=rms_norm_pair" },
            Case { what: "embed_q8", run: Run::Here, lks: &[Lk::EmbedQ8], decl: NEW,
                   call: |b| unsafe {
                       let (table, ids) = (b.t("table", Q8_0, &[64, 10]), b.t("ids", I32, &[3, 2, 5, 7]));
                       embed_q8(&b.r, table, ids, 4)
                   },
                   line: "embed_q8 p=- d=F32[64,4,210,1][4,256,1024,215040] s0=table s1=ids v=- n=embed_q8" },
            Case { what: "embed_q8 of a whole number of blocks", run: Run::Here, lks: &[Lk::EmbedQ8], decl: NEW,
                   call: |b| unsafe {
                       let (table, ids) = (b.t("table", Q8_0, &[4096, 10]), b.t("ids", I32, &[3]));
                       embed_q8(&b.r, table, ids, 4)
                   },
                   line: "embed_q8 p=- d=F32[4096,4,3,1][4,16384,65536,196608] s0=table s1=ids v=- n=embed_q8" },
            Case { what: "hc_mean", run: Run::Here, lks: &[Lk::HcMean], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[32, 4, 3, 2]);
                       hc_mean(&b.r, x)
                   },
                   line: "hc_mean p=- d=F32[32,6,1,1][4,128,768,768] s0=x v=- n=hc_mean" },
            Case { what: "hc_mean of rows of the model's width", run: Run::Here, lks: &[Lk::HcMean], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[4096, 4, 1027]);
                       hc_mean(&b.r, x)
                   },
                   line: "hc_mean p=- d=F32[4096,1027,1,1][4,16384,16826368,16826368] s0=x v=- n=hc_mean" },
            Case { what: "add", run: Run::Here, lks: &[Lk::Add], decl: NEW,
                   call: |b| {
                       let (x, y) = (b.t("a", F32, &[8, 3, 5, 2]), b.t("b", F32, &[8, 3, 5, 2]));
                       add(&b.r, x, y)
                   },
                   line: "add p=- d=F32[8,3,5,2][4,32,96,480] s0=a s1=b v=- n=add" },
            Case { what: "gather_rows of f16", run: Run::Here, lks: &[Lk::GatherRows], decl: NEW,
                   call: |b| unsafe {
                       let (x, idx) = (b.t("x", F16, &[8, 10]), b.t("idx", I32, &[4, 3, 5, 7]));
                       gather_rows(&b.r, x, idx)
                   },
                   line: "gather_rows p=- d=F32[8,420,1,1][4,32,13440,13440] s0=x s1=idx v=- n=gather_rows" },
            Case { what: "gather_rows of f32 rows of a wider tensor", run: Run::Here, lks: &[Lk::GatherRows], decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[12, 11]);
                       let (x, idx) = (b.rows("x", all, &[8, 10], 48, 16), b.t("idx", I32, &[4, 3]));
                       gather_rows(&b.r, x, idx)
                   },
                   line: "gather_rows p=- d=F32[8,12,1,1][4,32,384,384] s0=x s1=idx v=- n=gather_rows" },
            Case { what: "gather_rows of one f32 row of a wider tensor", run: Run::Here, lks: &[Lk::GatherRows],
                   decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[12, 2]);
                       let (x, idx) = (b.rows("x", all, &[8], 48, 16), b.t("idx", I32, &[5]));
                       gather_rows(&b.r, x, idx)
                   },
                   line: "gather_rows p=- d=F32[8,5,1,1][4,32,160,160] s0=x s1=idx v=- n=gather_rows" },
            Case { what: "gather_rows of more rows than a grid takes", run: Run::Here, lks: &[Lk::GatherRows],
                   decl: NEW,
                   call: |b| unsafe {
                       let (x, idx) = (b.t("x", F16, &[4, 10]), b.t("idx", I32, &[70000]));
                       gather_rows(&b.r, x, idx)
                   },
                   line: "gather_rows p=- d=F32[4,70000,1,1][4,16,1120000,1120000] s0=x s1=idx v=- n=gather_rows" },
            Case { what: "to_f16 of a transpose", run: Run::Here, lks: &[Lk::ToF16], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[3, 8, 2]);
                       let xt = b.transposed("xT", x);
                       to_f16(&b.r, xt)
                   },
                   line: "to_f16 p=- d=F16[8,3,2,1][2,16,48,96] s0=xT v=- n=to_f16" },
            Case { what: "widen", run: Run::Here, lks: &[Lk::Widen], decl: NEW,
                   call: |b| {
                       let y = b.t("y", F16, &[8, 3, 5, 2]);
                       widen(&b.r, y)
                   },
                   line: "widen p=- d=F32[8,3,5,2][4,32,96,480] s0=y v=- n=widen" },
            Case { what: "copy into every other row of two planes", run: Run::Here, lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| {
                       let (a, dst) = (b.t("a", F32, &[24]), b.t("dst", F32, &[10, 6, 5]));
                       let part = b.rows("dst.part", dst, &[4, 3, 2], 80, 52);
                       copy(&b.r, a, part)
                   },
                   line: "copy p=- d=F32[4,3,2,1][4,80,240,480] s0=a s1=dst.part v=dst+52 n=copy" },
            Case { what: "copy of f32 into f16", run: Run::Here, lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| {
                       let (a, dst) = (b.t("a", F32, &[24, 10]), b.t("dst", F16, &[8, 3, 5, 2]));
                       copy(&b.r, a, dst)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=a s1=dst v=dst+0 n=copy" },
            Case { what: "cast to f16", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| {
                       let a = b.t("a", F32, &[8, 3, 5, 2]);
                       cast(&b.r, a, Ty::F16)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=a v=- n=cast" },
            Case { what: "cast to f32", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| {
                       let a = b.t("a", F16, &[8, 3, 5, 2]);
                       cast(&b.r, a, Ty::F32)
                   },
                   line: "copy p=- d=F32[8,3,5,2][4,32,96,480] s0=a v=- n=cast" },
            Case { what: "set_rows at i32 rows", run: Run::Here, lks: &[Lk::SetRows],
                   decl: Decl { eff: &[(0, Eff::OutPart)], out: Out::Alias(0), dst: DstEff::Part },
                   call: |b| unsafe {
                       let (a, rows) = (b.t("cache", F16, &[16, 10, 6, 7]), b.t("rows", F32, &[16, 5, 6, 7]));
                       let idx = b.t("idx", I32, &[5, 3]);
                       set_rows(&b.r, a, rows, idx)
                   },
                   line: "set_rows p=- d=F16[16,10,6,7][2,32,320,1920] s0=cache s1=rows s2=idx v=cache+0 n=set_rows" },
            Case { what: "set_rows at i64 rows", run: Run::Here, lks: &[Lk::SetRows],
                   decl: Decl { eff: &[(0, Eff::OutPart)], out: Out::Alias(0), dst: DstEff::Part },
                   call: |b| unsafe {
                       let (a, rows) = (b.t("cache", F32, &[16, 10, 6, 7]), b.t("rows", F32, &[16, 5, 6, 7]));
                       let idx = b.t("idx", I64, &[5, 3]);
                       set_rows(&b.r, a, rows, idx)
                   },
                   line: "set_rows p=- d=F32[16,10,6,7][4,64,640,3840] s0=cache s1=rows s2=idx v=cache+0 n=set_rows" },
            Case { what: "set_rows of f32 at i32 rows", run: Run::Here, lks: &[Lk::SetRows],
                   decl: Decl { eff: &[(0, Eff::OutPart)], out: Out::Alias(0), dst: DstEff::Part },
                   call: |b| unsafe {
                       let (a, rows) = (b.t("cache", F32, &[16, 10, 6, 7]), b.t("rows", F32, &[16, 5, 6, 7]));
                       let idx = b.t("idx", I32, &[5, 3]);
                       set_rows(&b.r, a, rows, idx)
                   },
                   line: "set_rows p=- d=F32[16,10,6,7][4,64,640,3840] s0=cache s1=rows s2=idx v=cache+0 n=set_rows" },
            Case { what: "set_rows of f16 at i64 rows", run: Run::Here, lks: &[Lk::SetRows],
                   decl: Decl { eff: &[(0, Eff::OutPart)], out: Out::Alias(0), dst: DstEff::Part },
                   call: |b| unsafe {
                       let (a, rows) = (b.t("cache", F16, &[16, 10, 6, 7]), b.t("rows", F32, &[16, 5, 6, 7]));
                       let idx = b.t("idx", I64, &[5, 3]);
                       set_rows(&b.r, a, rows, idx)
                   },
                   line: "set_rows p=- d=F16[16,10,6,7][2,32,320,1920] s0=cache s1=rows s2=idx v=cache+0 n=set_rows" },
            Case { what: "set_rows at i32 rows into a view of a cache", run: Run::Here, lks: &[Lk::SetRows],
                   decl: Decl { eff: &[(0, Eff::OutPart)], out: Out::Alias(0), dst: DstEff::Part },
                   call: |b| unsafe {
                       let cache = b.t("cache", F16, &[24, 40]);
                       let (a, rows) = (b.rows("cache.part", cache, &[16, 10], 48, 96), b.t("rows", F32, &[16, 5]));
                       let idx = b.t("idx", I32, &[5]);
                       set_rows(&b.r, a, rows, idx)
                   },
                   line: "set_rows p=- d=F16[16,10,1,1][2,48,480,480] s0=cache.part s1=rows s2=idx v=cache+96 \
                          n=set_rows" },
            Case { what: "scale", run: Run::Here, lks: &[Lk::Scale { s: 0.125 }], decl: NEW,
                   call: |b| {
                       let a = b.t("a", F32, &[8, 3, 5, 2]);
                       scale(&b.r, a, 0.125)
                   },
                   line: "scale p=0000003e d=F32[8,3,5,2][4,32,96,480] s0=a v=- n=scale" },
            Case { what: "mmv", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| {
                       let (w, x) = (b.t("w", F16, &[16, 6, 3]), b.t("x", F32, &[16, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "mmv of an f32 weight", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| {
                       let (w, x) = (b.t("w", F32, &[16, 6, 3]), b.t("x", F32, &[16, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "mmv of rows of 130, a wider block", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| {
                       let (w, x) = (b.t("w", F16, &[130, 6, 3]), b.t("x", F32, &[130, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "softmax_rows", run: Run::Here, lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 6 }],
                   decl: NEW,
                   call: |b| {
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.t("mask", F32, &[20, 11]));
                       softmax_rows(&b.r, x, mask, 0.0625, 6)
                   },
                   line: "softmax_rows p=0000803d06 d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "softmax_rows under mask rows of a wider tensor", run: Run::Here,
                   lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 6 }], decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[24, 12]);
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.rows("mask", all, &[20, 11], 96, 8));
                       softmax_rows(&b.r, x, mask, 0.0625, 6)
                   },
                   line: "softmax_rows p=0000803d06 d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "softmax_rows under one mask row of a wider tensor", run: Run::Here,
                   lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 60 }], decl: NEW,
                   call: |b| {
                       let all = b.t("all", F32, &[24, 3]);
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.rows("mask", all, &[20], 96, 8));
                       softmax_rows(&b.r, x, mask, 0.0625, 60)
                   },
                   line: "softmax_rows p=0000803d3c d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "cont of an f32 transpose", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[3, 8, 5]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "cont p=- d=F32[8,3,5,1][4,32,96,480] s0=xT v=- n=cont" },
            Case { what: "cont of an f32 permute of its last two dims", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[8, 3, 5]);
                       let xp = b.r.permute(x, [0, 2, 1, 3]).expect("a permute");
                       let xp = b.label("xP", xp);
                       cont(&b.r, xp)
                   },
                   line: "cont p=- d=F32[8,5,3,1][4,32,160,480] s0=xP v=- n=cont" },
            Case { what: "cont of an f32 permute of its last two dims, one row a plane", run: Run::Here,
                   lks: &[Lk::Cont], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[8, 3]);
                       let xp = b.r.permute(x, [0, 2, 1, 3]).expect("a permute");
                       let xp = b.label("xP", xp);
                       cont(&b.r, xp)
                   },
                   line: "cont p=- d=F32[8,1,3,1][4,32,32,96] s0=xP v=- n=cont" },
            Case { what: "cont of an f32 transpose of four dims, a cast", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[3, 8, 5, 2]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F32[8,3,5,2][4,32,96,480] s0=xT v=- n=cast" },
            Case { what: "cont of an f16 transpose, a cast", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F16, &[3, 8, 5, 2]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=xT v=- n=cast" },
            Case { what: "cont of an f16 transpose of three dims, a cast", run: Run::Here, lks: &[Lk::Copy],
                   decl: NEW,
                   call: |b| {
                       let x = b.t("x", F16, &[3, 8, 5]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F16[8,3,5,1][2,16,48,240] s0=xT v=- n=cast" },
            Case { what: "concat_rows", run: Run::Here, lks: &[Lk::ConcatRows], decl: NEW,
                   call: |b| {
                       let (x, y) = (b.t("a", F32, &[8, 2]), b.t("b", F32, &[8, 3]));
                       concat_rows(&b.r, x, y)
                   },
                   line: "concat_rows p=- d=F32[8,5,1,1][4,32,160,160] s0=a s1=b v=- n=concat_rows" },
            Case { what: "sel_expand, the cells", run: Run::Here, lks: &[Lk::SelExpand { mode: 0, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 0, false) },
                   line: "sel_expand p=0000000004 d=I32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos v=- n=sel_cells" },
            Case { what: "sel_expand, the cells, a cbase", run: Run::Here, lks: &[Lk::SelExpand { mode: 0, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 0, true) },
                   line: "sel_expand p=0000000004 d=I32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos s6=cbase v=- n=sel_cells" },
            Case { what: "sel_expand, the mask", run: Run::Here, lks: &[Lk::SelExpand { mode: 1, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 1, false) },
                   line: "sel_expand p=0100000004 d=F32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos v=- n=sel_mask" },
            Case { what: "sel_expand, the mask, a cbase", run: Run::Here, lks: &[Lk::SelExpand { mode: 1, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 1, true) },
                   line: "sel_expand p=0100000004 d=F32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos s6=cbase v=- n=sel_mask" },
            Case { what: "sel_expand, visible", run: Run::Here, lks: &[Lk::SelExpand { mode: 2, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 2, false) },
                   line: "sel_expand p=0200000004 d=F32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos v=- n=sel_valid" },
            Case { what: "sel_expand, visible, a cbase", run: Run::Here, lks: &[Lk::SelExpand { mode: 2, kpool: 4 }],
                   decl: NEW, call: |b| unsafe { sel(b, 2, true) },
                   line: "sel_expand p=0200000004 d=F32[27,315,1,1][4,108,34020,34020] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos s6=cbase v=- n=sel_valid" },
            Case { what: "sel_expand of the model's 512 pools, the cells, a cbase", run: Run::Here,
                   lks: &[Lk::SelExpand { mode: 0, kpool: 4 }], decl: NEW,
                   call: |b| unsafe { sel_model(b, 0, true) },
                   line: "sel_expand p=0000000004 d=I32[2051,1027,1,1][4,8204,8425508,8425508] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos s6=cbase v=- n=sel_cells" },
            Case { what: "sel_expand of the model's 512 pools, the mask", run: Run::Here,
                   lks: &[Lk::SelExpand { mode: 1, kpool: 4 }], decl: NEW,
                   call: |b| unsafe { sel_model(b, 1, false) },
                   line: "sel_expand p=0100000004 d=F32[2051,1027,1,1][4,8204,8425508,8425508] s0=sel s1=pc_i s2=pc_f \
                          s3=tail_i s4=tail_f s5=pos v=- n=sel_mask" },
            Case { what: "gdn_scan", run: Run::Here, lks: &[Lk::GdnScan { kslots: 5 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, k, v) = (b.t("q", F32, &[128, 2, 3]), b.t("k", F32, &[128, 2, 3]),
                                        b.t("v", F32, &[128, 2, 3]));
                       let (g, beta) = (b.t("g", F32, &[128, 6]), b.t("beta", F32, &[1, 6]));
                       let state = b.t("state", F32, &[32768]);
                       gdn_scan(&b.r, q, k, v, g, beta, state, 5)
                   },
                   line: "gdn_scan p=05 d=F32[256,643,1,1][4,1024,658432,658432] s0=q s1=k s2=v s3=g s4=beta s5=state \
                          v=- n=gdn_scan" },
            Case { what: "gdn_scan of a chunk of the model, its v a view, one state kept", run: Run::Here,
                   lks: &[Lk::GdnScan { kslots: 1 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, k, all) = (b.t("q", F32, &[128, 64, 1027]), b.t("k", F32, &[128, 64, 1027]),
                                          b.t("all", F32, &[24576, 1028]));
                       let v = b.strided("v", all, [128, 64, 1027, 1], [640, 98304, 98304 * 1027]);
                       let (g, beta) = (b.t("g", F32, &[128, 64, 1027]), b.t("beta", F32, &[1, 64, 1027]));
                       let state = b.t("state", F32, &[16384, 64]);
                       gdn_scan(&b.r, q, k, v, g, beta, state, 1)
                   },
                   line: "gdn_scan p=01 d=F32[8192,1155,1,1][4,32768,37847040,37847040] s0=q s1=k s2=v s3=g s4=beta \
                          s5=state v=- n=gdn_scan" },
            Case { what: "indexer_pool", run: Run::Here, lks: &[Lk::IndexerPool], decl: NEW,
                   call: |b| unsafe {
                       let (key, gate) = (b.t("key", F16, &[16, 40]), b.t("gate", F16, &[16, 40]));
                       let (ape, cells) = (b.t("ape", F32, &[32, 2]), b.t("cells", I32, &[3, 5, 2, 6]));
                       indexer_pool(&b.r, key, gate, ape, cells)
                   },
                   line: "indexer_pool p=- d=F32[16,45,1,1][4,64,2880,2880] s0=key s1=gate s2=ape s3=cells v=- \
                          n=indexer_pool" },
            Case { what: "indexer_pool of a chunk of the model over rows of wider caches", run: Run::Here,
                   lks: &[Lk::IndexerPool], decl: NEW,
                   call: |b| unsafe {
                       let (keys, gates) = (b.t("keys", F16, &[160, 2049]), b.t("gates", F16, &[160, 2049]));
                       let (key, gate) = (b.rows("key", keys, &[128, 2048], 320, 8),
                                          b.rows("gate", gates, &[128, 2048], 320, 8));
                       let (ape, cells) = (b.t("ape", F32, &[128, 4]), b.t("cells", I32, &[4, 511]));
                       indexer_pool(&b.r, key, gate, ape, cells)
                   },
                   line: "indexer_pool p=- d=F32[128,511,1,1][4,512,261632,261632] s0=key s1=gate s2=ape s3=cells v=- \
                          n=indexer_pool" },
            Case { what: "kda_conv_win", run: Run::Here, lks: &[Lk::KdaConvWin], decl: NEW,
                   call: |b| unsafe {
                       let (win, w) = (b.t("win", F32, &[4, 6, 7]), b.t("w", F32, &[4, 3, 2]));
                       kda_conv_win(&b.r, win, w)
                   },
                   line: "kda_conv_win p=- d=F32[6,7,1,1][4,24,168,168] s0=win s1=w v=- n=kda_conv_win" },
            Case { what: "kda_conv_win of the model's channels", run: Run::Here, lks: &[Lk::KdaConvWin], decl: NEW,
                   call: |b| unsafe {
                       let (win, w) = (b.t("win", F32, &[4, 24576, 8]), b.t("w", F32, &[4, 24576]));
                       kda_conv_win(&b.r, win, w)
                   },
                   line: "kda_conv_win p=- d=F32[24576,8,1,1][4,98304,786432,786432] s0=win s1=w v=- n=kda_conv_win" },
            Case { what: "kda_conv of f16", run: Run::Here, lks: &[Lk::KdaConv], decl: NEW,
                   call: |b| unsafe {
                       let (qkv, state, w) = (b.t("qkv", F16, &[6, 5, 7, 8]), b.t("state", F32, &[9, 2]),
                                              b.t("w", F32, &[4, 3, 2]));
                       kda_conv(&b.r, qkv, state, w)
                   },
                   line: "kda_conv p=- d=F32[6,280,1,1][4,24,6720,6720] s0=qkv s1=state s2=w v=- n=kda_conv" },
            Case { what: "kda_conv of f32, the model's channels", run: Run::Here, lks: &[Lk::KdaConv], decl: NEW,
                   call: |b| unsafe {
                       let (qkv, state, w) = (b.t("qkv", F32, &[24576, 1027]), b.t("state", F32, &[3, 24576]),
                                              b.t("w", F32, &[4, 24576]));
                       kda_conv(&b.r, qkv, state, w)
                   },
                   line: "kda_conv p=- d=F32[24576,1027,1,1][4,98304,100958208,100958208] s0=qkv s1=state s2=w v=- \
                          n=kda_conv" },
            Case { what: "kda_keep", run: Run::Here, lks: &[Lk::KdaKeep { end: 2 }],
                   decl: Decl { eff: &[(2, Eff::Order)], ..NEW },
                   call: |b| unsafe {
                       let (qkv, state, after) = (b.t("qkv", F32, &[6, 5, 7, 8]), b.t("state", F32, &[18]),
                                                  b.t("after", F32, &[9]));
                       kda_keep(&b.r, qkv, state, after, 2)
                   },
                   line: "kda_keep p=02 d=F32[3,6,1,1][4,12,72,72] s0=qkv s1=state s2=after v=- n=kda_keep" },
            Case { what: "kda_keep of f16", run: Run::Here, lks: &[Lk::KdaKeep { end: 4 }],
                   decl: Decl { eff: &[(2, Eff::Order)], ..NEW },
                   call: |b| unsafe {
                       let (qkv, state, after) = (b.t("qkv", F16, &[6, 5]), b.t("state", F32, &[18]),
                                                  b.t("after", F32, &[9]));
                       kda_keep(&b.r, qkv, state, after, 4)
                   },
                   line: "kda_keep p=04 d=F32[3,6,1,1][4,12,72,72] s0=qkv s1=state s2=after v=- n=kda_keep" },
            Case { what: "kda_keep of the model's channels, to the last row", run: Run::Here,
                   lks: &[Lk::KdaKeep { end: 5 }], decl: Decl { eff: &[(2, Eff::Order)], ..NEW },
                   call: |b| unsafe {
                       let (qkv, state, after) = (b.t("qkv", F32, &[24576, 5]), b.t("state", F32, &[3, 24576]),
                                                  b.t("after", F32, &[9]));
                       kda_keep(&b.r, qkv, state, after, 5)
                   },
                   line: "kda_keep p=05 d=F32[3,24576,1,1][4,12,294912,294912] s0=qkv s1=state s2=after v=- \
                          n=kda_keep" },
            Case { what: "hc_post of f16", run: Run::Here, lks: &[Lk::HcPost], decl: NEW,
                   call: |b| unsafe {
                       let (x, residual) = (b.t("x", F16, &[32, 3]), b.t("residual", F32, &[32, 5, 3]));
                       let (post, comb) = (b.t("post", F32, &[5, 3]), b.t("comb", F32, &[5, 5, 3]));
                       hc_post(&b.r, x, residual, post, comb)
                   },
                   line: "hc_post p=- d=F32[32,5,3,1][4,128,640,1920] s0=x s1=residual s2=post s3=comb v=- n=hc_post" },
            Case { what: "hc_post of f32, each source at strides of its own", run: Run::Here, lks: &[Lk::HcPost],
                   decl: NEW,
                   call: |b| unsafe {
                       let (xs, posts) = (b.t("xs", F32, &[4100, 1027]), b.t("posts", F32, &[9, 1027]));
                       let x = b.rows("x", xs, &[4096, 1027], 16400, 8);
                       let residual = b.t("residual", F32, &[4096, 4, 1027]);
                       let (post, comb) = (b.rows("post", posts, &[4, 1027], 36, 8), b.t("comb", F32, &[4, 4, 1027]));
                       let comb = b.transposed("combT", comb);
                       hc_post(&b.r, x, residual, post, comb)
                   },
                   line: "hc_post p=- d=F32[4096,4,1027,1][4,16384,65536,67305472] s0=x s1=residual s2=post s3=combT \
                          v=- n=hc_post" },
            Case { what: "moe_router, the ids", run: Run::Here,
                   lks: &[Lk::MoeRouter { n_used: 8, clamp: 30.5, scale: 2.5 }], decl: NEW,
                   call: |b| unsafe {
                       let (logits, bias) = (b.t("logits", F32, &[288, 3, 2, 5]), b.t("bias", F32, &[288]));
                       moe_router(&b.r, logits, bias, 8, 30.5, 2.5, true)
                   },
                   line: "moe_router p=080000000000f44100002040 d=I32[8,30,1,1][4,32,960,960] s0=logits s1=bias v=- \
                          n=moe_router_ids" },
            Case { what: "moe_router, the weights", run: Run::Here,
                   lks: &[Lk::MoeRouter { n_used: 8, clamp: 30.5, scale: 2.5 }], decl: NEW,
                   call: |b| unsafe {
                       let (logits, bias) = (b.t("logits", F32, &[288, 3, 2, 5]), b.t("bias", F32, &[288]));
                       moe_router(&b.r, logits, bias, 8, 30.5, 2.5, false)
                   },
                   line: "moe_router p=080000000000f44100002040 d=F32[1,8,30,1][4,4,32,960] s0=logits s1=bias v=- \
                          n=moe_router_w" },
            Case { what: "moe_combine", run: Run::Here, lks: &[Lk::MoeCombine], decl: NEW,
                   call: |b| unsafe {
                       let (d, w, s) = (b.t("d", F32, &[16, 4, 3, 2]), b.t("w", F32, &[24]), b.t("s", F32, &[96]));
                       moe_combine(&b.r, d, w, s)
                   },
                   line: "moe_combine p=- d=F32[16,6,1,1][4,64,384,384] s0=d s1=w s2=s v=- n=moe_combine" },
            Case { what: "moe_combine of a whole number of blocks", run: Run::Here, lks: &[Lk::MoeCombine], decl: NEW,
                   call: |b| unsafe {
                       let (d, w, s) = (b.t("d", F32, &[128, 4, 8]), b.t("w", F32, &[32]), b.t("s", F32, &[1024]));
                       moe_combine(&b.r, d, w, s)
                   },
                   line: "moe_combine p=- d=F32[128,8,1,1][4,512,4096,4096] s0=d s1=w s2=s v=- n=moe_combine" },
            Case { what: "swiglu of f16", run: Run::Here, lks: &[Lk::Swiglu { limit: 7.0 }], decl: NEW,
                   call: |b| {
                       let (g, u) = (b.t("g", F16, &[16, 3, 5, 2]), b.t("u", F16, &[16, 3, 5, 2]));
                       swiglu(&b.r, g, u, 7.0)
                   },
                   line: "swiglu p=0000e040 d=F16[16,3,5,2][2,32,96,480] s0=g s1=u v=- n=swiglu" },
            Case { what: "swiglu of f32", run: Run::Here, lks: &[Lk::Swiglu { limit: 7.0 }], decl: NEW,
                   call: |b| {
                       let (g, u) = (b.t("g", F32, &[16, 3, 5, 2]), b.t("u", F32, &[16, 3, 5, 2]));
                       swiglu(&b.r, g, u, 7.0)
                   },
                   line: "swiglu p=0000e040 d=F32[16,3,5,2][4,64,192,960] s0=g s1=u v=- n=swiglu" },
            Case { what: "dense_gemm", run: Run::Here, lks: &[Lk::DenseGemm], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (b.t("w", F16, &[16, 8]), b.t("x", F16, &[16, 3, 5, 2]));
                       dense_gemm(&b.r, w, x)
                   },
                   line: "dense_gemm p=- d=F32[8,3,5,2][4,32,96,480] s0=w s1=x v=- n=dense_gemm" },
            Case { what: "dense_gemm_rb, TN, f16", run: Run::Here, lks: &[Lk::DenseGemmRb { nn: false, f32acc: false }],
                   decl: NEW, call: |b| unsafe { rb(b, false, false) },
                   line: "dense_gemm_rb p=- d=F16[8,3,5,2][2,16,48,240] s0=w s1=x v=- n=dense_gemm_rb" },
            Case { what: "dense_gemm_rb, TN, f32", run: Run::Here, lks: &[Lk::DenseGemmRb { nn: false, f32acc: true }],
                   decl: NEW, call: |b| unsafe { rb(b, false, true) },
                   line: "dense_gemm_rb p=0001 d=F16[8,3,5,2][2,16,48,240] s0=w s1=x v=- n=dense_gemm_rb" },
            Case { what: "dense_gemm_rb, NN, f16", run: Run::Here, lks: &[Lk::DenseGemmRb { nn: true, f32acc: false }],
                   decl: NEW, call: |b| unsafe { rb(b, true, false) },
                   line: "dense_gemm_rb p=01 d=F16[8,3,5,2][2,16,48,240] s0=w s1=x v=- n=dense_gemm_rb" },
            Case { what: "dense_gemm_rb, NN, f32", run: Run::Here, lks: &[Lk::DenseGemmRb { nn: true, f32acc: true }],
                   decl: NEW, call: |b| unsafe { rb(b, true, true) },
                   line: "dense_gemm_rb p=0101 d=F16[8,3,5,2][2,16,48,240] s0=w s1=x v=- n=dense_gemm_rb" },
            Case { what: "dense_gemm of a chunk of the model", run: Run::Here, lks: &[Lk::DenseGemm], decl: NEW,
                   call: |b| unsafe { product(b, dense_gemm, F16, &[4096, 2048], &[4096, 1027]) },
                   line: "dense_gemm p=- d=F32[2048,1027,1,1][4,8192,8413184,8413184] s0=a s1=b v=- n=dense_gemm" },
            Case { what: "dense_gemm of the head", run: Run::Here, lks: &[Lk::DenseGemm], decl: NEW,
                   call: |b| unsafe { product(b, dense_gemm, F16, &[4096, 154880], &[4096, 1027]) },
                   line: "dense_gemm p=- d=F32[154880,1027,1,1][4,619520,636247040,636247040] s0=a s1=b v=- \
                          n=dense_gemm" },
            Case { what: "dense_gemm_rb of a chunk of the model, NN, f32", run: Run::Here,
                   lks: &[Lk::DenseGemmRb { nn: true, f32acc: true }], decl: NEW,
                   call: |b| unsafe {
                       product(b, |r, w, x| dense_gemm_rb(r, w, x, true, true), F16, &[4096, 2048], &[2048, 1027])
                   },
                   line: "dense_gemm_rb p=0101 d=F16[4096,1027,1,1][2,8192,8413184,8413184] s0=a s1=b v=- \
                          n=dense_gemm_rb" },
            Case { what: "dense_gemm_rb of a chunk of the model, TN, f16", run: Run::Here,
                   lks: &[Lk::DenseGemmRb { nn: false, f32acc: false }], decl: NEW,
                   call: |b| unsafe {
                       product(b, |r, w, x| dense_gemm_rb(r, w, x, false, false), F16, &[12288, 4096], &[12288, 1027])
                   },
                   line: "dense_gemm_rb p=- d=F16[4096,1027,1,1][2,8192,8413184,8413184] s0=a s1=b v=- \
                          n=dense_gemm_rb" },
            Case { what: "dense_gemm_rb of the head, NN, f16", run: Run::Here,
                   lks: &[Lk::DenseGemmRb { nn: true, f32acc: false }], decl: NEW,
                   call: |b| unsafe {
                       product(b, |r, w, x| dense_gemm_rb(r, w, x, true, false), F16, &[154880, 4096], &[4096, 1027])
                   },
                   line: "dense_gemm_rb p=01 d=F16[154880,1027,1,1][2,309760,318123520,318123520] s0=a s1=b v=- \
                          n=dense_gemm_rb" },
            Case { what: "sgemm of a token's keys by its queries", run: Run::Here, lks: &[Lk::Sgemm], decl: NEW,
                   call: |b| unsafe { product(b, sgemm, F32, &[512, 2051], &[512, 64]) },
                   line: "sgemm p=- d=F32[2051,64,1,1][4,8204,525056,525056] s0=a s1=b v=- n=sgemm" },
            Case { what: "sgemm of the values of 4 tokens", run: Run::Here, lks: &[Lk::Sgemm], decl: NEW,
                   call: |b| unsafe { product(b, sgemm, F32, &[2051, 512, 4], &[2051, 64, 4]) },
                   line: "sgemm p=- d=F32[512,64,4,1][4,2048,131072,524288] s0=a s1=b v=- n=sgemm" },
            Case { what: "sgemm of the router over a chunk", run: Run::Here, lks: &[Lk::Sgemm], decl: NEW,
                   call: |b| unsafe { product(b, sgemm, F32, &[4096, 288], &[4096, 1027]) },
                   line: "sgemm p=- d=F32[288,1027,1,1][4,1152,1183104,1183104] s0=a s1=b v=- n=sgemm" },
            Case { what: "sgemm of one batch, its dim 3 at a stride of its own", run: Run::Here, lks: &[Lk::Sgemm],
                   decl: NEW,
                   call: |b| unsafe {
                       let a = apart(b, "a", F32, [32, 40, 1, 1], [192, 7680, 15360]);
                       let x = apart(b, "b", F32, [32, 9, 1, 1], [144, 1296, 5184]);
                       sgemm(&b.r, a, x)
                   },
                   line: "sgemm p=- d=F32[40,9,1,1][4,160,1440,1440] s0=a s1=b v=- n=sgemm" },
            Case { what: "sgemm of 3 batches, rows and batches apart", run: Run::Here, lks: &[Lk::Sgemm], decl: NEW,
                   call: |b| unsafe {
                       let a = apart(b, "a", F32, [32, 40, 3, 1], [192, 8640, 25920]);
                       let x = apart(b, "b", F32, [32, 9, 3, 1], [144, 1584, 4752]);
                       sgemm(&b.r, a, x)
                   },
                   line: "sgemm p=- d=F32[40,9,3,1][4,160,1440,4320] s0=a s1=b v=- n=sgemm" },
            Case { what: "hgemm of one head over a chunk", run: Run::Here, lks: &[Lk::Hgemm], decl: NEW,
                   call: |b| unsafe { product(b, hgemm, F16, &[128, 8192], &[128, 1027]) },
                   line: "hgemm p=- d=F16[8192,1027,1,1][2,16384,16826368,16826368] s0=a s1=b v=- n=hgemm" },
            Case { what: "hgemm of 64 heads over a chunk", run: Run::Here, lks: &[Lk::Hgemm], decl: NEW,
                   call: |b| unsafe { product(b, hgemm, F16, &[512, 256, 64], &[512, 1027, 64]) },
                   line: "hgemm p=- d=F16[256,1027,64,1][2,512,525824,33652736] s0=a s1=b v=- n=hgemm" },
            Case { what: "hgemm of one head, its dim 3 at a stride of its own", run: Run::Here, lks: &[Lk::Hgemm],
                   decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (apart(b, "a", F16, [32, 40, 1, 1], [96, 3840, 7680]), b.t("b", F16, &[32, 9]));
                       hgemm(&b.r, w, x)
                   },
                   line: "hgemm p=- d=F16[40,9,1,1][2,80,720,720] s0=a s1=b v=- n=hgemm" },
            Case { what: "hgemm of 3 heads, rows and heads apart", run: Run::Here, lks: &[Lk::Hgemm], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (apart(b, "a", F16, [32, 40, 3, 1], [96, 4320, 12960]), b.t("b", F16, &[32, 9, 3]));
                       hgemm(&b.r, w, x)
                   },
                   line: "hgemm p=- d=F16[40,9,3,1][2,80,720,2160] s0=a s1=b v=- n=hgemm" },
            Case { what: "mm_f16 over a chunk", run: Run::Here, lks: &[Lk::ToF16, Lk::Hgemm, Lk::Widen], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (b.t("w", F16, &[192, 4096]), b.t("x", F32, &[192, 1027]));
                       mm_f16(&b.r, w, x)
                   },
                   line: "widen p=- d=F32[4096,1027,1,1][4,16384,16826368,16826368] s0=(hgemm p=- \
                          d=F16[4096,1027,1,1][2,8192,8413184,8413184] s0=w s1=(to_f16 p=- \
                          d=F16[192,1027,1,1][2,384,394368,394368] s0=x v=- n=to_f16) v=- n=hgemm) v=- n=widen" },
            Case { what: "exl3_moe_gu", run: Run::Here, lks: &[Lk::Exl3MoeGu { n_used: 5 }],
                   decl: Decl { eff: &[(8, Eff::Out), (9, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { gu(b).map(|g| g.gu()) },
                   line: "exl3_moe_gu p=05 d=F32[1536,5,15,1][4,6144,30720,460800] s0=x s1=ids s2=gate s3=up \
                          s4=gate.suh s5=up.suh s6=gate.svh s7=up.svh s8=leaf:I32[91,1,1,1] s9=leaf:F16[57600,1,1,1] \
                          v=- n=exl3_moe_gu" },
            Case { what: "exl3_moe_down within exl3_moe_gu's output", run: Run::Here,
                   lks: &[Lk::Exl3MoeDown { limit: 6.5 }],
                   decl: Decl { eff: &[(0, Eff::InOut), (6, Eff::Scratch)], out: Out::Within(0), dst: DstEff::Full },
                   call: |b| unsafe {
                       let g = gu(b)?;
                       let gu = b.label("gu", g.gu());
                       b.label("gu.meta", b.r.src(gu, 8).expect("gu's meta"));
                       b.label("gu.a16", b.r.src(gu, 9).expect("gu's a16"));
                       let (trellis, suh, svh) = (b.t("trellis", I16, &[32, 96, 48, 6]), b.t("suh", F32, &[768, 6]),
                                                  b.t("svh", F32, &[1536, 6]));
                       exl3_moe_down(&b.r, g, Exl3Stack::new(&b.r, trellis, suh, svh)?, 6.5)
                   },
                   line: "exl3_moe_down p=0000d040 d=F32[1536,5,15,1][4,6144,30720,460800] s0=gu s1=ids \
                          s2=trellis s3=suh s4=svh s5=gu.meta s6=gu.a16 v=gu+0 n=exl3_moe_down" },
            Case { what: "exl3_moe_gu of a chunk of the model", run: Run::Here, lks: &[Lk::Exl3MoeGu { n_used: 8 }],
                   decl: Decl { eff: &[(8, Eff::Out), (9, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { gu_model(b).map(|g| g.gu()) },
                   line: "exl3_moe_gu p=08 d=F32[4096,8,2048,1][4,16384,131072,268435456] s0=x s1=ids s2=gate s3=up \
                          s4=gate.suh s5=up.suh s6=gate.svh s7=up.svh s8=leaf:I32[17218,1,1,1] \
                          s9=leaf:F16[67108864,1,1,1] v=- n=exl3_moe_gu" },
            Case { what: "exl3_moe_down of a chunk of the model", run: Run::Here,
                   lks: &[Lk::Exl3MoeDown { limit: 6.5 }],
                   decl: Decl { eff: &[(0, Eff::InOut), (6, Eff::Scratch)], out: Out::Within(0), dst: DstEff::Full },
                   call: |b| unsafe {
                       let g = gu_model(b)?;
                       b.label("gu", g.gu());
                       b.label("gu.meta", g.meta());
                       b.label("gu.a16", g.a16());
                       let trellis = b.t("trellis", I16, &[32, 256, 128, 288]);
                       let (suh, svh) = (b.t("suh", F32, &[2048, 288]), b.t("svh", F32, &[4096, 288]));
                       exl3_moe_down(&b.r, g, Exl3Stack::new(&b.r, trellis, suh, svh)?, 6.5)
                   },
                   line: "exl3_moe_down p=0000d040 d=F32[4096,8,2048,1][4,16384,131072,268435456] s0=gu s1=ids \
                          s2=trellis s3=suh s4=svh s5=gu.meta s6=gu.a16 v=gu+0 n=exl3_moe_down" },
            Case { what: "sparse_attn", run: Run::Here, lks: &[Lk::SparseAttn { scale: 0.04, layer: 2 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, kv) = (b.t("q", F32, &[512, 64, 3, 5]), b.t("kv", F16, &[512, 100]));
                       let (cells, mask) = (b.t("cells", I32, &[20, 3]), b.t("mask", F32, &[20, 3]));
                       sparse_attn(&b.r, q, kv, cells, mask, 0.04, 2)
                   },
                   line: "sparse_attn p=0ad7233d02 d=F32[512,64,3,1][4,2048,131072,393216] s0=q s1=kv s2=cells s3=mask \
                          v=- n=" },
            Case { what: "sparse_attn of a chunk of the model", run: Run::Here,
                   lks: &[Lk::SparseAttn { scale: 0.04, layer: 21 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, kv) = (b.t("q", F32, &[512, 64, 2048]), b.t("kv", F16, &[512, 131072]));
                       let (cells, mask) = (b.t("cells", I32, &[2051, 2048]), b.t("mask", F32, &[2051, 2048]));
                       sparse_attn(&b.r, q, kv, cells, mask, 0.04, 21)
                   },
                   line: "sparse_attn p=0ad7233d15 d=F32[512,64,2048,1][4,2048,131072,268435456] s0=q s1=kv s2=cells \
                          s3=mask v=- n=" },
            Case { what: "sparse_attn_wmma, its query cast", run: Run::Here,
                   lks: &[Lk::Copy, Lk::SparseAttnWmma { scale: 0.04, layer: 7 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, kv) = (b.t("q", F32, &[512, 64, 3, 5]), b.t("kv", F16, &[512, 100]));
                       let (cells, mask) = (b.t("cells", I32, &[20, 3]), b.t("mask", F32, &[20, 3]));
                       sparse_attn_wmma(&b.r, q, kv, cells, mask, 0.04, 7)
                   },
                   line: "sparse_attn_wmma p=0ad7233d07 d=F32[512,64,3,1][4,2048,131072,393216] s0=(copy p=- \
                          d=F16[512,64,3,5][2,1024,65536,196608] s0=q v=- n=cast) s1=kv s2=cells s3=mask v=- n=" },
            Case { what: "sparse_attn_wmma of a chunk of the model", run: Run::Here,
                   lks: &[Lk::Copy, Lk::SparseAttnWmma { scale: 0.04, layer: 21 }], decl: NEW,
                   call: |b| unsafe {
                       let (q, kv) = (b.t("q", F32, &[512, 64, 2048]), b.t("kv", F16, &[512, 131072]));
                       let (cells, mask) = (b.t("cells", I32, &[2051, 2048]), b.t("mask", F32, &[2051, 2048]));
                       sparse_attn_wmma(&b.r, q, kv, cells, mask, 0.04, 21)
                   },
                   line: "sparse_attn_wmma p=0ad7233d15 d=F32[512,64,2048,1][4,2048,131072,268435456] s0=(copy p=- \
                          d=F16[512,64,2048,1][2,1024,65536,134217728] s0=q v=- n=cast) s1=kv s2=cells s3=mask v=- \
                          n=" },
            Case { what: "sparse_attn_split, one piece", run: Run::Here,
                   lks: &[Lk::SparseAttnSplit { scale: 0.04, layer: 7 }],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { attention_split(b, 20, 2, 100, 7) },
                   line: "sparse_attn_split p=0ad7233d07 d=F32[512,2,64,1][4,2048,4096,262144] s0=q s1=kv s2=cells \
                          s3=mask s4=leaf:F32[65792,1,1,1] v=- n=sparse_attn_split" },
            Case { what: "sparse_attn_split of a round of the model", run: Run::Here,
                   lks: &[Lk::SparseAttnSplit { scale: 0.04, layer: 21 }],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { attention_split(b, 2051, 3, 131072, 21) },
                   line: "sparse_attn_split p=0ad7233d15 d=F32[512,3,64,1][4,2048,6144,393216] s0=q s1=kv s2=cells \
                          s3=mask s4=leaf:F32[986880,1,1,1] v=- n=sparse_attn_split" },
            Case { what: "kda_win", run: Run::Here, lks: &[Lk::KdaWin { entries: 8 }],
                   decl: Decl { dst: DstEff::Part, ..NEW },
                   call: |b| unsafe {
                       let (qkv, win, desc) = (b.t("qkv", F32, &[10, 7]), b.t("win", F32, &[2, 10, 6]),
                                               b.t("desc", I32, &[4, 8]));
                       kda_win(&b.r, qkv, win, desc, 8)
                   },
                   line: "kda_win p=08 d=F32[3,10,7,1][4,12,120,840] s0=qkv s1=win s2=desc v=- n=kda_win" },
            Case { what: "kda_win of two lanes of the model's channels", run: Run::Here,
                   lks: &[Lk::KdaWin { entries: 2 }], decl: Decl { dst: DstEff::Part, ..NEW },
                   call: |b| unsafe {
                       let (qkv, win, desc) = (b.t("qkv", F32, &[24576, 8]), b.t("win", F32, &[3, 24576, 2]),
                                               b.t("desc", I32, &[4, 8]));
                       kda_win(&b.r, qkv, win, desc, 2)
                   },
                   line: "kda_win p=02 d=F32[4,24576,8,1][4,16,393216,3145728] s0=qkv s1=win s2=desc v=- n=kda_win" },
            Case { what: "kda_scan, its planes", run: Run::Here,
                   lks: &[Lk::KdaScan { entries: 8, layer: 0, variant: 0 }],
                   decl: Decl { eff: &[(5, Eff::InOut), (6, Eff::OutPart)], out: Out::New, dst: DstEff::Part },
                   call: |b| unsafe {
                       let state = b.t("state", F32, &[32768, 4]);
                       let planes = b.t("planes", F32, &[32768, 6]);
                       scan(b, state, planes, 0)
                   },
                   line: "kda_scan p=08 d=F32[128,2,3,1][4,512,1024,3072] s0=q s1=k s2=v s3=g s4=beta s5=state \
                          s6=planes s7=desc v=- n=kda_scan" },
            Case { what: "kda_scan, a mutant, the state its planes", run: Run::Here,
                   lks: &[Lk::KdaScan { entries: 8, layer: 0, variant: 5 }],
                   decl: Decl { eff: &[(5, Eff::InOut), (6, Eff::OutPart)], out: Out::New, dst: DstEff::Part },
                   call: |b| unsafe {
                       let state = b.t("state", F32, &[32768, 4]);
                       scan(b, state, state, 5)
                   },
                   line: "kda_scan p=080000000000000005 d=F32[128,2,3,1][4,512,1024,3072] s0=q s1=k s2=v s3=g s4=beta \
                          s5=state s6=state s7=desc v=- n=kda_scan" },
            Case { what: "kda_scan of one row of the model, its v a view, the state its planes", run: Run::Here,
                   lks: &[Lk::KdaScan { entries: 1, layer: 44, variant: 0 }],
                   decl: Decl { eff: &[(5, Eff::InOut), (6, Eff::OutPart)], out: Out::New, dst: DstEff::Part },
                   call: |b| unsafe {
                       let (q, k, all) = (b.t("q", F32, &[128, 64]), b.t("k", F32, &[128, 64]),
                                          b.t("all", F32, &[24576]));
                       let v = b.strided("v", all, [128, 64, 1, 1], [512, 98304, 98304]);
                       let (g, beta, desc) = (b.t("g", F32, &[128, 64]), b.t("beta", F32, &[64]),
                                              b.t("desc", I32, &[4, 8]));
                       let state = b.t("state", F32, &[1 << 20, 2]);
                       kda_scan(&b.r, q, k, v, g, beta, state, state, desc, 1, 44, 0)
                   },
                   line: "kda_scan p=010000002c d=F32[128,64,1,1][4,512,32768,32768] s0=q s1=k s2=v s3=g s4=beta \
                          s5=state s6=state s7=desc v=- n=kda_scan" },
            Case { what: "kda_put", run: Run::Here, lks: &[Lk::KdaPut { entries: 8, state_len: 16, restore: false }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::Order), (2, Eff::Order)], out: Out::New,
                                dst: DstEff::Unwritten },
                   call: |b| unsafe { put(b, false) },
                   line: "kda_put p=0800000010 d=F32[1,1,1,1][4,4,4,4] s0=win s1=state s2=planes s3=conv_in s4=desc \
                          v=- n=kda_put" },
            Case { what: "kda_put, restoring", run: Run::Here,
                   lks: &[Lk::KdaPut { entries: 8, state_len: 16, restore: true }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::OutPart)], out: Out::New, dst: DstEff::Unwritten },
                   call: |b| unsafe { put(b, true) },
                   line: "kda_put p=080000001000000001 d=F32[1,1,1,1][4,4,4,4] s0=win s1=state s2=planes s3=conv_in \
                          s4=desc v=- n=kda_put" },
            Case { what: "kda_put of two of the model's lanes", run: Run::Here,
                   lks: &[Lk::KdaPut { entries: 2, state_len: 1 << 20, restore: false }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::Order), (2, Eff::Order)], out: Out::New,
                                dst: DstEff::Unwritten },
                   call: |b| unsafe { put_model(b, false) },
                   line: "kda_put p=02000000000010 d=F32[1,1,1,1][4,4,4,4] s0=win s1=state s2=planes s3=conv_in \
                          s4=desc v=- n=kda_put" },
            Case { what: "kda_put of two of the model's lanes, restoring", run: Run::Here,
                   lks: &[Lk::KdaPut { entries: 2, state_len: 1 << 20, restore: true }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::OutPart)], out: Out::New, dst: DstEff::Unwritten },
                   call: |b| unsafe { put_model(b, true) },
                   line: "kda_put p=020000000000100001 d=F32[1,1,1,1][4,4,4,4] s0=win s1=state s2=planes s3=conv_in \
                          s4=desc v=- n=kda_put" },
            Case { what: "lid at decode, the model's 32,768 pools", run: Run::Here, lks: &[Lk::Lid(WIDE)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 2, 32768, &[1, 2], &[2], false) },
                   line: "lid p=18000000010000000b000000010000000080 d=I32[24,2,1,1][4,96,192,192] s0=q s1=cache s2=w \
                          s3=pos s4=leaf:F32[65536,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at decode, 15 queries", run: Run::Here, lks: &[Lk::Lid(DECODE)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 15, 300, &[3, 5], &[5, 3], false) },
                   line: "lid p=18000000010000000b000000010000002c01 d=I32[24,15,1,1][4,96,1440,1440] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:F32[4500,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at prefill, one split", run: Run::Here, lks: &[Lk::Lid(PREFILL)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 16, 300, &[2, 8], &[8, 2], false) },
                   line: "lid p=18000000010000000b000000000000002c01 d=I32[24,16,1,1][4,96,1536,1536] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:I32[1,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at prefill, two splits", run: Run::Here, lks: &[Lk::Lid(SPLIT2)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 20, 4096, &[4, 5], &[5, 4], false) },
                   line: "lid p=18000000020000000b000000000000000010 d=I32[24,20,1,1][4,96,1920,1920] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:I32[1920,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at prefill, three splits", run: Run::Here, lks: &[Lk::Lid(SPLIT3)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 27, 8192, &[3, 9], &[9, 3], false) },
                   line: "lid p=18000000030000000b000000000000000020 d=I32[24,27,1,1][4,96,2592,2592] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:I32[3888,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at prefill, five splits", run: Run::Here, lks: &[Lk::Lid(SPLIT5)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 18, 12288, &[3, 6], &[6, 3], false) },
                   line: "lid p=18000000050000000b000000000000000030 d=I32[24,18,1,1][4,96,1728,1728] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:I32[4320,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid at prefill, a chunk of the model, one split", run: Run::Here, lks: &[Lk::Lid(MODEL)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { top(b, 2048, 32768, 512, &[1, 2048], &[2048], false) },
                   line: "lid p=00020000010000000b000000000000000080 d=I32[512,2048,1,1][4,2048,4194304,4194304] s0=q \
                          s1=cache s2=w s3=pos s4=leaf:I32[1,1,1,1] s5=pbase v=- n=lid" },
            Case { what: "lid_wmma at decode, the model's 32,768 pools", run: Run::Here, lks: &[Lk::LidWmma(WIDE)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 2, 32768, &[1, 2], &[2], true) },
                   line: "lid_wmma p=18000000010000000b000000010000000080 d=I32[24,2,1,1][4,96,192,192] s0=q s1=cache \
                          s2=w s3=pos s4=leaf:F32[65536,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "lid_wmma at decode, 15 queries", run: Run::Here, lks: &[Lk::LidWmma(DECODE)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 15, 300, &[3, 5], &[5, 3], true) },
                   line: "lid_wmma p=18000000010000000b000000010000002c01 d=I32[24,15,1,1][4,96,1440,1440] s0=q \
                          s1=cache s2=w s3=pos s4=leaf:F32[4500,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "lid_wmma at prefill", run: Run::Here, lks: &[Lk::LidWmma(PREFILL)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 16, 300, &[2, 8], &[8, 2], true) },
                   line: "lid_wmma p=18000000010000000b000000000000002c01 d=I32[24,16,1,1][4,96,1536,1536] s0=q \
                          s1=cache s2=w s3=pos s4=leaf:F32[4800,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "lid_wmma at prefill past a slab", run: Run::Here, lks: &[Lk::LidWmma(PREFILL)],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { indexer(b, 320, 300, &[5, 64], &[64, 5], true) },
                   line: "lid_wmma p=18000000010000000b000000000000002c01 d=I32[24,320,1,1][4,96,30720,30720] s0=q \
                          s1=cache s2=w s3=pos s4=leaf:F32[76800,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "lid_wmma at prefill, two slabs of the model's pools", run: Run::Here,
                   lks: &[Lk::LidWmma(MODEL)], decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { top(b, 512, 32768, 512, &[1, 512], &[512], true) },
                   line: "lid_wmma p=00020000010000000b000000000000000080 d=I32[512,512,1,1][4,2048,1048576,1048576] \
                          s0=q s1=cache s2=w s3=pos s4=leaf:F32[8388608,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "lid_wmma at prefill, 1,980 queries of 1,024 pools", run: Run::Here,
                   lks: &[Lk::LidWmma(LidParams { p_slot: 1024, ..MODEL })],
                   decl: Decl { eff: &[(4, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { top(b, 1980, 1024, 512, &[1, 1980], &[1980], true) },
                   line: "lid_wmma p=00020000010000000b000000000000000004 d=I32[512,1980,1,1][4,2048,4055040,4055040] \
                          s0=q s1=cache s2=w s3=pos s4=leaf:F32[262144,1,1,1] s5=pbase v=- n=lid_wmma" },
            Case { what: "rms_norm_rope, a query of each 512 of a row", run: Run::Here,
                   lks: &[Lk::RmsNormRope { eps: 3e-6 }], decl: NEW,
                   call: |b| {
                       let qg = b.t("qg", F32, &[8192, 5]);
                       let x = b.r.view_4d(qg, [256, 16, 5, 1], [2048, 32768, 5 * 32768], 0)?;
                       b.label("x", x);
                       roped(b, x, 256, 32, 3e-6)
                   },
                   line: "rms_norm_rope p=9c534936 d=F32[256,16,5,1][4,1024,16384,81920] s0=x s1=w s2=rates s3=pos v=- \
                          n=rms_norm_rope" },
            Case { what: "rms_norm_rope, one head of an odd length, all its pairs", run: Run::Here,
                   lks: &[Lk::RmsNormRope { eps: 1e-6 }], decl: NEW,
                   call: |b| {
                       let x = b.t("x", F32, &[129, 1, 1027]);
                       roped(b, x, 129, 64, 1e-6)
                   },
                   line: "rms_norm_rope p=bd378635 d=F32[129,1,1027,1][4,516,516,529932] s0=x s1=w s2=rates s3=pos v=- \
                          n=rms_norm_rope" },
            Case { what: "rows_mean", run: Run::Here, lks: &[Lk::RowsMean], decl: NEW,
                   call: |b| {
                       let cache = b.t("cache", F16, &[136, 40]);
                       let x = b.rows("x", cache, &[128, 40], 272, 0);
                       let cells = b.t("cells", I32, &[4, 9]);
                       unsafe { rows_mean(&b.r, x, cells) }
                   },
                   line: "rows_mean p=- d=F32[128,9,1,1][4,512,4608,4608] s0=x s1=cells v=- n=rows_mean" },
            Case { what: "rows_mean of a chunk of the model", run: Run::Here, lks: &[Lk::RowsMean], decl: NEW,
                   call: |b| {
                       let (x, cells) = (b.t("x", F16, &[128, 1 << 20]), b.t("cells", I32, &[2, 1024]));
                       unsafe { rows_mean(&b.r, x, cells) }
                   },
                   line: "rows_mean p=- d=F32[128,512,1,1][4,512,262144,262144] s0=x s1=cells v=- n=rows_mean" },
            Case { what: "block_choice, a query alone", run: Run::Here,
                   lks: &[Lk::BlockChoice { k: 512, blocks: 600, grouped: false }],
                   decl: Decl { eff: &[(3, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { choice(b, 1, 600, 512, &[1]) }.map(|c| c.tensor()),
                   line: "block_choice p=000200005802 d=I32[512,1,1,1][4,2048,2048,2048] s0=q s1=cache s2=pos \
                          s3=leaf:F32[600,1,1,1] s4=pbase v=- n=block_choice" },
            Case { what: "block_choice, 15 queries", run: Run::Here,
                   lks: &[Lk::BlockChoice { k: 24, blocks: 40, grouped: false }],
                   decl: Decl { eff: &[(3, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { choice(b, 15, 40, 24, &[3, 5]) }.map(|c| c.tensor()),
                   line: "block_choice p=1800000028 d=I32[24,15,1,1][4,96,1440,1440] s0=q s1=cache s2=pos \
                          s3=leaf:F32[600,1,1,1] s4=pbase v=- n=block_choice" },
            Case { what: "block_choice, 16 queries in a group", run: Run::Here,
                   lks: &[Lk::BlockChoice { k: 24, blocks: 40, grouped: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { choice(b, 16, 40, 24, &[2, 8]) }.map(|c| c.tensor()),
                   line: "block_choice p=180000002800000001 d=I32[24,16,1,1][4,96,1536,1536] s0=q s1=cache s2=pos \
                          s3=leaf:F32[640,1,1,1] s4=pbase v=- n=block_choice" },
            Case { what: "block_choice past a slab, two at the model's size", run: Run::Here,
                   lks: &[Lk::BlockChoice { k: 512, blocks: 32768, grouped: true }],
                   decl: Decl { eff: &[(3, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { choice(b, 513, 32768, 512, &[1, 513]) }.map(|c| c.tensor()),
                   line: "block_choice p=000200000080000001 d=I32[512,513,1,1][4,2048,1050624,1050624] s0=q s1=cache \
                          s2=pos s3=leaf:F32[8388608,1,1,1] s4=pbase v=- n=block_choice" },
            Case { what: "chosen_cells", run: Run::Here, lks: &[Lk::SelExpand { mode: 0, kpool: 4 }], decl: NEW,
                   call: |b| chosen(b, 3, 40, 24, false).map(|c| c.cells()),
                   line: "sel_expand p=0000000004 d=I32[99,3,1,1][4,396,1188,1188] s0=sel s1=cells s2=ends s3=tail \
                          s4=tail_pos s5=pos v=- n=sel_cells" },
            Case { what: "chosen_cells, the mask, and a base for each query", run: Run::Here,
                   lks: &[Lk::SelExpand { mode: 1, kpool: 4 }], decl: NEW,
                   call: |b| chosen(b, 3, 40, 24, true).map(|c| c.mask()),
                   line: "sel_expand p=0100000004 d=F32[99,3,1,1][4,396,1188,1188] s0=sel s1=cells s2=ends s3=tail \
                          s4=tail_pos s5=pos s6=base v=- n=sel_mask" },
            Case { what: "chosen_cells at the model's size, a base for each query", run: Run::Here,
                   lks: &[Lk::SelExpand { mode: 0, kpool: 4 }], decl: NEW,
                   call: |b| chosen(b, 1027, 32768, 512, true).map(|c| c.cells()),
                   line: "sel_expand p=0000000004 d=I32[2051,1027,1,1][4,8204,8425508,8425508] s0=sel s1=cells s2=ends \
                          s3=tail s4=tail_pos s5=pos s6=base v=- n=sel_cells" },
            Case { what: "chosen_cells at the model's size, the mask", run: Run::Here,
                   lks: &[Lk::SelExpand { mode: 1, kpool: 4 }], decl: NEW,
                   call: |b| chosen(b, 1027, 32768, 512, false).map(|c| c.mask()),
                   line: "sel_expand p=0100000004 d=F32[2051,1027,1,1][4,8204,8425508,8425508] s0=sel s1=cells s2=ends \
                          s3=tail s4=tail_pos s5=pos v=- n=sel_mask" },
            Case { what: "sparse_attn_kv", run: Run::Here, lks: &[Lk::SparseAttnKv], decl: NEW,
                   call: |b| unsafe { attend(b, 3, 40, 24, 160, sparse_attn_kv) },
                   line: "sparse_attn_kv p=- d=F32[256,16,3,1][4,1024,16384,49152] s0=q s1=gate s2=k s3=v s4=chosen \
                          s5=mask v=- n=sparse_attn_kv" },
            Case { what: "sparse_attn_kv at the model's size", run: Run::Here, lks: &[Lk::SparseAttnKv], decl: NEW,
                   call: |b| unsafe { attend(b, 1027, 32768, 512, 1 << 20, sparse_attn_kv) },
                   line: "sparse_attn_kv p=- d=F32[256,16,1027,1][4,1024,16384,16826368] s0=q s1=gate s2=k s3=v \
                          s4=chosen s5=mask v=- n=sparse_attn_kv" },
            Case { what: "sparse_attn_kv_split, one piece", run: Run::Here, lks: &[Lk::SparseAttnKvSplit],
                   decl: Decl { eff: &[(6, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { attend(b, 3, 40, 24, 160, sparse_attn_kv_split) },
                   line: "sparse_attn_kv_split p=- d=F32[256,16,3,1][4,1024,16384,49152] s0=q s1=gate s2=k s3=v \
                          s4=chosen s5=mask s6=leaf:F32[12384,1,1,1] v=- n=sparse_attn_kv_split" },
            Case { what: "sparse_attn_kv_split of a step of the model", run: Run::Here, lks: &[Lk::SparseAttnKvSplit],
                   decl: Decl { eff: &[(6, Eff::Scratch)], ..NEW },
                   call: |b| unsafe { attend(b, 1, 32768, 512, 1 << 20, sparse_attn_kv_split) },
                   line: "sparse_attn_kv_split p=- d=F32[256,16,1,1][4,1024,16384,16384] s0=q s1=gate s2=k s3=v \
                          s4=chosen s5=mask s6=leaf:F32[41280,1,1,1] v=- n=sparse_attn_kv_split" },
            Case { what: "softmax_router, one token", run: Run::Here, lks: &[Lk::SoftmaxRouter],
                   decl: Decl { eff: &[(1, Eff::Out)], ..NEW },
                   call: |b| {
                       let logits = b.t("logits", F32, &[256]);
                       softmax_router(&b.r, logits, 8).map(|routing| routing.ids())
                   },
                   line: "softmax_router p=- d=I32[8,1,1,1][4,32,32,32] s0=logits s1=leaf:F32[8,1,1,1] v=- \
                          n=softmax_router" },
            Case { what: "softmax_router, rows that have the shared expert's gate too, all a wave can write",
                   run: Run::Here, lks: &[Lk::SoftmaxRouter], decl: Decl { eff: &[(1, Eff::Out)], ..NEW },
                   call: |b| {
                       let all = b.t("all", F32, &[257, 1027]);
                       let logits = b.rows("logits", all, &[256, 1027], 1028, 0);
                       softmax_router(&b.r, logits, 32).map(|routing| routing.ids())
                   },
                   line: "softmax_router p=- d=I32[32,1027,1,1][4,128,131456,131456] s0=logits \
                          s1=leaf:F32[32,1027,1,1] v=- n=softmax_router" },
            Case { what: "moe_combine_gated", run: Run::Here, lks: &[Lk::MoeCombineGated],
                   decl: Decl { eff: &[(4, Eff::Order)], ..NEW },
                   call: |b| {
                       let gate = b.t("gate", F32, &[1, 6]);
                       gated(b, 16, 4, 6, gate)
                   },
                   line: "moe_combine_gated p=- d=F32[16,6,1,1][4,64,384,384] s0=d s1=w s2=s s3=gate s4=ids v=- \
                          n=moe_combine_gated" },
            Case { what: "moe_combine_gated at the model's size, the gates in the router's rows", run: Run::Here,
                   lks: &[Lk::MoeCombineGated], decl: Decl { eff: &[(4, Eff::Order)], ..NEW },
                   call: |b| {
                       let all = b.t("all", F32, &[257, 1027]);
                       let gate = b.rows("gate", all, &[1, 1027], 1028, 1024);
                       gated(b, 2048, 8, 1027, gate)
                   },
                   line: "moe_combine_gated p=- d=F32[2048,1027,1,1][4,8192,8413184,8413184] s0=d s1=w s2=s s3=gate \
                          s4=ids v=- n=moe_combine_gated" },
            Case { what: "ngram_embedding", run: Run::Here,
                   lks: &[Lk::NgramGates { eps: 3e-6 }, Lk::ConcatRows, Lk::NgramConv { gathered: false }], decl: NEW,
                   call: |b| {
                       let (x, w) = ngram(b, 272, 11, 3e-6)?;
                       let (key, value) = (b.t("key", F32, &[1088, 11]), b.t("value", F32, &[272, 11]));
                       let window = b.t("window", F32, &[9, 280]);
                       ngram_embedding(&b.r, x, key, value, &w, window).map(|(x, _)| x.tensor())
                   },
                   line: "ngram_conv p=- d=F32[272,4,11,1][4,1088,4352,47872] s0=x s1=(concat_rows p=- \
                          d=F32[280,20,1,1][4,1120,22400,22400] s0=View(Permute) s1=(ngram_gates p=9c534936 \
                          d=F32[280,11,1,1][4,1120,12320,12320] s0=x s1=key s2=value s3=query_norm s4=key_norm v=- \
                          n=ngram_gates) v=- n=concat_rows) s2=conv s3=conv_norm v=- n=ngram_conv" },
            Case { what: "ngram_embedding of one token of Qwen4", run: Run::Here,
                   lks: &[Lk::NgramGates { eps: 1e-6 }, Lk::ConcatRows, Lk::NgramConv { gathered: false }], decl: NEW,
                   call: |b| ngram_model(b, 1).map(|(x, _)| x.tensor()),
                   line: "ngram_conv p=- d=F32[2048,4,1,1][4,8192,32768,32768] s0=x s1=(concat_rows p=- \
                          d=F32[2056,10,1,1][4,8224,82240,82240] s0=View(Permute) s1=(ngram_gates p=bd378635 \
                          d=F32[2056,1,1,1][4,8224,8224,8224] s0=x s1=key s2=value s3=query_norm s4=key_norm v=- \
                          n=ngram_gates) v=- n=concat_rows) s2=conv s3=conv_norm v=- n=ngram_conv" },
            Case { what: "ngram_embedding of a chunk of Qwen4", run: Run::Here,
                   lks: &[Lk::NgramGates { eps: 1e-6 }, Lk::ConcatRows, Lk::NgramConv { gathered: false }], decl: NEW,
                   call: |b| ngram_model(b, 1027).map(|(x, _)| x.tensor()),
                   line: "ngram_conv p=- d=F32[2048,4,1027,1][4,8192,32768,33652736] s0=x s1=(concat_rows p=- \
                          d=F32[2056,1036,1,1][4,8224,8520064,8520064] s0=View(Permute) s1=(ngram_gates p=bd378635 \
                          d=F32[2056,1027,1,1][4,8224,8446048,8446048] s0=x s1=key s2=value s3=query_norm s4=key_norm \
                          v=- n=ngram_gates) v=- n=concat_rows) s2=conv s3=conv_norm v=- n=ngram_conv" },
            Case { what: "ngram_keep, after some of the tokens", run: Run::Here,
                   lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| {
                       let (_, rows) = ngram_model(b, 11)?;
                       let window = b.t("after", F32, &[9, 2056]);
                       ngram_keep(&b.r, &rows, window, 4)
                   },
                   line: "copy p=- d=F32[9,2056,1,1][4,36,74016,74016] s0=View(Permute) s1=after v=after+0 n=copy" },
            Case { what: "ngram_keep, in the window that was read", run: Run::Here,
                   lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| {
                       let (_, rows) = ngram_model(b, 1027)?;
                       let window = b.labelled("window");
                       ngram_keep(&b.r, &rows, window, 1027)
                   },
                   line: "copy p=- d=F32[9,2056,1,1][4,36,74016,74016] s0=View(Permute) s1=window v=window+0 n=copy" },
            Case { what: "ngram_embedding_lanes", run: Run::Here,
                   lks: &[Lk::NgramGates { eps: 3e-6 }, Lk::KdaWin { entries: 8 }, Lk::NgramConv { gathered: true }],
                   decl: NEW,
                   call: |b| unsafe { ngram_lanes(b, 272, 7, 3, 3e-6, 8) },
                   line: "ngram_conv p=01 d=F32[272,4,7,1][4,1088,4352,30464] s0=x s1=(kda_win p=08 \
                          d=F32[10,280,7,1][4,40,11200,78400] s0=(ngram_gates p=9c534936 \
                          d=F32[280,7,1,1][4,1120,7840,7840] s0=x s1=key s2=value s3=query_norm s4=key_norm v=- \
                          n=ngram_gates) s1=windows s2=desc v=- n=kda_win) s2=conv s3=conv_norm v=- n=ngram_conv" },
            Case { what: "ngram_embedding_lanes of two lanes of Qwen4", run: Run::Here,
                   lks: &[Lk::NgramGates { eps: 1e-6 }, Lk::KdaWin { entries: 2 }, Lk::NgramConv { gathered: true }],
                   decl: NEW,
                   call: |b| unsafe { ngram_lanes(b, 2048, 8, 2, 1e-6, 2) },
                   line: "ngram_conv p=01 d=F32[2048,4,8,1][4,8192,32768,262144] s0=x s1=(kda_win p=02 \
                          d=F32[10,2056,8,1][4,40,82240,657920] s0=(ngram_gates p=bd378635 \
                          d=F32[2056,8,1,1][4,8224,65792,65792] s0=x s1=key s2=value s3=query_norm s4=key_norm v=- \
                          n=ngram_gates) s1=windows s2=desc v=- n=kda_win) s2=conv s3=conv_norm v=- n=ngram_conv" },
            Case { what: "ngram_put", run: Run::Here, lks: &[Lk::KdaPut { entries: 8, state_len: 1, restore: false }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::Order), (2, Eff::Order)], out: Out::New,
                                dst: DstEff::Unwritten },
                   call: |b| unsafe {
                       let (windows, win) = (b.t("windows", F32, &[9, 24, 3]), b.t("win", F32, &[10, 24, 7]));
                       let desc = b.t("desc", I32, &[4, 8]);
                       ngram_put(&b.r, windows, win, desc, 8, None)
                   },
                   line: "kda_put p=0800000001 d=F32[1,1,1,1][4,4,4,4] s0=windows s1=win s2=win s3=win s4=desc v=- \
                          n=ngram_put" },
            Case { what: "ngram_put of two lanes of Qwen4", run: Run::Here,
                   lks: &[Lk::KdaPut { entries: 2, state_len: 1, restore: false }],
                   decl: Decl { eff: &[(0, Eff::OutPart), (1, Eff::Order), (2, Eff::Order)], out: Out::New,
                                dst: DstEff::Unwritten },
                   call: |b| unsafe {
                       let (windows, win) = (b.t("windows", F32, &[9, 2056, 2]), b.t("win", F32, &[10, 2056, 8]));
                       let desc = b.t("desc", I32, &[4, 8]);
                       ngram_put(&b.r, windows, win, desc, 2, None)
                   },
                   line: "kda_put p=0200000001 d=F32[1,1,1,1][4,4,4,4] s0=windows s1=win s2=win s3=win s4=desc v=- \
                          n=ngram_put" },
        ]
    }

    /// exl3_linear of `rows` rows through a [16K, n tiles, k tiles] trellis: more counters than the 303 groups of the
    /// cases' widest need
    unsafe fn linear(b: &mut Tensors, rows: i64, trellis: [i64; 3]) -> Result<Tn, String> {
        let (ins, outs) = (16 * trellis[2], 16 * trellis[1]);
        let (x, trellis) = (b.t("x", F32, &[ins, rows]), b.t("trellis", I16, &trellis));
        let (suh, svh, counters) = (b.t("suh", F32, &[ins]), b.t("svh", F32, &[outs]), b.counters(350));
        exl3_linear(&b.r, x, Exl3Matrix::new(&b.r, trellis, suh, svh)?, &counters)
    }

    /// exl3_linear_ids over 6 experts' stacks of 512 inputs and 640 outputs (32 k tiles, 40 n tiles, K 5), 5 used of 3
    /// tokens, x of `per_token` rows a token (1 or the 5 used); ids padded by a dim the builder does not read, so that
    /// its count is not the slots', and the 30 counters the 15 slots' 2 groups need. The part's size sees the k tiles
    /// as splits, 4 where the slots would make 1, and the n tiles as groups of 32, 2 where 16K, the counters and the
    /// ids' count would make 3, 1 and 4
    unsafe fn linear_ids(b: &mut Tensors, per_token: i64) -> Result<Tn, String> {
        let (x, ids) = (b.t("x", F32, &[512, per_token, 3]), b.t("ids", I32, &[5, 3, 7]));
        let (trellis, suh, svh) = (b.t("trellis", I16, &[80, 40, 32, 6]), b.t("suh", F32, &[512, 6]),
                                   b.t("svh", F32, &[640, 6]));
        let counters = b.counters(30);
        exl3_linear_ids(&b.r, x, ids, Exl3Stack::new(&b.r, trellis, suh, svh)?, &counters)
    }

    /// exl3_linear_shared as `linear_ids`, whose ids have no third dim here
    unsafe fn linear_shared(b: &mut Tensors, per_token: i64) -> Result<Tn, String> {
        let (x, ids) = (b.t("x", F32, &[512, per_token, 3]), b.t("ids", I32, &[5, 3]));
        let (trellis, suh, svh) = (b.t("trellis", I16, &[80, 40, 32, 6]), b.t("suh", F32, &[512, 6]),
                                   b.t("svh", F32, &[640, 6]));
        let (counters, shared) = (b.counters(30), exl3_share(&b.r, ids)?);
        exl3_linear_shared(&b.r, x, &shared, Exl3Stack::new(&b.r, trellis, suh, svh)?, &counters)
    }

    /// exl3_rot over x of 256 columns in three dims more, `pre` and `post` given or not, f16 out or not
    unsafe fn rot(b: &mut Tensors, pre: bool, post: bool, f16: bool) -> Result<Tn, String> {
        let x = b.t("x", F32, &[256, 3, 5, 7]);
        let pre = if pre { Some(b.t("pre", F32, &[256])) } else { None };
        let post = if post { Some(b.t("post", F32, &[256])) } else { None };
        exl3_rot(&b.r, x, pre, post, f16)
    }

    /// exl3_moe_gemm over 7 experts' stacks of 192 inputs (12 k tiles), `nts` n tiles and `k16` 16K, 5 used of 3
    /// tokens, x of `per_token` rows a token (1 or the 5 used); ids padded as `linear_ids`'. exl3_moe_gemm2 (`v2`)
    /// takes K 2 and 3 and n tiles in 16s, exl3_moe_gemm K 2 to 5 and n tiles in 8s
    unsafe fn moe(b: &mut Tensors, per_token: i64, k16: i64, nts: i64, v2: bool) -> Result<Tn, String> {
        let (x, ids) = (b.t("x", F32, &[192, per_token, 3]), b.t("ids", I32, &[5, 3, 4]));
        let (trellis, suh, svh) = (b.t("trellis", I16, &[k16, nts, 12, 7]), b.t("suh", F32, &[192, 7]),
                                   b.t("svh", F32, &[16 * nts, 7]));
        exl3_moe_gemm(&b.r, x, ids, Exl3Stack::new(&b.r, trellis, suh, svh)?, v2)
    }

    /// A stream of `rows` tokens of 4 branches of `d`, and a gated residual's weights of `rank`
    fn stream(b: &mut Tensors, d: i64, rank: i64, rows: i64, eps: f32) -> Result<(Branches, GatedResidual), String> {
        let (x, inject) = (b.t("x", F32, &[d, 4, rows]), b.t("inject", F16, &[4 * d, 4]));
        let mixer = mixer(b, d, rank, eps)?;
        Ok((Branches::new(&b.r, x)?, GatedResidual::new(&b.r, mixer, inject)?))
    }

    /// Those of a mixer
    fn mixer(b: &mut Tensors, d: i64, rank: i64, eps: f32) -> Result<Mixer, String> {
        let (norm, down) = (b.t("norm", F16, &[4 * d]), b.t("down", F16, &[4 * d, rank]));
        let up = b.t("up", F16, &[rank, 4 * d]);
        Mixer::new(&b.r, norm, down, up, eps)
    }

    /// hc_mix over `nt` tokens of 4 streams of `d`, its params 1e-6, 2e-5 and 20 iterations; base's 24 over two dims
    unsafe fn mix(b: &mut Tensors, d: i64, nt: i64) -> Result<Tn, String> {
        let (x, fnw) = (b.t("x", F32, &[d, 4, nt]), b.t("fn", F16, &[4 * d, 24]));
        let (scale, base) = (b.t("scale", F32, &[3]), b.t("base", F32, &[12, 2]));
        hc_mix(&b.r, x, fnw, scale, base, 1e-6, 2e-5, 20)
    }

    /// sparse_attn_split for `n_tok` tokens over `n_sel` cells of `n_ctx`
    unsafe fn attention_split(b: &mut Tensors, n_sel: i64, n_tok: i64, n_ctx: i64, layer: u32) -> Result<Tn, String> {
        let (q, kv) = (b.t("q", F32, &[512, 64, n_tok]), b.t("kv", F16, &[512, n_ctx]));
        let (cells, mask) = (b.t("cells", I32, &[n_sel, n_tok]), b.t("mask", F32, &[n_sel, n_tok]));
        sparse_attn_split(&b.r, q, kv, cells, mask, 0.04, layer)
    }

    /// sel_expand's tensors for `mode`, a cbase or not: 6 selections a query of 4 cells a pool, 9 pools, 315 queries
    /// (5 · 7 · 9); the queries' cbase, tails and pos, which the builder checks only by their counts, each over two
    /// dims of its own
    unsafe fn sel(b: &mut Tensors, mode: u32, cbase: bool) -> Result<Tn, String> {
        let (sel, pc_i, pc_f) = (b.t("sel", I32, &[6, 5, 7, 9]), b.t("pc_i", I32, &[36]), b.t("pc_f", F32, &[36]));
        let cb = if cbase { Some(b.t("cbase", F32, &[21, 15])) } else { None };
        let (tail_i, tail_f) = (b.t("tail_i", I32, &[45, 21]), b.t("tail_f", F32, &[63, 15]));
        let pos = b.t("pos", F32, &[15, 21]);
        sel_expand(&b.r, mode, sel, pc_i, cb, pc_f, tail_i, tail_f, pos, 4)
    }

    /// sel_expand's tensors at the model's size: 512 pools of 4 cells selected of 600, for each of 1,027 queries
    unsafe fn sel_model(b: &mut Tensors, mode: u32, cbase: bool) -> Result<Tn, String> {
        let (sel, pc_i, pc_f) = (b.t("sel", I32, &[512, 1027]), b.t("pc_i", I32, &[2400]), b.t("pc_f", F32, &[2400]));
        let cb = if cbase { Some(b.t("cbase", F32, &[1027])) } else { None };
        let (tail_i, tail_f) = (b.t("tail_i", I32, &[3, 1027]), b.t("tail_f", F32, &[3, 1027]));
        let pos = b.t("pos", F32, &[1027]);
        sel_expand(&b.r, mode, sel, pc_i, cb, pc_f, tail_i, tail_f, pos, 4)
    }

    /// rms_norm_rope over x, `n` values a vector and `pairs` of them turned, at the positions of its rows
    fn roped(b: &mut Tensors, x: Tn, n: i64, pairs: i64, eps: f32) -> Result<Tn, String> {
        let (w, rates, rows) = (b.t("w", F32, &[n]), b.t("rates", F32, &[pairs]), b.r.d(x).ne[2]);
        let w = NormRope::new(&b.r, w, rates, eps)?;
        let pos = b.t("pos", F32, &[1, rows]);
        rms_norm_rope(&b.r, x, &w, pos)
    }

    /// The best k of `blocks` for `t` queries, over a cache of three slots, pos and pbase shaped as `shape`
    unsafe fn choice(b: &mut Tensors, t: i64, blocks: i64, k: u32, shape: &[i64]) -> Result<Choice, String> {
        let (q, cache) = (b.t("q", F32, &[128, 4, t]), b.t("cache", F16, &[128, 3 * blocks]));
        let (pos, pbase) = (b.t("pos", F32, shape), b.t("pbase", I32, shape));
        block_choice(&b.r, q, cache, pos, pbase, blocks, k)
    }

    /// The cells of the best k of `blocks` for `t` queries, with a base for each or none; the choice is the case's
    fn chosen(b: &mut Tensors, t: i64, blocks: i64, k: u32, based: bool) -> Result<Chosen, String> {
        // SAFETY: nothing runs it
        let choice = unsafe { choice(b, t, blocks, k, &[t]) }?;
        b.label("sel", choice.tensor());
        // two blocks more than the slot has
        let (cells, ends) = (b.t("cells", I32, &[4, blocks + 2]), b.t("ends", F32, &[4 * (blocks + 2)]));
        let base = if based { Some(b.t("base", F32, &[1, t])) } else { None };
        let (tail, tail_pos) = (b.t("tail", I32, &[3, t]), b.t("tail_pos", F32, &[3, t]));
        chosen_cells(&b.r, &choice, cells, ends, base, tail, tail_pos)
    }

    /// `sparse_attn_kv` or its split form
    type Attention = unsafe fn(&Rec, Tn, Tn, Tn, Tn, &Chosen) -> Result<Tn, String>;

    /// Qwen4's attention of `t` tokens over the cells of the best k of `blocks`, its caches of `rows`, q and its gate
    /// side by side
    unsafe fn attend(b: &mut Tensors, t: i64, blocks: i64, k: u32, rows: i64, attention: Attention)
                     -> Result<Tn, String> {
        let chosen = chosen(b, t, blocks, k, false)?;
        b.label("chosen", chosen.cells());
        b.label("mask", chosen.mask());
        let (q, qg) = (b.t("q", F32, &[256, 16, t]), b.t("qg", F32, &[512, 16, t]));
        let gate = b.r.view_4d(qg, [256, 16, t, 1], [2048, 32768, 32768 * t as usize], 1024)?;
        b.label("gate", gate);
        let (k, v) = (b.t("k", F16, &[512, rows]), b.t("v", F16, &[512, rows]));
        attention(&b.r, q, gate, k, v, &chosen)
    }

    /// A stream of `rows` tokens of 4 branches of `d`, and the n-gram embedding's weights
    fn ngram(b: &mut Tensors, d: i64, rows: i64, eps: f32) -> Result<(Branches, NgramEmbedding), String> {
        let x = b.t("x", F32, &[d, 4, rows]);
        let [query_norm, key_norm, conv_norm] =
            ["query_norm", "key_norm", "conv_norm"].map(|label| b.t(label, F32, &[4 * d]));
        let conv = b.t("conv", F16, &[4, 4 * d]);
        Ok((Branches::new(&b.r, x)?, NgramEmbedding::new(&b.r, query_norm, key_norm, conv_norm, conv, eps)?))
    }

    /// The n-gram embedding of Qwen4 for `rows` tokens of a text, the keys and the values the columns of one product
    fn ngram_model(b: &mut Tensors, rows: i64) -> Result<(Branches, NgramRows), String> {
        let (x, w) = ngram(b, 2048, rows, 1e-6)?;
        let all = b.t("all", F32, &[10240, rows]);
        let key = b.rows("key", all, &[8192, rows], 40960, 0);
        let value = b.rows("value", all, &[2048, rows], 40960, 32768);
        let window = b.t("window", F32, &[9, 2056]);
        ngram_embedding(&b.r, x, key, value, &w, window)
    }

    /// The n-gram embedding for `rows` rows of some of `lanes` lanes
    unsafe fn ngram_lanes(b: &mut Tensors, d: i64, rows: i64, lanes: i64, eps: f32, entries: u32)
                          -> Result<Tn, String> {
        let (x, w) = ngram(b, d, rows, eps)?;
        let (key, value) = (b.t("key", F32, &[4 * d, rows]), b.t("value", F32, &[d, rows]));
        let (windows, desc) = (b.t("windows", F32, &[9, d + 8, lanes]), b.t("desc", I32, &[4, 8]));
        ngram_embedding_lanes(&b.r, x, key, value, &w, windows, desc, entries).map(|(x, _)| x.tensor())
    }

    /// The output of `used` experts for `rows` tokens, n_embd wide, with the weights of a routing that the case labels
    fn gated(b: &mut Tensors, n_embd: i64, used: i64, rows: i64, gate: Tn) -> Result<Tn, String> {
        let logits = b.t("logits", F32, &[256, rows]);
        let routing = softmax_router(&b.r, logits, used)?;
        b.label("ids", routing.ids());
        b.label("w", b.r.src(routing.ids(), 1).expect("the weights"));
        let (d, s) = (b.t("d", F32, &[n_embd, used, rows]), b.t("s", F32, &[n_embd, rows]));
        moe_combine_gated(&b.r, d, &routing, s, gate)
    }

    /// A BLAS builder, `of`, over two whole tensors of `ty` shaped `a` and `x`
    unsafe fn product(b: &mut Tensors, of: unsafe fn(&Rec, Tn, Tn) -> Result<Tn, String>, ty: Ty, a: &[i64],
                      x: &[i64]) -> Result<Tn, String> {
        let (a, x) = (b.t("a", ty, a), b.t("b", ty, x));
        of(&b.r, a, x)
    }

    /// A BLAS builder's operand, its rows and batches further apart than they are long: a view shaped `ne`, `nb` apart
    unsafe fn apart(b: &mut Tensors, label: &str, ty: Ty, ne: [i64; 4], nb: [usize; 3]) -> Tn {
        let of = b.t(&format!("{label}'s"), ty, &[48, 45, 4]);
        b.strided(label, of, ne, nb)
    }

    /// dense_gemm_rb's: w [k, n] (TN) or [n, k] (NN) of k 16 and n 8, x of 3 × 5 × 2 rows
    unsafe fn rb(b: &mut Tensors, nn: bool, f32acc: bool) -> Result<Tn, String> {
        let w = b.t("w", F16, if nn { &[8, 16] } else { &[16, 8] });
        let x = b.t("x", F16, &[16, 3, 5, 2]);
        dense_gemm_rb(&b.r, w, x, nn, f32acc)
    }

    /// The tensors of a trellis [16K, nts, kts, experts]: itself, `w`, and its two scales
    fn weights(b: &mut Tensors, w: &str, ne: [i64; 4]) -> [Tn; 3] {
        let [_, nts, kts, experts] = ne;
        [b.t(w, I16, &ne), b.t(&format!("{w}.suh"), F32, &[16 * kts, experts]),
         b.t(&format!("{w}.svh"), F32, &[16 * nts, experts])]
    }

    /// `weights`' stack
    fn stack(b: &mut Tensors, w: &str, ne: [i64; 4]) -> Result<Exl3Stack, String> {
        let [trellis, suh, svh] = weights(b, w, ne);
        Exl3Stack::new(&b.r, trellis, suh, svh)
    }

    /// `weights`' matrix, `ne[3]` 1
    fn matrix(b: &mut Tensors, w: &str, ne: [i64; 4]) -> Result<Exl3Matrix, String> {
        let [trellis, suh, svh] = weights(b, w, ne);
        Exl3Matrix::new(&b.r, trellis, suh, svh)
    }

    /// exl3_moe_gu over 6 experts' gate and up stacks of 192 inputs and 768 outputs (12 k tiles, 48 n tiles, K 2), 5
    /// used of 15 tokens: 75 slots, more than one tile's 64; ids padded as `linear_ids`'
    unsafe fn gu(b: &mut Tensors) -> Result<Gu, String> {
        let (x, ids) = (b.t("x", F32, &[192, 1, 15]), b.t("ids", I32, &[5, 15, 4]));
        let (gate, up) = (stack(b, "gate", [32, 48, 12, 6])?, stack(b, "up", [32, 48, 12, 6])?);
        exl3_moe_gu(&b.r, x, ids, gate, up)
    }

    /// exl3_moe_gu at the model's size: 288 experts' gate and up stacks of 4,096 inputs and 2,048 outputs (256 k tiles,
    /// 128 n tiles, K 2), 8 used of a chunk's 2,048 tokens: 16,384 slots, a whole number of tiles of 64
    unsafe fn gu_model(b: &mut Tensors) -> Result<Gu, String> {
        let (x, ids) = (b.t("x", F32, &[4096, 1, 2048]), b.t("ids", I32, &[8, 2048]));
        let (gate, up) = (stack(b, "gate", [32, 128, 256, 288])?, stack(b, "up", [32, 128, 256, 288])?);
        exl3_moe_gu(&b.r, x, ids, gate, up)
    }

    /// kda_scan over 2 heads of 3 rows, the 8 entries a descriptor holds, at layer 0, `state` and `planes` given, a
    /// mutant's `variant` (5, one of `kda_scan_mutant`'s); beta's heads × rows over one dim
    unsafe fn scan(b: &mut Tensors, state: Tn, planes: Tn, variant: u32) -> Result<Tn, String> {
        let (q, k, v) = (b.t("q", F32, &[128, 2, 3]), b.t("k", F32, &[128, 2, 3]), b.t("v", F32, &[128, 2, 3]));
        let (g, beta, desc) = (b.t("g", F32, &[128, 2, 3]), b.t("beta", F32, &[1, 6]), b.t("desc", I32, &[4, 8]));
        kda_scan(&b.r, q, k, v, g, beta, state, planes, desc, 8, 0, variant)
    }

    /// kda_put of the 8 entries a descriptor holds, over 2 lanes' windows of 6 channels, a state 16 floats: the state's
    /// 128 and the planes' 192 hold whole states, which is all the builder checks of them
    unsafe fn put(b: &mut Tensors, restore: bool) -> Result<Tn, String> {
        let (win, state, planes) = (b.t("win", F32, &[3, 6, 2]), b.t("state", F32, &[64, 2]),
                                    b.t("planes", F32, &[64, 3]));
        let (conv_in, desc) = (b.t("conv_in", F32, &[4, 6, 3]), b.t("desc", I32, &[4, 8]));
        kda_put(&b.r, win, state, planes, conv_in, desc, 8, 16, restore, None)
    }

    /// kda_put at the model's size: 2 entries over 2 lanes' windows of 24,576 channels and states of 64 heads, 7 planes
    unsafe fn put_model(b: &mut Tensors, restore: bool) -> Result<Tn, String> {
        let (win, state, planes) = (b.t("win", F32, &[3, 24576, 2]), b.t("state", F32, &[1 << 20, 2]),
                                    b.t("planes", F32, &[1 << 20, 7]));
        let (conv_in, desc) = (b.t("conv_in", F32, &[4, 24576, 8]), b.t("desc", I32, &[4, 8]));
        kda_put(&b.r, win, state, planes, conv_in, desc, 2, 1 << 20, restore, None)
    }

    /// A batched plan's restore, of 3 layers: `entries` entries' windows and states put back from `kept` planes, a
    /// layer's planes and convolution input imported from the plan it reads (28 bits of offset apart), its window and
    /// state, the descriptor and the sink persistent
    fn restore(entries: u32, kept: i64) -> (Rec, Planned) {
        let (r, from) = (Rec::new(), PlanId::next());
        let ext = |at: usize, ty: Ty, ne: &[i64]| {
            let place = DevPtr(NonZeroU64::new(at as u64).expect("a place"));
            Ext::fixture(ExtKey(at), Desc::new(ty, ne), place, Name::new(""))
        };
        let (sink, desc) = (ext(1 << 38, F32, &[1]), r.external(&ext(1 << 39, I32, &[4, 8])));
        let put = |l: usize| {
            let win = r.external(&ext(l << 40, F32, &[3, 24576, 2]));
            let state = r.external(&ext(l << 40 | 1 << 36, F32, &[1 << 20, 2]));
            let [planes, conv_in] = [(2 * l, [1 << 20, kept, 1]), (2 * l + 1, [4, 24576, 8])].map(|(k, ne)| {
                r.import(&Import { from, key: ExtKey(k), d: Desc::new(F32, &ne), offs: k << 28, name: Name::new("") })
            });
            unsafe { kda_put(&r, win, state, planes, conv_in, desc, entries, 1 << 20, true, Some(&sink)) }
        };
        let (puts, mut p) = ([1, 2, 3].map(|l| put(l).expect("a put")), Planned::default());
        r.finish_ordered(&puts, from, &mut p).expect("an ordered plan");
        (r, p)
    }

    /// `top`'s 24, `indexer_splits`' cases
    unsafe fn indexer(b: &mut Tensors, t: i64, p: i64, pos: &[i64], pbase: &[i64], wmma: bool)
                      -> Result<Tn, String> {
        top(b, t, p, 24, pos, pbase, wmma)
    }

    /// The indexer's tensors for `t` queries over a slot of `p` pools in a cache of three slots (the node's width is
    /// the slot's, never the cache's: lid's doc), the top `k` of layer 11, through lid or lid_wmma: pos (F32 [1, t] in
    /// the engine) and pbase (I32 [t]) shaped `pos` and `pbase`, the builders checking only their counts
    unsafe fn top(b: &mut Tensors, t: i64, p: i64, k: u32, pos: &[i64], pbase: &[i64], wmma: bool)
                  -> Result<Tn, String> {
        let (q, w, cache) = (b.t("q", F32, &[4096, t]), b.t("w", F32, &[32, t]), b.t("cache", F16, &[128, 3 * p]));
        let (pos, pbase) = (b.t("pos", F32, pos), b.t("pbase", I32, pbase));
        if wmma {
            lid_wmma(&b.r, q, w, cache, pos, pbase, p, k, 11)
        } else {
            lid(&b.r, q, w, cache, pos, pbase, p, k, 11)
        }
    }

    /// `v` as `[v0,v1,..]`: a shape's, a stride's
    fn list<T: Display>(v: &[T]) -> String {
        format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
    }

    /// Params in hex to their last byte not 0, `-` for none
    fn hex(p: &[u8]) -> String {
        let used = p.iter().rposition(|&x| x != 0).map_or(0, |k| k + 1);
        if used == 0 { "-".into() } else { p[..used].iter().map(|x| format!("{x:02x}")).collect() }
    }

    /// `t` as one line, from its node in the Rec: its launch by its Lk's name, its params in hex to their last byte not
    /// 0 (`-` for none), its type, shape and strides, each source to the last (`-` for an empty slot): a case's tensor
    /// by its label, a launch the builder made by this line in parentheses, a leaf it made by its type and shape
    /// (another, a view, by its Op); where its memory is (`v=` its Mem::View's root, by label or by slot, and `+` its
    /// offset; `-` for its own); and, last, its name
    fn rec_line(b: &Tensors, t: Tn) -> String {
        let n = b.r.recorded(t);
        let (launch, p) = match n.op { Op::Launch(lk) => (lk.name(), hex(&lk.params())), _ => ("?", "-".into()) };
        let mut s = format!("{launch} p={p} d={:?}{}{}", n.d.ty, list(&n.d.ne), list(&n.d.nb));
        let source = |src: Tn| match (b.labels.get(&src), b.r.recorded(src).op) {
            (Some(label), _) => label.clone(),
            (None, Op::Launch(_)) => format!("({})", rec_line(b, src)),
            (None, Op::Leaf(_)) => format!("leaf:{:?}{}", b.r.d(src).ty, list(&b.r.d(src).ne)),
            (None, op) => format!("{op:?}"),
        };
        let last = n.src.iter().rposition(Option::is_some).map_or(0, |k| k + 1);
        for (k, &src) in n.src[..last].iter().enumerate() {
            let _ = write!(s, " s{k}={}", src.map_or_else(|| "-".into(), source));
        }
        let v = match n.mem {
            Mem::View { root, offs } => {
                let slot = n.src.iter().position(|&s| s == Some(root)).map(|k| format!("s{k}"));
                format!("{}+{offs}", b.labels.get(&root).cloned().or(slot).unwrap_or("?".into()))
            }
            _ => "-".into(),
        };
        let _ = write!(s, " v={v} n={}", n.name);
        s
    }

    /// The nodes the builder made, from `t`: the launches no case labelled, each after the ones it reads
    fn made(b: &Tensors, t: Tn, out: &mut Vec<Tn>) {
        if b.labels.contains_key(&t) || !matches!(b.r.recorded(t).op, Op::Launch(_)) || out.contains(&t) {
            return;
        }
        for s in (0..MAX_SRC).filter_map(|k| b.r.src(t, k)) {
            made(b, s, out);
        }
        out.push(t);
    }

    /// The table of effects: what `builder`'s launch `lk` does to each of its `n` sources and to its output. Every
    /// source and output it does not name is In, and New and Full
    fn effects_table(builder: &str, lk: &Lk, n: usize) -> (Vec<Eff>, Out<'static>, DstEff) {
        let mut eff = vec![Eff::In; n];
        let out = match (builder, lk) {
            ("copy", _) | ("ngram_keep", Lk::Copy) => {
                eff[1] = Eff::Out;
                (Out::Alias(1), DstEff::Full)
            }
            ("set_rows", _) => {
                eff[0] = Eff::OutPart;
                (Out::Alias(0), DstEff::Part)
            }
            ("kda_put" | "ngram_put", &Lk::KdaPut { restore, .. }) => {
                eff[0] = Eff::OutPart;
                (eff[1], eff[2]) = if restore { (Eff::OutPart, Eff::In) } else { (Eff::Order, Eff::Order) };
                (Out::New, DstEff::Unwritten)
            }
            ("kda_keep", _) => {
                eff[2] = Eff::Order;
                (Out::New, DstEff::Full)
            }
            ("exl3_linear" | "exl3_linear_ids", _) | ("exl3_linear_shared", Lk::Exl3LinearShared { .. }) => {
                (eff[4], eff[5]) = (Eff::Restoring, Eff::Scratch);
                (Out::New, DstEff::Full)
            }
            ("exl3_moe_gemm", _) => {
                (eff[3], eff[4]) = (Eff::Scratch, Eff::Scratch);
                (Out::New, DstEff::Full)
            }
            ("exl3_moe_gu", _) => {
                (eff[8], eff[9]) = (Eff::Out, Eff::Scratch);
                (Out::New, DstEff::Full)
            }
            ("exl3_moe_down", _) => {
                (eff[0], eff[6]) = (Eff::InOut, Eff::Scratch);
                (Out::Within(0), DstEff::Full)
            }
            ("kda_scan", _) => {
                (eff[5], eff[6]) = (Eff::InOut, Eff::OutPart);
                (Out::New, DstEff::Part)
            }
            ("sparse_attn_split", _) => {
                eff[4] = Eff::Scratch;
                (Out::New, DstEff::Full)
            }
            ("sparse_attn_kv_split", _) => {
                eff[6] = Eff::Scratch;
                (Out::New, DstEff::Full)
            }
            (_, Lk::KdaWin { .. }) => (Out::New, DstEff::Part),
            (_, Lk::BlockChoice { .. }) => {
                eff[3] = Eff::Scratch;
                (Out::New, DstEff::Full)
            }
            ("softmax_router", _) => {
                eff[1] = Eff::Out;
                (Out::New, DstEff::Full)
            }
            ("moe_combine_gated", _) => {
                eff[4] = Eff::Order;
                (Out::New, DstEff::Full)
            }
            ("lid" | "lid_wmma", _) => {
                eff[4] = Eff::Scratch;
                (Out::New, DstEff::Full)
            }
            _ => (Out::New, DstEff::Full),
        };
        (eff, out.0, out.1)
    }

    /// `t` as `r` recorded it against what it declares, `eff` and `decl`: its sources' effects, In past them, its
    /// output's, and its memory where `decl.out` puts it -- a fresh root (New), source k's memory, a View of it at 0
    /// where it is a root (Alias), source k at 0 (Within), the sink's External (Into)
    fn recorded_as(r: &Rec, t: Tn, eff: &[Eff], decl: Decl) -> Result<(), String> {
        let n = r.recorded(t);
        let src = |k: u8| n.src[k as usize].ok_or(format!("no source {k}"));
        let mem = match decl.out {
            Out::New => Mem::Owned,
            Out::Alias(k) => match r.mem(src(k)?) {
                Mem::View { root, offs } => Mem::View { root, offs },
                _ => Mem::View { root: src(k)?, offs: 0 },
            },
            Out::Within(k) => Mem::View { root: src(k)?, offs: 0 },
            Out::Into(e) if r.ext(t) == Some(**e) => n.mem,
            Out::Into(e) => return Err(format!("not into {}", e.name)),
        };
        let mut want = [Eff::In; MAX_SRC];
        want[..eff.len()].copy_from_slice(eff);
        if (n.eff, n.dst, n.mem) != (want, decl.dst, mem) {
            let (got, dst) = (&n.eff[..eff.len()], decl.dst);
            return Err(format!("{got:?}, {:?} in {:?}; declared {eff:?}, {dst:?} in {mem:?}", n.dst, n.mem));
        }
        Ok(())
    }

    /// A case built on a Rec of its own and held to its line (`rec_line`), and each node the builder made to its Lk,
    /// `effects_table`'s table, and as recorded to its declarations
    fn check_case(case: &Case) -> Result<(), String> {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let t = (case.call)(&mut b)?;
        let mut wrong = Vec::new();
        let now = rec_line(&b, t);
        if now != case.line {
            wrong.push(format!("its line\n  now:    {now}\n  frozen: {}", case.line));
        }
        let mut nodes = Vec::new();
        made(&b, t, &mut nodes);
        if nodes.len() != case.lks.len() {
            wrong.push(format!("{} nodes made for {} Lks", nodes.len(), case.lks.len()));
        }
        for (&node, &lk) in nodes.iter().zip(case.lks) {
            let on = format!("{lk:?} on {}", rec_line(&b, node));
            if b.r.recorded(node).op != Op::Launch(lk) {
                wrong.push(format!("not as its Lk: {on}"));
            }
            // the node the builder returns declares the case's, one it reads first (hc_mix's part, a cast) NEW's, but
            // for the lanes' windows, of which a launch writes the rows that its descriptor names
            let part = Decl { dst: DstEff::Part, ..NEW };
            let decl = if node == t { case.decl } else if matches!(lk, Lk::KdaWin { .. }) { part } else { NEW };
            let n = (0..MAX_SRC).rposition(|k| b.r.src(node, k).is_some()).map_or(0, |k| k + 1);
            let mut eff = vec![Eff::In; n];
            for &(k, e) in decl.eff {
                *eff.get_mut(k).ok_or(format!("an effect for source {k} of {n}"))? = e;
            }
            let table = effects_table(builder(case.what), &lk, n);
            if (&eff, decl.out, decl.dst) != (&table.0, table.1, table.2) {
                wrong.push(format!("{on} declares {:?}, the table's {table:?}", (&eff, decl.out, decl.dst)));
            }
            if let Err(e) = recorded_as(&b.r, node, &eff, decl) {
                wrong.push(format!("{on}, as recorded: {e}"));
            }
            if let Err(e) = left_apart(&b.r, node, &eff) { wrong.push(format!("{on}: {e}")); }
        }
        if wrong.is_empty() { Ok(()) } else { Err(wrong.join("\n  ")) }
    }

    /// No source that a launch leaves as it was has a byte of one that it writes: the audit of the effects hashes the
    /// first before and after the launch, and would call it changed
    fn left_apart(r: &Rec, node: Tn, eff: &[Eff]) -> Result<(), String> {
        let span = |k: usize| {
            let t = r.src(node, k)?;
            let (root, offs) = match r.mem(t) { Mem::View { root, offs } => (root, offs), _ => (t, 0) };
            Some((root, offs, offs + r.d(t).checked_nbytes()?))
        };
        for (k, _) in eff.iter().enumerate().filter(|(_, e)| !matches!(e, Eff::In | Eff::Order)) {
            for (j, e) in eff.iter().enumerate().filter(|(_, e)| matches!(e, Eff::In | Eff::Order)) {
                let (Some(a), Some(b)) = (span(k), span(j)) else { continue };
                if a.0 == b.0 && a.1 < b.2 && b.1 < a.2 {
                    return Err(format!("source {j}, {e:?}, has bytes of source {k}, which the launch writes"));
                }
            }
        }
        Ok(())
    }

    /// The builder a case's name begins with
    fn builder(what: &str) -> &str { what.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("") }

    /// The builder that line `l` of ops/ begins, by its first argument, and whether it is `unsafe`
    fn builder_of(l: &str) -> Option<(&str, bool)> {
        let (sig, raw) = match l.strip_prefix("pub unsafe fn ") {
            Some(sig) => (sig, true),
            None => (l.strip_prefix("pub fn ")?, false),
        };
        Some((sig.split_once("(ctx: &Rec, ")?.0, raw))
    }

    /// The builders whose kernels take an index from a tensor's content and use it unchecked: they have a `# Safety`
    /// text, each with the conditions below, and no other builder has one. A builder that loses its rule leaves this
    /// list, and one that gets a rule enters it. The conditions are here word for word, since a wrong bound in a text
    /// is a caller's bad access: who changes one compares it with the kernel. A builder is safe once its checks are
    /// shown to be enough, each of those listed here with its proof beside its launch
    #[test]
    fn the_unchecked_indices_have_their_rules() {
        let rules: [(&str, &str); 21] = [
            ("embed_q8", "In every run, each of `ids` is a row of `table`: 0 <= id < vocab."),
            ("gather_rows", "In every run, each of `idx` is a row of `x`: 0 <= idx < n."),
            ("set_rows", "In every run, each of `idx` is a row of `a`: 0 <= idx < a's dim 1."),
            ("exl3_linear_ids", "In every run, each of `ids` is an expert of `w`: 0 <= id < `w.experts()`."),
            ("exl3_linear_shared", "In every run, each of the ids that `shared` was made from is an expert of `w`: \
                                      0 <= id < `w.experts()`."),
            ("kda_win", "In every run, each of those entries of `desc` whose row count is not 0 names a lane of `win`: \
                           0 <= lane < lanes."),
            ("kda_scan", "In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), \
                            either n = 0 or: - 0 <= lane < the lanes in `state`; - 0 <= row0, 0 < n and row0 + n <= \
                            rows; - with n > 1, 0 <= plane0 and plane0 + n − 1 <= the planes in `planes`."),
            ("kda_put", "In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), \
                           either n = 0 or: - 0 <= lane < the lanes in `win`; - 0 <= row0 + n − 1 < the rows of \
                           `conv_in`; - with `restore`, also lane < the states in `state`, and 0 <= plane0 + n − 1 < \
                           the planes in `planes`, both of `state_len` elements each."),
            ("indexer_pool", "In every run, each of `cells` is a row of both caches: 0 <= cell < dim 1 of `key`, and \
                                of `gate`, whose rows the builder does not hold to `key`'s."),
            ("lid", "In every run of a graph of fewer than 16 queries, each query's slot lies in `cache`: 0 <= \
                       `pbase` and `pbase` + `p_slot` <= p, the cache's rows."),
            ("lid_wmma", "In every run, with any number of queries, each query's slot lies in `cache`: 0 <= `pbase` \
                            and `pbase` + `p_slot` <= p, the cache's rows."),
            ("sel_expand", "In every run, each of `sel` is a pool that lies whole in the pool cells: 0 <= sel and \
                              (sel + 1) · kpool <= the elements of `pc_i`."),
            ("sparse_attn", "In every run, each of `cells` is a row of `kv`: 0 <= cell < `kv`'s dim 1, also where \
                               `mask` is −inf."),
            ("sparse_attn_wmma", "In every run, each of `cells` is a row of `kv`: 0 <= cell < `kv`'s dim 1, also \
                                    where `mask` is −inf."),
            ("sparse_attn_split", "In every run, each of `cells` whose mask is not −inf is a row of `kv`: 0 <= cell < \
                                     `kv`'s dim 1."),
            ("ngram_embedding_lanes", "In every run, each of the first `entries` entries of `desc` whose row count is \
                                         not 0 names a lane of `windows`: 0 <= lane < lanes."),
            ("ngram_put", "In every run, for each of the first `entries` entries of `desc`, (lane, row0, n, plane0), \
                             either n = 0 or: - 0 <= lane < the lanes in `windows`; - 0 <= row0 + n − 1 < the rows of \
                             `win`."),
            ("rows_mean", "In every run, each of `cells` is a row of `x`: 0 <= cell < x's dim 1."),
            ("block_choice", "In every run, each query's slot lies in `cache`: 0 <= `pbase` and `pbase` + `blocks` <= \
                                the cache's rows."),
            ("sparse_attn_kv", "In every run, each of the cells of `chosen` whose mask is not −inf is a row of `k` and \
                                  `v`: 0 <= cell < their dim 1."),
            ("sparse_attn_kv_split", "In every run, each of the cells of `chosen` whose mask is not −inf is a row of \
                                        `k` and `v`: 0 <= cell < their dim 1."),
        ];
        let safe = ["add", "scale", "mmv", "softmax_rows", "swiglu", "rms_norm", "rms_norm_gate", "l2_norm",
                    "l2_norm_add_eps", "layer_norm", "rms_norm_pair", "to_f16", "copy", "cast", "widen", "cont",
                    "concat_rows", "exl3_share", "softmax_router", "moe_combine_gated", "gdn_gate", "spread",
                    "stream_rows", "gated_residual_read", "gated_residual_mix", "gated_residual_read_blas",
                    "gated_residual_mix_blas", "gated_residual_write", "ngram_embedding", "ngram_keep", "rms_norm_rope",
                    "chosen_cells"];
        let (mut found, mut builders, mut proved) = (Vec::new(), 0, Vec::new());
        for (f, text) in SOURCES.iter().filter(|(f, _)| f.starts_with("ops/")) {
            let mut doc: Vec<&str> = Vec::new();
            for l in text.lines() {
                if let Some(said) = l.strip_prefix("///") { doc.push(said.trim()); }
                if l.starts_with("///") || l.starts_with("#[") { continue; }
                // each unsafe one is a builder, its first argument spelled as `roundtrip` looks for it
                assert!(!l.starts_with("pub unsafe fn ") || builder_of(l).is_some(), "{f}: {l}");
                if let Some((name, raw)) = builder_of(l) {
                    builders += 1;
                    if !raw { proved.push(name); }
                    let rule = doc.iter().position(|l| *l == "# Safety").map(|k| doc[k + 1..].join(" "));
                    assert!(raw || rule.is_none(), "{name}: a rule, and safe");
                    found.extend(rule.map(|rule| (name, rule)));
                }
                doc.clear();
            }
        }
        assert_eq!(builders, 76, "the builders read");
        assert_eq!(proved, safe, "the safe ones");
        assert_eq!(found.iter().map(|(f, _)| *f).collect::<Vec<_>>(), rules.map(|(f, _)| f), "who has a rule");
        for ((f, rule), (_, said)) in found.iter().zip(rules) {
            assert!(rule.contains(said), "{f}'s rule: {rule}\nnot as here: {said}");
        }
    }

    /// The experts' grouped GEMMs have no rule on their ids, since their kernels clamp each one where they read it: the
    /// three reads in their part of the kernels' exl3.rs, as text. No test of this crate runs a kernel
    #[test]
    fn the_grouped_gemms_clamp_their_ids() {
        let kernels = include_str!("../../../kernels-rs/gpu/src/exl3.rs");
        let (_, kernels) = kernels.split_once("// ---- the grouped expert GEMM for prefill").expect("their part");
        let reads: Vec<&str> = kernels.lines().map(str::trim).filter(|l| l.contains("ids.add(")).collect();
        let clamped = "let e = (unsafe { *ids.add(s) }.max(0) as usize).min(experts as usize - 1);";
        assert_eq!(reads, ["let expert = |s: usize| (unsafe { *ids.add(s) }.max(0) as usize).min(experts - 1);",
                           clamped, clamped]);
    }

    /// A Gu is exl3_moe_gu's node, as exl3_moe_down takes it: its fields are private to ops/moe.rs, whose code makes
    /// one in exl3_moe_gu alone, a function by function count of its struct expressions
    #[test]
    fn gu_made_by_exl3_moe_gu_alone() {
        let code = include_str!("ops/moe.rs").split("\n#[cfg(test)]").next().unwrap_or_default();
        let (mut within, mut made) = ("", Vec::new());
        for l in code.lines().map(str::trim_start).filter(|l| !l.starts_with("//")) {
            let head = ["pub unsafe fn ", "unsafe fn ", "pub fn ", "fn "].iter().find_map(|p| l.strip_prefix(p));
            if let Some(f) = head.and_then(|f| f.split(['(', '<']).next()) {
                within = f;
            }
            let ident = |c: char| c.is_alphanumeric() || c == '_';
            let literal = l.match_indices("Gu {").any(|(at, _)| !l[..at].ends_with(ident));
            if literal && !["pub struct Gu {", "impl Gu {"].contains(&l) {
                made.push(within);
            }
        }
        assert_eq!(made, ["exl3_moe_gu"], "the functions that make a Gu");
    }

    /// exl3_moe_down takes a down stack of its Gu's experts and sizes alone: over the table's Gu of 6 experts and 2 ×
    /// 768 outputs, the stack of 6 that takes 768 and gives 1,536 builds, and one with a dim of the three otherwise is
    /// refused
    #[test]
    fn down_refuses_other_stacks() {
        for (nts, kts, experts) in [(96, 48, 6), (96, 48, 5), (96, 48, 7), (96, 32, 6), (96, 64, 6), (64, 48, 6),
                                    (48, 96, 6), (128, 64, 6)] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let gu = unsafe { gu(&mut b) }.expect("the table's Gu");
            let down = stack(&mut b, "down", [32, nts, kts, experts]).expect("a stack");
            let made = unsafe { exl3_moe_down(&b.r, gu, down, 6.5) }.map(|_| ());
            let want = match (nts, kts, experts) {
                (96, 48, 6) => Ok(()),
                _ => Err(format!("moe::exl3_moe_down: 2·inter = d_model, a stack of gu's 6 experts; {kts} x {nts} \
                                  tiles, {experts} experts")),
            };
            assert_eq!(made, want, "{kts} x {nts} tiles, {experts} experts");
        }
    }

    /// exl3_moe_gu takes gate and up of one size alone, as one launch reads both by gate's: over 6 experts' gate of 192
    /// inputs, 768 outputs and K 2, the same up builds, and one with K 3, or with a dim otherwise, is refused
    #[test]
    fn gu_refuses_an_up_unlike_its_gate() {
        for up in [[32, 48, 12, 6], [48, 48, 12, 6], [32, 32, 12, 6], [32, 48, 16, 6], [32, 48, 12, 5], [32, 48, 12, 7]] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (x, ids) = (b.t("x", F32, &[192, 1, 15]), b.t("ids", I32, &[5, 15]));
            let [gate, up_stack] = [("gate", [32, 48, 12, 6]), ("up", up)].map(|(w, ne)| stack(&mut b, w, ne).expect(w));
            let made = unsafe { exl3_moe_gu(&b.r, x, ids, gate, up_stack) }.map(|_| ());
            let want = if up == [32, 48, 12, 6] { Ok(()) } else {
                Err("moe::exl3_moe_gu: x F32 [in, 1, nt], ids I32 [n_used, nt], gate and up stacks alike, contiguous; 75 \
                     slots".to_string())
            };
            assert_eq!(made, want, "up of {up:?}");
        }
    }

    /// The checked weights are three tensors that belong together: with one of them of another type, a size less or
    /// more in a dim, one of another count of experts, or one not contiguous, there is none; and a matrix is one, a
    /// stack any number of them
    #[test]
    fn checked_weights_refuse_what_is_not_theirs() {
        let of = |stack: bool, trellis: (Ty, [i64; 4]), suh: (Ty, [i64; 2]), svh: (Ty, [i64; 2]), far: Option<usize>| {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let [mut t, mut u, mut v] = [b.t("t", trellis.0, &trellis.1), b.t("u", suh.0, &suh.1), b.t("v", svh.0, &svh.1)];
            // one of the three as a view whose dims from 1 on are further apart than they are long
            if let Some(w) = far.and_then(|k| [&mut t, &mut u, &mut v].into_iter().nth(k)) {
                let d = b.r.d(*w);
                let of = b.t("far", d.ty, &[2 * d.ne[0], d.ne[1], d.ne[2], d.ne[3]]);
                *w = b.strided("its view", of, d.ne, [2 * d.nb[1], 2 * d.nb[2], 2 * d.nb[3]]);
            }
            let made = if stack {
                Exl3Stack::new(&b.r, t, u, v).map(|w| (w.dims(), w.experts()))
            } else {
                Exl3Matrix::new(&b.r, t, u, v).map(|w| (w.dims(), 1))
            };
            made.map_err(|e| e.split(':').take(3).collect::<Vec<_>>().join(":"))
        };
        for (stack, n) in [(false, 1), (true, 1), (true, 6)] {
            let who = if stack { "weights::Exl3Stack" } else { "weights::Exl3Matrix" };
            let (t, u, v) = ((I16, [48, 40, 24, n]), (F32, [384, n]), (F32, [640, n]));
            assert_eq!(of(stack, t, u, v, None), Ok((Exl3Dims { k: 3, kts: 24, nts: 40 }, n)), "{who} of {n}");
            for far in (0..3).filter(|&k| k == 0 || n > 1) {
                assert_eq!(of(stack, t, u, v, Some(far)).err().as_deref(), Some(who), "{who} of {n}, {far} not contiguous");
            }
            for ty in [F16, I32] {
                for (t, u, v) in [((ty, t.1), u, v), (t, (ty, u.1), v), (t, u, (ty, v.1))] {
                    assert_eq!(of(stack, t, u, v, None).err().as_deref(), Some(who), "{who}: {t:?} {u:?} {v:?}");
                }
            }
            for by in [-1, 1] {
                let mut other = vec![];
                for k in 1..4 { let mut t = t; t.1[k] += by; other.push((t, u, v)); }
                for k in 0..2 { let mut u = u; u.1[k] += by; other.push((t, u, v)); }
                for k in 0..2 { let mut v = v; v.1[k] += by; other.push((t, u, v)); }
                for (t, u, v) in other {
                    assert_eq!(of(stack, t, u, v, None).err().as_deref(), Some(who), "{who}: {t:?} {u:?} {v:?}");
                }
            }
            // empty in a dim, with the scales that go with it
            for (t, u, v) in [([0, 40, 24, n], [384, n], [640, n]), ([48, 0, 24, n], [384, n], [0, n]),
                              ([48, 40, 0, n], [0, n], [640, n]), ([48, 40, 24, 0], [384, 0], [640, 0])] {
                let made = of(stack, (I16, t), (F32, u), (F32, v), None);
                assert_eq!(made.err().as_deref(), Some(who), "{who}: {t:?}");
            }
            // more of the scales in a dim past the experts'
            for more in [[1, 2], [2, 1]] {
                let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
                let [t, u, v] = weights(&mut b, "w", t.1);
                let (u2, v2) = (b.t("suh of more", F32, &[384, n, more[0], more[1]]),
                                b.t("svh of more", F32, &[640, n, more[0], more[1]]));
                for (u, v) in [(u2, v), (u, v2)] {
                    let refused = if stack { Exl3Stack::new(&b.r, t, u, v).is_err() } else {
                        Exl3Matrix::new(&b.r, t, u, v).is_err()
                    };
                    assert!(refused, "{who} of {n}: scales of {more:?} more");
                }
            }
            // the scales of each other
            assert_eq!(of(stack, t, v, u, None).err().as_deref(), Some(who), "{who}: suh for svh");
        }
        let (t, u, v) = ((I16, [48, 40, 24, 6]), (F32, [384, 6]), (F32, [640, 6]));
        assert!(of(false, t, u, v, None).is_err(), "a matrix of 6 experts");
    }

    /// Checked weights and a Gu are of the recording they were made in: no builder takes one in another recording, or
    /// in the same Rec cleared, where the same places hold other tensors -- here the good trellis, and scales of other
    /// types and sizes. The text is the same whichever recordings they are
    #[test]
    fn no_builder_takes_what_another_recording_checked() {
        type Call = unsafe fn(&Rec, [Tn; 2], &Exl3Counters, Exl3Matrix, Exl3Stack) -> Result<Tn, String>;
        let calls: [(&str, Call); 7] = [
            ("exl3::exl3_linear", |r, [x, _], c, w, _| unsafe { exl3_linear(r, x, w, c) }),
            ("exl3::exl3_linear_ids", |r, [x, ids], c, _, w| unsafe { exl3_linear_ids(r, x, ids, w, c) }),
            ("exl3::exl3_linear_shared", |r, [x, ids], c, _, w| unsafe {
                exl3_linear_shared(r, x, &exl3_share(r, ids)?, w, c)
            }),
            ("exl3::exl3_fold", |r, _, _, w, _| unsafe { exl3_fold(r, w) }),
            ("exl3::exl3_fold_t", |r, _, _, w, _| unsafe { exl3_fold_t(r, w) }),
            ("moe::exl3_moe_gemm", |r, [x, ids], _, _, w| unsafe { exl3_moe_gemm(r, x, ids, w, true) }),
            ("moe::exl3_moe_gu", |r, [x, ids], _, _, w| unsafe { exl3_moe_gu(r, x, ids, w, w).map(|g| g.gu()) }),
        ];
        // SAFETY: nothing copies, runs over or reads them
        let counters = unsafe { Exl3Counters::fake(1 << 40, 8) };
        // x and ids that fit both kinds, then a matrix's tensors and a stack's, `good` or scales that are not
        let record = |r: &Rec, good: bool| {
            let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
            let given = [t(F32, &[256, 1, 1]), t(I32, &[1, 1])];
            let scale = |ne: &[i64]| if good { t(F32, ne) } else { t(I32, &[5]) };
            let m = [t(I16, &[32, 16, 16]), scale(&[256]), scale(&[256])];
            (given, m, [t(I16, &[32, 16, 16, 6]), scale(&[256, 6]), scale(&[256, 6])])
        };
        let checked = |r: &Rec| {
            let (given, m, s) = record(r, true);
            (given, Exl3Matrix::new(r, m[0], m[1], m[2]).expect("a matrix"),
             Exl3Stack::new(r, s[0], s[1], s[2]).expect("a stack"))
        };
        let gu_of = |r: &Rec| {
            let (x, ids) = (r.input(F32, &[256, 1, 1]).expect("x"), r.input(I32, &[1, 1]).expect("ids"));
            let (_, _, w) = checked(r);
            let down = [r.input(I16, &[32, 32, 16, 6]), r.input(F32, &[256, 6]), r.input(F32, &[512, 6])]
                .map(|t| t.expect("down's"));
            let down = Exl3Stack::new(r, down[0], down[1], down[2]).expect("down");
            (unsafe { exl3_moe_gu(r, x, ids, w, w) }.expect("a Gu"), down)
        };
        let refused = |what: &str| format!("{what}: weights, a Gu, a stream, a choice or a table of \
                                            another recording, or of this Rec before it was cleared");
        for (what, call) in calls {
            let (a, b) = (Rec::new(), Rec::new());
            let (given, m, s) = checked(&a);
            assert_eq!(unsafe { call(&a, given, &counters, m, s) }.map(|_| ()), Ok(()), "{what} in its own recording");
            assert_eq!(record(&b, false).0, given, "the same places");
            let other = unsafe { call(&b, given, &counters, m, s) }.map(|_| ());
            assert_eq!(other, Err(refused(what)), "{what} in another Rec");
            a.clear();
            record(&a, false);
            let cleared = unsafe { call(&a, given, &counters, m, s) }.map(|_| ());
            assert_eq!(cleared, Err(refused(what)), "{what} after a clear");
        }
        let what = "moe::exl3_moe_down";
        let (a, b) = (Rec::new(), Rec::new());
        let (gu, down) = gu_of(&a);
        assert_eq!(unsafe { exl3_moe_down(&a, gu, down, 6.5) }.map(|_| ()), Ok(()), "{what} in its own recording");
        // a Gu of another recording with weights of this one, then the other way about
        let ((gu_a, down_a), (gu_b, down_b)) = (gu_of(&a), gu_of(&b));
        assert_eq!(unsafe { exl3_moe_down(&b, gu_a, down_b, 6.5) }.map(|_| ()), Err(refused(what)), "a Gu");
        assert_eq!(unsafe { exl3_moe_down(&b, gu_b, down_a, 6.5) }.map(|_| ()), Err(refused(what)), "a down stack");
        let (gu, _) = gu_of(&a);
        a.clear();
        let (_, down) = gu_of(&a);
        assert_eq!(unsafe { exl3_moe_down(&a, gu, down, 6.5) }.map(|_| ()), Err(refused(what)), "a Gu after a clear");
    }

    /// Checking weights allocates nothing, a prefill chunk's hundreds of them, nor does the clear that ends a
    /// recording, once warm, whose number it renews
    #[test]
    fn checked_weights_and_a_clear_allocate_nothing() {
        let r = Rec::new();
        let record = || {
            let t = |ty, ne: &[i64]| r.input(ty, ne).expect("an input");
            (t(I16, &[32, 96, 48, 6]), t(F32, &[768, 6]), t(F32, &[1536, 6]), t(I16, &[32, 96, 48]), t(F32, &[768]),
             t(F32, &[1536]))
        };
        record();
        engine_thread();
        let before = tally();
        for _ in 0..100 {
            r.clear();
            let (t, u, v, mt, mu, mv) = record();
            assert!(Exl3Stack::new(&r, t, u, v).is_ok() && Exl3Matrix::new(&r, mt, mu, mv).is_ok());
        }
        let made = tally() - before;
        let boxed = black_box(Box::new(1u64));
        assert_eq!((made, tally() - before), (0, 1), "{boxed}: the counter counts, and 100 recordings add none");
    }

    /// No trellis whose tiles are not 16K words is decoded, and none makes checked weights, which are how the other
    /// builders take one: 2.5 and 3.5 bits (40 and 56 words) and the counts that packs have for other tensors are
    /// refused by name, and exl3_moe_ffn_fits says no to one in any of the three stacks
    #[test]
    fn no_builder_takes_a_half_rate() {
        type Make = fn(&mut Tensors, i64) -> Result<(), String>;
        let makes: [(&str, Make); 3] = [
            ("exl3::exl3_dequant", |b, words| unsafe {
                let [trellis, ..] = weights(b, "w", [words, 40, 24, 1]);
                exl3_dequant(&b.r, trellis).map(|_| ())
            }),
            ("weights::Exl3Matrix", |b, words| matrix(b, "w", [words, 40, 24, 1]).map(|_| ())),
            ("weights::Exl3Stack", |b, words| stack(b, "w", [words, 40, 24, 6]).map(|_| ())),
        ];
        for (what, make) in makes {
            for words in [32, 48, 8, 40, 41, 56, 65, 776] {
                let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
                let want = match words % 16 {
                    0 => Ok(()),
                    _ => Err(format!("{what}: a trellis of {words} words a tile, not a multiple of 16: the kernels \
                                      take whole bit rates")),
                };
                assert_eq!(make(&mut b, words), want, "{what}, {words} words a tile");
            }
        }
        let fits = |[gate, up, down]: [i64; 3]| {
            exl3_moe_ffn_fits(&Desc::new(I16, &[gate, 48, 12, 6]), &Desc::new(I16, &[up, 48, 12, 6]),
                              &Desc::new(I16, &[down, 96, 48, 6]))
        };
        for (words, want) in [([32, 32, 32], true), ([48, 48, 32], true), ([32, 32, 48], true), ([32, 48, 32], false),
                              ([64, 64, 32], false), ([32, 32, 64], false), ([16, 16, 32], false),
                              ([40, 40, 32], false), ([32, 40, 32], false), ([40, 32, 32], false),
                              ([32, 32, 40], false), ([32, 32, 56], false), ([56, 56, 56], false),
                              ([128, 128, 32], false), ([32, 32, 128], false)] {
            assert_eq!(fits(words), want, "gate, up and down of {words:?} words a tile");
        }
    }

    /// No lowering takes a half rate, whatever made its node: each launch of the table's cases that reads EXL3
    /// trellises is refused with them at 2.5 and 3.5 bits, at half a bit, at none, below none and at a K that is 2 only
    /// in 32 bits, and each of those launches is lowered as it is in some case
    #[test]
    fn no_lowering_takes_a_half_rate() {
        let mut reached = BTreeSet::new();
        for case in cases() {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let t = (case.call)(&mut b).unwrap_or_else(|e| panic!("{}: {e}", case.what));
            b.r.sink(t);
            let mut p = Planned::default();
            b.r.finish(None, &mut p).expect("a plan");
            for op in &p.tape().ops {
                let (d, srcs) = passed(&p, op);
                let lower = |s: &[T]| op.lk.lower()(&mut |_| (), &d, s, &op.lk.params());
                if srcs.iter().all(|s| s.ty != I16) { continue; }
                // a case may be one that its launcher refuses, for its tiles
                if lower(&srcs) == Ok(()) { reached.insert(op.lk.name()); }
                for words in [40, 56, 8, 0, -32, 16 * ((1 << 32) + 2)] {
                    // gate's and up's both, so that they are alike and the rate alone is wrong
                    let at_rate = |s: T| T { ne: [words, s.ne[1], s.ne[2], s.ne[3]], ..s };
                    let wrong = srcs.map(|s| if s.ty == I16 { at_rate(s) } else { s });
                    let e = "words a tile: the kernels take 16K, K a whole number of bits";
                    assert_eq!(lower(&wrong), Err(format!("a trellis of {words} {e}")), "{}", case.what);
                }
            }
        }
        let all = ["exl3_dequant", "exl3_fold", "exl3_fold_t", "exl3_linear", "exl3_linear_ids", "exl3_linear_shared",
                   "exl3_moe_down", "exl3_moe_gemm", "exl3_moe_gu"];
        assert_eq!(reached.into_iter().collect::<Vec<_>>(), all, "the launches over a trellis");
    }

    /// exl3_moe_gu launches gate and up at gate's K and dims, so its lowering refuses an up trellis of others, which it
    /// would read at gate's strides: past its end where gate's K is the higher one
    #[test]
    fn gate_and_up_are_lowered_alike() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let made = unsafe { gu(&mut b) }.expect("the table's");
        b.r.sink(made.gu());
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let op = p.tape().ops[0];
        let (d, srcs) = passed(&p, &op);
        let lowered = |gate: [i64; 4], up: [i64; 4]| {
            let (mut s, mut steps) = (srcs, Vec::new());
            (s[2].ne, s[3].ne) = (gate, up);
            op.lk.lower()(&mut |made| steps.push(Step::of(made)), &d, &s, &op.lk.params()).map(|()| steps)
        };
        let of = |words| [words, 48, 12, 6];
        let [two, three] = [32, 48].map(|words| lowered(of(words), of(words)).expect("gate and up alike"));
        assert!(two.len() == 5 && three.len() == 5 && two != three, "two rates, two sets of launches");
        for (gate, up) in [(of(32), of(48)), (of(48), of(32)), (of(32), of(40)), (of(32), [32, 48, 12, 5]),
                           (of(32), [32, 32, 12, 6]), (of(32), [32, 48, 8, 6])] {
            assert_eq!(lowered(gate, up), Err(format!("exl3_moe_gu: gate's trellis {gate:?} and up's {up:?}")));
        }
    }

    /// hc_post's launch has d, hc and rows from the residual and strides from each source, so a source of any other
    /// shape is refused, one of as many elements too. One of the right shape is taken at any strides of whole elements,
    /// but for the rows of x and residual, which are contiguous
    #[test]
    fn hc_post_takes_no_other_shape() {
        // x, residual, post and comb of 5 streams and 3 rows of 32
        type Shapes = [&'static [i64]; 4];
        let good: Shapes = [&[32, 3], &[32, 5, 3], &[5, 3], &[5, 5, 3]];
        let builds = |shapes: Shapes, tys: [Ty; 4]| {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let [x, residual, post, comb] = from_fn(|k| b.t(["x", "residual", "post", "comb"][k], tys[k], shapes[k]));
            unsafe { hc_post(&b.r, x, residual, post, comb) }.map(|_| ())
        };
        let refused = |r: Result<(), String>| r.is_err_and(|e| e.starts_with("hc::hc_post: "));
        for x in [F32, F16] { assert_eq!(builds(good, [x, F32, F32, F32]), Ok(()), "x {x:?}"); }
        for k in 0..4 {
            let mut tys = [F32; 4];
            tys[k] = if k == 0 { I32 } else { F16 };
            assert!(refused(builds(good, tys)), "source {k} of {:?}", tys[k]);
        }
        let others: [(usize, &[&'static [i64]]); 4] = [
            (0, &[&[32, 4], &[32, 2], &[31, 3], &[96], &[32, 3, 2], &[32, 3, 1, 2]]),
            (1, &[&[32, 5, 2], &[32, 4, 3], &[32, 6, 3], &[32, 15], &[32, 5, 3, 2]]),
            (2, &[&[15], &[3, 5], &[5, 2], &[4, 3], &[5, 4], &[5], &[5, 3, 2]]),
            (3, &[&[75], &[25, 3], &[5, 15], &[5, 5, 2], &[5, 4, 3], &[4, 5, 3], &[5, 5], &[5, 5, 3, 2]]),
        ];
        for (k, shapes) in others {
            for &ne in shapes {
                let mut all = good;
                all[k] = ne;
                assert!(refused(builds(all, [F32; 4])), "source {k} of {ne:?}");
            }
        }
        // each source in turn a view at strides of its own: `gap` bytes more from one place in dim 1 to the next
        let gaps = [(0, F32, 4, true), (0, F32, 2, false), (0, F16, 2, true), (0, F16, 1, false), (1, F32, 4, true),
                    (1, F32, 2, false), (2, F32, 4, true), (2, F32, 2, false), (3, F32, 4, true), (3, F32, 2, false)];
        for (k, ty, gap, takes) in gaps {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let mut src = from_fn(|k| b.t("source", F32, good[k]));
            let (all, d) = (b.t("all", ty, &[4096]), Desc::new(ty, good[k]));
            let nb1 = d.nb[1] + gap;
            let nb2 = nb1 * d.ne[1] as usize;
            src[k] = b.strided("view", all, d.ne, [nb1, nb2, nb2 * d.ne[2] as usize]);
            let [x, residual, post, comb] = src;
            let made = unsafe { hc_post(&b.r, x, residual, post, comb) }.map(|_| ());
            assert!(if takes { made == Ok(()) } else { refused(made) }, "source {k}, {ty:?}, {gap} bytes more");
        }
        // residual and comb in turn with 2 bytes more from one place in dim 2 to the next, and nothing in dim 1
        for k in [1, 3] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let mut src = from_fn(|k| b.t("source", F32, good[k]));
            let (all, d) = (b.t("all", F32, &[4096]), Desc::new(F32, good[k]));
            src[k] = b.strided("view", all, d.ne, [d.nb[1], d.nb[2] + 2, d.nb[3]]);
            let [x, residual, post, comb] = src;
            assert!(refused(unsafe { hc_post(&b.r, x, residual, post, comb) }.map(|_| ())), "source {k}, dim 2");
        }
        // post and comb in turn with places in dim 0 that are whole floats apart, then not
        for (k, apart, takes) in [(2, 16, true), (2, 14, false), (3, 24, true), (3, 22, false)] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let mut src = from_fn(|k| b.t("source", F32, good[k]));
            let (all, d) = (b.t("all", F32, &[4096]), Desc::new(F32, good[k]));
            let of = b.strided("rows", all, [d.ne[1], d.ne[0], d.ne[2], 1], [apart, 400, 1200]);
            src[k] = b.transposed("view", of);
            let [x, residual, post, comb] = src;
            let made = unsafe { hc_post(&b.r, x, residual, post, comb) }.map(|_| ());
            assert!(if takes { made == Ok(()) } else { refused(made) }, "source {k}, {apart} bytes apart in dim 0");
        }
        // each in turn with its first two dims swapped: post and comb may be, the rows of x and residual are contiguous
        for (k, takes) in [(0, false), (1, false), (2, true), (3, true)] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let mut src = from_fn(|k| b.t("source", F32, good[k]));
            let mut ne = good[k].to_vec();
            ne.swap(0, 1);
            let of = b.t("swapped", F32, &ne);
            src[k] = b.transposed("view", of);
            let [x, residual, post, comb] = src;
            let made = unsafe { hc_post(&b.r, x, residual, post, comb) }.map(|_| ());
            assert!(if takes { made == Ok(()) } else { refused(made) }, "source {k} transposed");
        }
    }

    /// row_stride against the places of the rows, counted one by one: every shape of up to 3 by 3 by 3 rows, some of
    /// none, at every mix of a few strides. It gives a stride where each row lies that far past the one before it, a
    /// whole number of floats, and None elsewhere
    #[test]
    fn row_stride_is_where_the_rows_lie() {
        let (dims, strides) = ([0, 1, 2, 3], [0, 80, 82, 96, 160, 192, 240, 288, 480, 576]);
        let (mut given, mut none) = (0, 0);
        for n in 0..64 {
            let ne = [20, dims[n % 4], dims[n / 4 % 4], dims[n / 16]];
            for b in 0..1000 {
                let nb = [4, strides[b % 10], strides[b / 10 % 10], strides[b / 100]];
                let mut places = Vec::new();
                for i3 in 0..ne[3] as usize {
                    for i2 in 0..ne[2] as usize {
                        places.extend((0..ne[1] as usize).map(|i1| i1 * nb[1] + i2 * nb[2] + i3 * nb[3]));
                    }
                }
                let step = places.get(1).copied().unwrap_or(80);
                let even = places.iter().enumerate().all(|(r, &at)| at == r * step) && step % 4 == 0;
                let want = even.then_some((step / 4) as u32);
                assert_eq!(super::row_stride(F32, &ne, &nb), want, "{ne:?} at {nb:?}");
                if want.is_some() { given += 1 } else { none += 1 }
            }
        }
        assert!(given > 1000 && none > 10_000, "{given} at one stride, {none} not");
        assert_eq!(super::row_stride(F16, &[20, 1, 1, 1], &[4, 80, 80, 80]), None, "another type");
        assert_eq!(super::row_stride(F32, &[20, 1, 1, 1], &[8, 80, 80, 80]), None, "floats apart");
        assert_eq!(super::row_stride(F32, &[20, 1 << 62, 2, 1], &[4, 8, 0, 0]), None, "2^65 B on, not 0");
        for (bytes, want) in [((1 << 34) - 4, Some(u32::MAX)), ((1 << 34) + 80, None)] {
            assert_eq!(super::row_stride(F32, &[20, 2, 1, 1], &[4, bytes, 0, 0]), want, "rows {bytes} bytes apart");
        }
    }

    /// No lowering cuts a size to 32 bits. Every launch of the table lowered again with one field 2^32 (elements) more,
    /// a dim of its output or of a source, or the stride of a dim of more than one step: where the launch depends on
    /// that field, which a few small changes tell, it is refused or another one, never the same, as one with the low
    /// word would be
    #[test]
    fn a_size_past_32_bits_makes_no_launch_of_its_low_word() {
        const OVER: i64 = 1 << 32;
        let (mut taken, mut refused, mut cut) = (0, 0, Vec::new());
        for case in cases() {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let t = (case.call)(&mut b).unwrap_or_else(|e| panic!("{}: {e}", case.what));
            b.r.sink(t);
            let mut p = Planned::default();
            b.r.finish(None, &mut p).expect("a plan");
            for op in &p.tape().ops {
                let (d, srcs) = passed(&p, op);
                let made = |of: &[T]| {
                    let mut steps = Vec::new();
                    op.lk.lower()(&mut |m| steps.push(Step::of(m).text()), &of[0], &of[1..], &op.lk.params())
                        .map(|()| steps)
                };
                let all: Vec<T> = once(d).chain(srcs).collect();
                let as_is = made(&all);
                if as_is.is_err() { continue; }
                for (i, k, stride) in (0..all.len()).flat_map(|i| (0..8).map(move |k| (i, k % 4, k > 3))) {
                    if all[i].data.is_null() || (stride && all[i].ne[k] <= 1) { continue; }
                    let with = |more: i64| {
                        let mut of = all.clone();
                        if stride { of[i].nb[k] += more as usize * of[i].ty.size() } else { of[i].ne[k] += more }
                        made(&of)
                    };
                    if [1, 2, 16, 128].iter().all(|&n| with(n) == as_is) { continue; }
                    taken += 1;
                    let made = with(OVER);
                    if made.is_err() { refused += 1; }
                    if made == as_is {
                        let field = if stride { "stride" } else { "dim" };
                        cut.push(format!("{} {}: {field} {k} of tensor {i}", case.what, op.lk.name()));
                    }
                }
            }
        }
        assert!(cut.is_empty(), "cut to 32 bits:\n{}", cut.join("\n"));
        eprintln!("{taken} fields that a launch depends on, {refused} refused past 32 bits");
        assert!(taken > 800 && refused > 800, "too few of either");
    }

    /// The helpers that take a size to a launch's 32 bits, by hand: each at the last value that fits and one past it,
    /// a product at one past an i64 too, whose low word is 0; and a stride that is not whole elements. A dim of 1 or
    /// none has its stride's low word, whatever it is: `Rec::permute` leaves one of 2^64 less some there
    #[test]
    fn a_size_fits_or_is_refused() {
        const OVER: i64 = 1 << 32;
        assert_eq!([0, OVER - 1, OVER, -1].map(|n| super::fits::<u32>(n).ok()), [Some(0), Some(u32::MAX), None, None]);
        assert_eq!([(1 << 31) - 1, 1 << 31].map(|n| super::fits::<i32>(n).ok()), [Some(i32::MAX), None]);
        let products: [(&[i64], Option<i64>); 6] = [
            (&[], Some(1)), (&[3, 5, 7], Some(105)), (&[OVER, 1 << 30], Some(1 << 62)), (&[OVER, OVER], None),
            (&[OVER, OVER, 0], None), (&[0, OVER], Some(0)),
        ];
        for (dims, want) in products {
            assert_eq!(super::product::<i64>(dims).ok(), want, "{dims:?}");
            assert_eq!(super::product::<u32>(dims).ok(), want.and_then(|n| u32::try_from(n).ok()), "{dims:?}");
        }
        let (most, over) = (4 * (OVER as usize - 1), 4 * OVER as usize);
        let strides = [(2, 8, Some(2)), (2, 10, None), (2, 0, Some(0)), (2, most, Some(u32::MAX)), (2, over, None),
                       (2, usize::MAX - 3, None), (1, 10, Some(2)), (1, over + 8, Some(2)),
                       (1, usize::MAX - 3, Some(u32::MAX)), (0, over + 8, Some(2))];
        for (n, nb, want) in strides {
            assert_eq!(super::stride_in(n, nb, 4), want, "{n} at {nb} B");
            for k in 0..4 {
                let (mut ne, mut stride) = ([2; 4], [4; 4]);
                (ne[k], stride[k]) = (n, nb);
                let (d, t) = (Desc { ty: F32, ne, nb: stride }, T { data: null_mut(), ty: F32, ne, nb: stride });
                let took = (super::strided(&d), super::step(&t, k).ok());
                assert_eq!(took, (want.is_some(), want), "dim {k}: {n} at {nb} B");
                // the copy kernels take no empty tensor
                let got = super::shape_of(&t).map(|(n, s)| (n[k] as i64, s[k]));
                assert_eq!(got, want.filter(|_| n > 0).map(|s| (n, s)), "dim {k}: {n} at {nb} B");
                ne[k] = OVER;
                assert!(!super::strided(&Desc { ne, ..d }) && super::shape(F32, &ne, &[4; 4]).is_none(), "dim {k}");
            }
        }
    }

    /// The casts to 32 bits in the lowerings and the builders, as text: none of a size, which goes through `fits` and
    /// `stride_in`. Those here are a bool's, a constant's, and the stride of a dim of 1, which no launch steps along
    #[test]
    fn no_size_is_cut() {
        let mut casts = Vec::new();
        for (f, text) in SOURCES.iter().filter(|(f, _)| *f == "ops.rs" || f.starts_with("ops/")) {
            let code = non_test(text).unwrap_or_else(|e| panic!("{f}: {e}"));
            for ty in ["u32", "i32", "u16", "i16", "u8", "i8"] {
                let cast = format!(" as {ty}");
                casts.extend(code.match_indices(&cast).filter(|(at, _)| {
                    !code[at + cast.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
                }).map(|(at, _)| {
                    let line = code[..at].rfind('\n').map_or(0, |k| k + 1);
                    let from = code[line..at].rfind([' ', '(', '[']).map_or(line, |k| line + k + 1);
                    (*f, code[from..at + cast.len()].to_string())
                }));
            }
        }
        let casts: Vec<(&str, &str)> = casts.iter().map(|(f, cast)| (*f, cast.as_str())).collect();
        assert_eq!(casts, [("ops.rs", "size) as u32"), ("ops.rs", "self.decode as u32"),
                           ("ops/kda.rs", "1..=inspiral_kernel_abi::kda_scan::ENTRIES as u32")]);
    }

    /// The safe builders at the edge of 32 bits: a count, a dim, a stride of 2^32 − 1 is built, one more is the
    /// builder's Err. Built, a stride lowers, and so does a count along the grid's y; one along x is more threads than
    /// a launch takes, and its lowering's Err. And mmv's F16 weight at 4 B, not at 2, from its root's address on
    #[test]
    fn safe_builders_refuse_what_a_launch_cannot_take() {
        const MOST: i64 = u32::MAX as i64;
        type Call = fn(&mut Tensors, i64) -> Result<Tn, String>;
        // rows `n` floats apart
        fn apart(b: &mut Tensors, ty: Ty, ne: [i64; 4], dim: usize, n: i64) -> Tn {
            let all = b.t("all", ty, &[1 << 36]);
            let row = ty.size() * ne[0] as usize;
            let mut nb = [row, row * ne[1] as usize, row * (ne[1] * ne[2]) as usize];
            nb[dim - 1] = n as usize * ty.size();
            b.strided("rows", all, ne, nb)
        }
        // the n-gram embedding of `rows` tokens of `d`, its key's and its value's rows `far` floats apart, 0 where they
        // are contiguous, the tokens those of one text or of lanes
        fn embed(b: &mut Tensors, d: i64, rows: i64, far: [i64; 2], lanes: bool) -> Result<Tn, String> {
            let (x, w) = ngram(b, d, rows, 1e-6)?;
            let [key, value] = [(4 * d, far[0]), (d, far[1])].map(|(ne, n)| {
                if n == 0 { b.t("product", F32, &[ne, rows]) } else { apart(b, F32, [ne, rows, 1, 1], 1, n) }
            });
            let windows = b.t("windows", F32, &[9, d + 8]);
            if !lanes { return ngram_embedding(&b.r, x, key, value, &w, windows).map(|(x, _)| x.tensor()); }
            let desc = b.t("desc", I32, &[4, 8]);
            // SAFETY: nothing runs it
            unsafe { ngram_embedding_lanes(&b.r, x, key, value, &w, windows, desc, 1) }.map(|(x, _)| x.tensor())
        }
        let calls: [(&str, Call); 62] = [
            ("elem::add: ", |b, n| { let x = b.t("x", F32, &[n]); add(&b.r, x, x) }),
            ("elem::scale: ", |b, n| { let x = b.t("x", F32, &[n]); scale(&b.r, x, 2.0) }),
            ("elem::swiglu: ", |b, n| { let x = b.t("x", F32, &[n]); swiglu(&b.r, x, x, 1.0) }),
            ("elem::swiglu: ", |b, n| { let x = b.t("x", F16, &[n]); swiglu(&b.r, x, x, 1.0) }),
            ("elem::softmax_rows: ", |b, n| { let x = b.t("x", F32, &[1, n]); softmax_rows(&b.r, x, x, 1.0, 1) }),
            ("elem::softmax_rows: ", |b, n| {
                let (x, m) = (b.t("x", F32, &[1, n]), b.t("m", F32, &[1]));
                softmax_rows(&b.r, x, m, 1.0, n)
            }),
            ("elem::softmax_rows: ", |b, n| {
                let (x, m) = (b.t("x", F32, &[8, 2]), apart(b, F32, [8, 2, 1, 1], 1, n));
                softmax_rows(&b.r, x, m, 1.0, 1)
            }),
            ("norm::rms_norm: ", |b, n| {
                let (x, w) = (b.t("x", F32, &[1, n]), b.t("w", F32, &[1]));
                rms_norm(&b.r, x, w, 1e-6)
            }),
            ("norm::rms_norm: ", |b, n| { let x = b.t("x", F32, &[n]); rms_norm_gate(&b.r, x, x, x, 1e-6) }),
            ("norm::rms_norm: ", |b, n| {
                let (x, w) = (apart(b, F32, [8, 2, 1, 1], 1, n), b.t("w", F32, &[8]));
                rms_norm(&b.r, x, w, 1e-6)
            }),
            ("norm::rms_norm_pair: ", |b, n| {
                let (x, w) = (b.t("x", F32, &[1, n]), b.t("w", F32, &[1]));
                rms_norm_pair(&b.r, x, w, x, w, 1e-6)
            }),
            ("norm::rms_norm_pair: ", |b, n| {
                let (x, y, w) = (b.t("x", F32, &[8, 2]), apart(b, F32, [8, 2, 1, 1], 1, n), b.t("w", F32, &[8]));
                rms_norm_pair(&b.r, x, w, y, w, 1e-6)
            }),
            ("norm::l2_norm: ", |b, n| { let x = b.t("x", F32, &[1, n]); l2_norm(&b.r, x, 1e-6) }),
            ("norm::l2_norm: ", |b, n| { let x = apart(b, F32, [8, 2, 2, 2], 1, n); l2_norm(&b.r, x, 1e-6) }),
            ("norm::l2_norm: ", |b, n| { let x = apart(b, F32, [8, 2, 2, 2], 3, n); l2_norm(&b.r, x, 1e-6) }),
            ("norm::layer_norm: ", |b, n| {
                let (x, w) = (b.t("x", F32, &[1, 1, n]), b.t("w", F32, &[1]));
                layer_norm(&b.r, x, w, w, 1e-6)
            }),
            ("norm::layer_norm: ", |b, n| {
                let (x, w) = (apart(b, F32, [8, 2, 2, 2], 2, n), b.t("w", F32, &[8]));
                layer_norm(&b.r, x, w, w, 1e-6)
            }),
            // m rows
            ("elem::mmv: ", |b, n| { let (w, x) = (b.t("w", F16, &[2, n]), b.t("x", F32, &[2, 1])); mmv(&b.r, w, x) }),
            // strides, even: 2^32 - 2 and 2^32
            ("elem::mmv: ", |b, n| {
                let (w, x) = (apart(b, F16, [8, 2, 2, 1], 1, n - n % 2), b.t("x", F32, &[8, 1, 2]));
                mmv(&b.r, w, x)
            }),
            ("elem::mmv: ", |b, n| {
                let (w, x) = (b.t("w", F16, &[8, 2, 2]), apart(b, F32, [8, 2, 2, 1], 1, n - n % 2));
                mmv(&b.r, w, x)
            }),
            ("elem::mmv: ", |b, n| {
                let (w, x) = (b.t("w", F16, &[8, 2, 2]), apart(b, F32, [8, 2, 2, 1], 2, n));
                mmv(&b.r, w, x)
            }),
            ("copy::to_f16: ", |b, n| { let x = b.t("x", F32, &[1, n]); to_f16(&b.r, x) }),
            ("copy::to_f16: ", |b, n| { let x = apart(b, F32, [8, 2, 2, 1], 1, n); to_f16(&b.r, x) }),
            ("copy::to_f16: ", |b, n| { let x = apart(b, F32, [8, 2, 2, 1], 2, n); to_f16(&b.r, x) }),
            ("copy::copy: ", |b, n| { let (x, y) = (b.t("x", F32, &[n]), b.t("y", F16, &[n])); copy(&b.r, x, y) }),
            // a count of dims that each fit: 2^32 - 2^16 and 2^32
            ("copy::copy: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[1 << 16, n >> 16]), b.t("y", F32, &[n >> 16, 1 << 16]));
                copy(&b.r, x, y)
            }),
            ("copy::copy: ", |b, n| {
                let (x, y) = (apart(b, F16, [8, 2, 2, 2], 3, n), b.t("y", F32, &[64]));
                copy(&b.r, x, y)
            }),
            ("copy::copy: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[64]), apart(b, F16, [8, 2, 2, 2], 2, n));
                copy(&b.r, x, y)
            }),
            ("copy::cast: ", |b, n| { let x = b.t("x", F16, &[n]); cast(&b.r, x, F32) }),
            ("copy::cast: ", |b, n| { let x = b.t("x", F32, &[1 << 16, n >> 16]); cast(&b.r, x, F16) }),
            ("copy::cast: ", |b, n| { let x = apart(b, F16, [8, 2, 2, 2], 3, n); cast(&b.r, x, F16) }),
            // cont's, whose refusal is cast's
            ("copy::cast: ", |b, n| { let x = b.t("x", F32, &[1, n]); cont(&b.r, x) }),
            ("copy::cast: ", |b, n| { let x = apart(b, F32, [8, 2, 2, 1], 2, n); cont(&b.r, x) }),
            ("copy::widen: ", |b, n| { let x = b.t("x", F16, &[n]); widen(&b.r, x) }),
            ("copy::concat_rows: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[1, n]), b.t("y", F32, &[1, 1]));
                concat_rows(&b.r, x, y)
            }),
            ("copy::concat_rows: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[1, 1]), b.t("y", F32, &[1, n]));
                concat_rows(&b.r, x, y)
            }),
            ("copy::concat_rows: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[1 << 16, n >> 16]), b.t("y", F32, &[1 << 16, n >> 16]));
                concat_rows(&b.r, x, y)
            }),
            ("copy::concat_rows: ", |b, n| {
                let (x, y) = (b.t("x", F32, &[8, 2]), apart(b, F32, [8, 2, 1, 1], 1, n));
                concat_rows(&b.r, x, y)
            }),
            ("norm::l2_norm_add_eps: ", |b, n| { let x = b.t("x", F32, &[1, n]); l2_norm_add_eps(&b.r, x, 1e-6) }),
            ("norm::l2_norm_add_eps: ", |b, n| {
                let x = apart(b, F32, [8, 2, 2, 2], 2, n);
                l2_norm_add_eps(&b.r, x, 1e-6)
            }),
            // two channels a head and beta: 3 floats a row, of which 2^32 - 1 is a multiple
            ("kda::gdn_gate: ", |b, n| {
                let (x, v) = (b.t("x", F32, &[1, (n + 2) / 3]), b.t("v", F32, &[1]));
                gdn_gate(&b.r, x, v, v, x, 2)
            }),
            // heads, then channels
            ("kda::gdn_gate: ", |b, n| {
                let x = b.t("x", F32, &[(n + 2) / 3]);
                gdn_gate(&b.r, x, x, x, x, 2)
            }),
            ("kda::gdn_gate: ", |b, n| { let x = b.t("x", F32, &[1]); gdn_gate(&b.r, x, x, x, x, n - 1) }),
            // x's stride, then b's
            ("kda::gdn_gate: ", |b, n| {
                let (x, y, v) = (apart(b, F32, [8, 2, 1, 1], 1, n), b.t("y", F32, &[8, 2]), b.t("v", F32, &[8]));
                gdn_gate(&b.r, x, v, v, y, 2)
            }),
            ("kda::gdn_gate: ", |b, n| {
                let (x, y, v) = (apart(b, F32, [8, 2, 1, 1], 1, n), b.t("y", F32, &[8, 2]), b.t("v", F32, &[8]));
                gdn_gate(&b.r, y, v, v, x, 2)
            }),
            ("residual::spread: ", |b, n| { let x = b.t("x", F32, &[n]); spread(&b.r, x).map(|y| y.tensor()) }),
            ("residual::spread: ", |b, n| { let x = b.t("x", F32, &[1, n]); spread(&b.r, x).map(|y| y.tensor()) }),
            ("residual::spread: ", |b, n| {
                let x = apart(b, F32, [8, 2, 1, 1], 1, n);
                spread(&b.r, x).map(|y| y.tensor())
            }),
            // tokens, of the read and of the write
            ("residual::gated_residual_read: ", |b, n| {
                let ((x, w), out) = (stream(b, 16, 16, n, 1e-6)?, b.t("out", F32, &[16, n]));
                let (_, site) = gated_residual_read(&b.r, x, &w)?;
                gated_residual_write(&b.r, site, out).map(|y| y.tensor())
            }),
            // the four branches together, a multiple of 32; then the rank, of 8, and 8 floats more for a packed row
            ("residual::Mixer: ", |b, n| {
                let (x, w) = stream(b, (n & !31) / 4, 16, 1, 1e-6)?;
                gated_residual_read(&b.r, x, &w).map(|(input, _)| input)
            }),
            ("residual::Mixer: ", |b, n| {
                let (x, w) = stream(b, 16, (n & !7) - 8, 1, 1e-6)?;
                gated_residual_read(&b.r, x, &w).map(|(input, _)| input)
            }),
            // the same three where a library makes the products: its sizes are at most an i32's, half of this n
            ("residual::gated_residual_read_blas: ", |b, n| {
                let ((x, w), out) = (stream(b, 16, 16, n / 2, 1e-6)?, b.t("out", F32, &[16, n / 2]));
                let (input, site) = gated_residual_read_blas(&b.r, x, &w)?;
                b.r.sink(input);
                gated_residual_write(&b.r, site, out).map(|y| y.tensor())
            }),
            ("residual::gated_residual_read_blas: ", |b, n| {
                let (x, w) = stream(b, (n / 2 & !31) / 4, 16, 1, 1e-6)?;
                gated_residual_read_blas(&b.r, x, &w).map(|(input, _)| input)
            }),
            ("residual::gated_residual_read_blas: ", |b, n| {
                let (x, w) = stream(b, 16, n / 2 & !7, 1, 1e-6)?;
                gated_residual_read_blas(&b.r, x, &w).map(|(input, _)| input)
            }),
            // the n-gram embedding's width, the floats of its tokens' rows, and a key's and a value's stride
            ("ngram::NgramEmbedding: ", |b, n| embed(b, (n & !31) / 4, 1, [0; 2], true)),
            ("copy::concat_rows: ", |b, n| embed(b, 8, n / 16, [0; 2], false)),
            ("ngram::ngram_embedding: ", |b, n| embed(b, 8, 2, [n, 0], false)),
            ("ngram::ngram_embedding: ", |b, n| embed(b, 8, 2, [0, n], false)),
            // the floats of a branch, the tokens, and the strides of both
            ("residual::stream_rows: ", |b, n| {
                let x = b.t("x", F32, &[n, 4]);
                stream_rows(&b.r, x).map(|y| y.tensor())
            }),
            ("residual::stream_rows: ", |b, n| {
                let x = b.t("x", F32, &[1, 4, n]);
                stream_rows(&b.r, x).map(|y| y.tensor())
            }),
            ("residual::stream_rows: ", |b, n| {
                let x = apart(b, F32, [8, 4, 1, 1], 1, n);
                stream_rows(&b.r, x).map(|y| y.tensor())
            }),
            ("residual::stream_rows: ", |b, n| {
                let x = apart(b, F32, [8, 4, 2, 1], 2, n);
                stream_rows(&b.r, x).map(|y| y.tensor())
            }),
        ];
        for (i, (what, call)) in calls.into_iter().enumerate() {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let y = call(&mut b, MOST).unwrap_or_else(|e| panic!("{i}: {e}"));
            b.r.sink(y);
            let mut p = Planned::default();
            b.r.finish(None, &mut p).unwrap_or_else(|e| panic!("{i}, {what}{e}"));
            let steps: Vec<String> = (0..p.tape().ops.len()).flat_map(|op| p.tape().step_lines(op)).collect();
            let few = !steps.is_empty() && !steps.iter().any(|l| l.starts_with("refused"));
            let along_x =
                [0, 1, 2, 3, 4, 5, 7, 10, 12, 17, 24, 28, 33, 34, 35, 38, 40, 41, 42, 45, 49, 50, 55, 58].contains(&i);
            let refused = steps.iter().any(|l| l.ends_with("threads: more than a launch takes"));
            assert!(if along_x { refused } else { few }, "{i}, {what}{steps:?}");
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let over = call(&mut b, MOST + 1);
            assert!(over.as_ref().is_err_and(|e| e.starts_with(what)), "{i}, {what}{over:?}");
        }
        // the rows of several lanes, of whose windows a launch takes fewer
        for (rows, what) in [(MOST, None), (MOST + 1, Some("ngram::ngram_embedding_lanes: "))] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let made = embed(&mut b, 8, rows, [0; 2], true);
            let as_told = match &made {
                Ok(_) => what.is_none(),
                Err(e) => what.is_some_and(|what| e.starts_with(what)),
            };
            assert!(as_told, "{rows} rows of lanes: {made:?}");
        }
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        // two rows of 2^32 floats, a float apart: a stride that fits, and a length that does not
        let (x, w) = (apart(&mut b, F32, [MOST + 1, 2, 1, 1], 1, 1), b.t("w", F32, &[MOST + 1]));
        for (what, y) in [("norm::rms_norm: ", rms_norm(&b.r, x, w, 1e-6)),
                          ("norm::rms_norm_pair: ", rms_norm_pair(&b.r, x, w, x, w, 1e-6)),
                          ("residual::spread: ", spread(&b.r, x).map(|y| y.tensor()))] {
            assert!(y.as_ref().is_err_and(|e| e.starts_with(what)), "{what}{y:?}");
        }
        let ext = |key, ty, at| {
            let at = DevPtr(NonZeroU64::new(at).expect("an address"));
            Ext::fixture(ExtKey(key), Desc::new(ty, &[64]), at, Name::new("w"))
        };
        let x = b.t("x", F32, &[8, 1]);
        let roots = [(b.t("w", F16, &[64]), [true, false, true, false]),
                     (b.r.external(&ext(1, F16, 0x8000)), [true, false, true, false]),
                     (b.r.external(&ext(2, F16, 0x8002)), [false, true, false, true])];
        for (root, want) in roots {
            let got = [0, 2, 4, 6].map(|offs| mmv(&b.r, b.r.view_2d(root, 8, 2, 16, offs).expect("a view"), x).is_ok());
            assert_eq!(got, want, "an F16 weight at 0, 2, 4 and 6 B of {:?}", b.r.mem(root));
        }
        let w = b.r.external(&ext(3, F32, 0x8004));
        assert!(mmv(&b.r, b.r.view_2d(w, 8, 2, 32, 4).expect("a view"), x).is_ok(), "an F32 weight at any float");
    }

    /// A launch's fields, geometry and pointers' slots as its line gives them (`Dispatch::text`); a product of
    /// hipBLASLt has its sizes and operands for fields, and one thread
    struct Launched<'a> { name: &'a str, grid: [u128; 3], block: u128, lds: u128, fields: HashMap<&'a str, u128> }

    impl<'a> Launched<'a> {
        fn of(line: &'a str) -> Self {
            let words: Vec<&str> = line.split(' ').collect();
            let number = |w: &str| w.parse::<u128>().unwrap_or_else(|e| panic!("{w}: {e}: {line}"));
            let field = |f: &&'a str| {
                let (field, v) = f.split_once('=').expect("a field");
                (field, u128::from_str_radix(v.trim_start_matches("0x"), 16).expect("a value"))
            };
            if words[0] == "Lt" {
                // Lt { k: 16, n: 8, m: 30 } a=... b=... c=...
                let size = |at: usize| (words[at].trim_end_matches(':'), number(words[at + 1].trim_end_matches(',')));
                let sizes = [2, 4, 6].map(size);
                let fields = sizes.into_iter().chain(words[9..].iter().map(field)).collect();
                return Launched { name: "Lt", grid: [1; 3], block: 1, lds: 0, fields };
            }
            let grid: Vec<u128> = words[2].split('x').map(number).collect();
            let fields = words[7..].iter().map(field).collect();
            let grid = grid.try_into().expect("x, y and z");
            Launched { name: words[0], grid, block: number(words[4]), lds: number(words[6]), fields }
        }

        /// `pointer`'s tensor and the bytes into it: 1 is the output, k + 2 source k, as a tape's placeholders are
        fn place(&self, pointer: &str) -> (usize, u128) {
            let at = self.fields[pointer];
            ((at >> 56 & 0x7f) as usize, at & ((1 << 56) - 1))
        }

        /// The four fields `f`0 to `f`3
        fn four(&self, f: &str) -> [u128; 4] { from_fn(|k| self.fields[format!("{f}{k}").as_str()]) }

        /// What the kernels of the safe builders reach, as their text has it (kernels-rs/gpu's elem.rs, norm.rs,
        /// mmv.rs, kda.rs, residual.rs, ngram.rs, sparse.rs and moe.rs): for each pointer the element past its last
        /// one; then the elements written.
        /// Of hipBLASLt's product, whose text is not here, it is what the sizes given to it stand for
        fn reach(&self) -> (Vec<(&'static str, u128)>, u128) {
            let v = |field: &str| self.fields[field];
            let ([gx, gy, gz], n) = (self.grid, self.fields.get("ncols").copied().unwrap_or_default());
            // rows one after another, all of the grid's, and rows `s` apart
            let apart = |rows: u128, s: &str| (rows - 1) * v(s);
            let sums = |block: u128| assert!(self.block == block && self.lds >= block / 32 * 4, "{}", self.name);
            match self.name {
                "add_f32" | "scale" | "swiglu_f32" | "swiglu_f16" | "widen_h" => {
                    let n = v("n");
                    assert!((gx - 1) * self.block < n && n <= gx * self.block && gy * gz == 1, "a thread an element");
                    let from: &[&str] = match self.name {
                        "add_f32" => &["a", "b"],
                        "scale" | "widen_h" => &["x"],
                        _ => &["g", "u"],
                    };
                    (from.iter().chain(&["y"]).map(|&p| (p, n)).collect(), n)
                }
                "copy_ff" | "copy_fh" | "copy_hf" | "copy_hh" => {
                    let [nx, sx, ny, sy] = ["nx", "sx", "ny", "sy"].map(|f| self.four(f));
                    let n = nx.iter().product();
                    assert!((gx - 1) * self.block < n && n <= gx * self.block && gy * gz == 1, "a thread an element");
                    assert_eq!(ny.iter().product::<u128>(), n, "as many in both shapes");
                    let end = |n: [u128; 4], s: [u128; 4]| (0..4).map(|k| (n[k] - 1) * s[k]).sum::<u128>() + 1;
                    (vec![("x", end(nx, sx)), ("y", end(ny, sy))], n)
                }
                "permute3" | "permute3_h" => {
                    let n0 = v("n0");
                    assert!((gx - 1) * self.block < n0 && n0 <= gx * self.block && gy == v("n1"), "a block a row's");
                    let last = apart(n0, "s0") + apart(gy, "s1") + apart(gz, "s2");
                    (vec![("x", last + 1), ("y", n0 * gy * gz)], n0 * gy * gz)
                }
                "transpose" => {
                    let tiles = |n: u128, along: u128| (along - 1) * 32 < n && n <= along * 32;
                    assert!(self.block == 256 && self.lds >= 32 * 33 * 4, "a tile's rows, one float apart");
                    assert!(tiles(v("b"), gx) && tiles(v("a"), gy), "a block a tile");
                    let all = v("a") * v("b") * gz;
                    (vec![("x", all), ("y", all)], all)
                }
                "rms_norm_256" | "rms_norm_1024" | "rms_norm_gate_256" | "rms_norm_gate_1024" => {
                    sums(if self.name.ends_with("256") { 256 } else { 1024 });
                    let gate = self.fields.contains_key("g").then_some(("g", gx * n));
                    let own = [("x", apart(gx, "stride") + n), ("w", n), ("y", gx * n)];
                    (own.into_iter().chain(gate).collect(), gx * n)
                }
                "rms_norm_pair_256" | "rms_norm_pair_1024" => {
                    sums(if self.name.ends_with("256") { 256 } else { 1024 });
                    assert_eq!((gy, gz), (2, 1), "a block a tensor");
                    (vec![("x0", apart(gx, "s0") + n), ("x1", apart(gx, "s1") + n), ("w0", n), ("w1", n),
                          ("y", gx * 2 * n)], gx * 2 * n)
                }
                "l2_norm" | "l2_norm_add_eps" | "layer_norm" => {
                    let last = apart(gx, "s_row") + apart(gy, "s_channel") + apart(gz, "s_sample");
                    let all = gx * gy * gz * n;
                    let scales = if self.name == "layer_norm" { vec![("w", n), ("b", n)] } else { vec![] };
                    ([("x", last + n), ("y", all)].into_iter().chain(scales).collect(), all)
                }
                "gdn_gate" => {
                    let (heads, rows) = (v("heads"), v("rows"));
                    let all = (v("head_dim") + 1) * heads * rows;
                    assert!((gx - 1) * self.block < all && all <= gx * self.block && gy * gz == 1, "a thread each");
                    (vec![("x", apart(rows, "x_stride") + heads), ("b", apart(rows, "b_stride") + heads),
                          ("dt_bias", heads), ("a", heads), ("y", all)], all)
                }
                "gated_residual_down_r1" | "gated_residual_down_r8" => {
                    let (d, rank, nt) = (v("d"), v("rank"), v("nt"));
                    let rows = if self.name.ends_with("r1") { 1 } else { 8 };
                    // a wave has 4 rows, a lane 8 inputs of each 256 of a branch
                    assert!(self.block == 32 && self.lds == 0 && d % 8 == 0 && rank % 8 == 0);
                    let scales = if v("inject") == 0 { 0 } else { 4 };
                    assert!(gx == (rank + scales) / 4 && (gy - 1) * rows < nt && nt <= gy * rows && gz == 1, "a block");
                    let all = nt * (rank + 4 + scales);
                    let inject = (scales > 0).then_some(("inject", 4 * d * scales));
                    let read = [("x", nt * 4 * d), ("norm", 4 * d), ("down", 4 * d * rank), ("y", all)];
                    (read.into_iter().chain(inject).collect(), all)
                }
                "gated_residual_up_r1" | "gated_residual_up_r8" => {
                    let (d, rank, nt) = (v("d"), v("rank"), v("nt"));
                    let rows = if self.name.ends_with("r1") { 1 } else { 8 };
                    // 64 outputs a block, a sum for each, its 4 branches and each token
                    assert!(self.block == 256 && self.lds == 64 * 4 * rows * 4);
                    assert!(rank % 8 == 0 && v("row") >= rank + 4);
                    assert!((gx - 1) * 64 < d && d <= gx * 64 && (gy - 1) * rows < nt && nt <= gy * rows && gz == 1);
                    (vec![("x", nt * 4 * d), ("norm", 4 * d), ("up", 4 * d * rank),
                          ("low", (nt - 1) * v("row") + rank + 4), ("y", nt * d)], nt * d)
                }
                "gated_residual_write" => {
                    let (d, all) = (v("d"), gz * 4 * v("d"));
                    assert!(self.block == 256 && (gx - 1) * 256 < d && d <= gx * 256 && gy == 4 && v("row") >= 8);
                    (vec![("x", all), ("reads", gz * v("row")), ("out", gz * d), ("y", all)], all)
                }
                "gated_residual_wide" => {
                    let (d, all) = (v("d"), gz * 4 * v("d"));
                    assert!(self.block == 256 && (gx - 1) * 256 < d && d <= gx * 256 && gy == 4 && v("row") >= 4);
                    (vec![("x", all), ("norm", 4 * d), ("reads", apart(gz, "row") + 4), ("y", all)], all)
                }
                "gated_residual_low" => {
                    let (rank, all) = (v("rank"), gy * v("rank"));
                    assert!(self.block == 256 && (gx - 1) * 256 < rank && rank <= gx * 256 && gz == 1);
                    (vec![("x", all), ("y", all)], all)
                }
                "gated_residual_gates" => {
                    let (d, all) = (v("d"), gy * v("d"));
                    assert!(self.block == 256 && (gx - 1) * 256 < d && d <= gx * 256 && gz == 1 && v("row") >= 4);
                    (vec![("x", 4 * all), ("norm", 4 * d), ("gates", 4 * all), ("reads", apart(gy, "row") + 4),
                          ("y", all)], all)
                }
                "ngram_gates" => {
                    let (d, row) = (v("d"), v("d") + 8);
                    assert!(self.block == 32 && self.lds == 0 && d % 8 == 0 && gx == 4 && gz == 1, "a wave a branch");
                    (vec![("x", gy * 4 * d), ("key", apart(gy, "s_key") + 4 * d), ("value", apart(gy, "s_value") + d),
                          ("query_norm", 4 * d), ("key_norm", 4 * d), ("y", gy * row)], gy * row)
                }
                "ngram_conv" => {
                    let (d, all) = (v("d"), gz * 4 * v("d"));
                    assert!(self.block == 256 && (gx - 1) * 256 < d && d <= gx * 256 && gy == 4);
                    let win = apart(gz, "s_token") + apart(d + 8, "s_value") + apart(10, "s_position") + 1;
                    (vec![("x", all), ("win", win), ("conv", 4 * 4 * d), ("norm", 4 * d), ("y", all)], all)
                }
                "rms_norm_rope" => {
                    let (n, pairs, all) = (v("ncols"), v("pairs"), gx * gy * v("ncols"));
                    assert!(self.block == 32 && self.lds == 0 && v("nheads") == gx && gz == 1 && 2 * pairs <= n);
                    (vec![("x", apart(gx, "s_head") + apart(gy, "s_row") + n), ("w", n), ("rates", pairs),
                          ("pos", gy), ("y", all)], all)
                }
                // of a choice's launches, what does not hang on a tensor's content: the cache is read from pbase on
                "block_scores" => {
                    let (p, t) = (v("p"), v("t"));
                    assert!(self.block == 256 && (gx - 1) * 128 < p && p <= gx * 128 && gz == 1, "a tile of keys");
                    assert!((gy - 1) * v("nq") < t && t <= gy * v("nq"));
                    (vec![("q", t * 512), ("cache", p * 128), ("pos", t), ("pbase", t), ("out", p * t)], 0)
                }
                "topk_radix" => {
                    let (p, k) = (v("p"), v("k"));
                    assert!(self.block == 1024 && k <= 512 && k <= p && gy * gz == 1, "a block a query");
                    (vec![("scores", gx * p), ("pos", gx), ("sel", gx * k)], gx * k)
                }
                // each number of sel is below the choice's blocks: here the k that there are at least
                "sel_expand_cells" | "sel_expand_mask" => {
                    let (k, kpool) = (v("select_k"), v("kpool"));
                    let (row, tail) = (k * kpool + kpool - 1, gy * (kpool - 1));
                    assert!(self.block == 256 && (gx - 1) * 256 < row && row <= gx * 256 && gz == 1, "a thread a slot");
                    let base = (v("cbase") != 0).then_some(("cbase", gy));
                    let read = [("sel", gy * k), ("pc_i", k * kpool), ("pc_f", k * kpool), ("tail_i", tail),
                                ("tail_f", tail), ("pos", gy), ("out", gy * row)];
                    (read.into_iter().chain(base).collect(), gy * row)
                }
                "exl3_share" => {
                    let slots = v("slots");
                    assert!(self.block == 64 && self.lds >= 3 * 4 * 256 && slots <= 256 && gx * gy * gz == 1);
                    (vec![("ids", slots), ("table", 4 * slots)], 4 * slots)
                }
                "softmax_router" => {
                    let used = v("n_used");
                    assert!(self.block == 32 && self.lds == 0 && used <= 32 && gy * gz == 1, "a wave a token");
                    (vec![("logits", apart(gx, "row") + 256), ("ids", gx * used), ("w", gx * used)], gx * used)
                }
                "moe_combine_gated" => {
                    let (n_embd, used, n) = (v("n_embd"), v("n_used"), v("n"));
                    assert!((gx - 1) * self.block < n && n <= gx * self.block && gy * gz == 1, "a thread an element");
                    let rows = n / n_embd;
                    assert_eq!(rows * n_embd, n, "whole rows");
                    (vec![("d", n * used), ("w", rows * used), ("s", n), ("gate", apart(rows, "row") + 1), ("y", n)], n)
                }
                "Lt" => {
                    let (k, n, m) = (v("k"), v("n"), v("m"));
                    (vec![("a", k * n), ("b", k * m), ("c", n * m)], n * m)
                }
                "softmax_rows" => {
                    assert!(self.block == 1024 && self.lds >= 256, "the waves' maxima, then their sums");
                    assert!(n <= 4096, "the block's threads, four times");
                    let mask = (gx - 1) / v("per_mask") * v("mask_stride") + n;
                    (vec![("x", gx * n), ("mask", mask), ("y", gx * n)], gx * n)
                }
                "mmv_f16" | "mmv_f32" => {
                    let k = v("k");
                    assert!(k % 2 == 0 && (1..=8).contains(&n), "pairs, and a sum a column");
                    assert!(self.block <= 256 && self.lds == 128, "the block's sums");
                    let dst = apart(gy, "stride_ch_dst") + apart(n, "stride_col_dst") + gx;
                    let read = [("x", apart(gy, "stride_ch_x") + apart(gx, "stride_row") + k),
                                ("y", apart(gy, "stride_ch_y") + apart(n, "stride_col_y") + k)];
                    // no pair, no read
                    (read.into_iter().filter(|_| k > 0).chain([("dst", dst)]).collect(), gx * gy * n)
                }
                name => panic!("no safe builder's: {name}"),
            }
        }

        /// What the copy kernels move, as their text has it: for each element written, the byte it is read at in the
        /// source, counted from its pointer's, and the byte it goes to in the output
        fn moves(&self) -> Vec<(u128, u128)> {
            let v = |field: &str| self.fields[field];
            let ((_, x), (_, y)) = (self.place("x"), self.place("y"));
            let half = |h: bool| if h { 2 } else { 4 };
            let (ex, ey) = match self.name {
                "permute3" | "transpose" => (4, 4),
                "permute3_h" => (4, 2),
                "widen_h" => (2, 4),
                copy => (half(copy.starts_with("copy_h")), half(copy.ends_with('h'))),
            };
            let of: Vec<(u128, u128)> = match self.name {
                "widen_h" => (0..v("n")).map(|i| (i, i)).collect(),
                "permute3" | "permute3_h" => {
                    let (n0, n1, [s0, s1, s2]) = (v("n0"), v("n1"), ["s0", "s1", "s2"].map(v));
                    let at = |i2, i1, i0| (i0 * s0 + i1 * s1 + i2 * s2, (i2 * n1 + i1) * n0 + i0);
                    (0..self.grid[2]).flat_map(|i2| (0..self.grid[1]).map(move |i1| (i2, i1)))
                        .flat_map(|(i2, i1)| (0..n0).map(move |i0| at(i2, i1, i0))).collect()
                }
                "transpose" => {
                    let (a, b) = (v("a"), v("b"));
                    (0..self.grid[2] * a * b).map(|i| {
                        let (z, ib, ia) = (i / (a * b), i / a % b, i % a);
                        (z * a * b + ib * a + ia, z * a * b + ia * b + ib)
                    }).collect()
                }
                _ => {
                    let [nx, sx, ny, sy] = ["nx", "sx", "ny", "sy"].map(|f| self.four(f));
                    let at = |i: u128, n: [u128; 4], s: [u128; 4]| {
                        let (i1, i2) = (i / n[0], i / n[0] / n[1]);
                        i % n[0] * s[0] + i1 % n[1] * s[1] + i2 % n[2] * s[2] + i2 / n[2] * s[3]
                    };
                    (0..nx.iter().product()).map(|i| (at(i, nx, sx), at(i, ny, sy))).collect()
                }
            };
            of.into_iter().map(|(from, to)| (x + from * ex, y + to * ey)).collect()
        }
    }

    /// A mixer's weights of whole tensors for branches of `d`
    fn mixer_of(r: &Rec, d: i64, rank: i64) -> Result<Mixer, String> {
        let width = 4 * d;
        Mixer::new(r, r.leaf(F16, &[width])?, r.leaf(F16, &[width, rank])?, r.leaf(F16, &[rank, width])?, 1e-6)
    }

    /// And a gated residual's
    fn residual_of(r: &Rec, d: i64, rank: i64) -> Result<GatedResidual, String> {
        GatedResidual::new(r, mixer_of(r, d, rank)?, r.leaf(F16, &[4 * d, 4])?)
    }

    /// And the n-gram embedding's, for branches of `d`
    fn ngram_of(r: &Rec, d: i64) -> Result<NgramEmbedding, String> {
        let norm = || r.leaf(F32, &[4 * d]);
        NgramEmbedding::new(r, norm()?, norm()?, norm()?, r.leaf(F16, &[4, 4 * d])?, 1e-6)
    }

    /// A tensor of `ty` and `ne`, whole or a view, permuted or not, its rows, planes and samples side by side, 8 or
    /// 16 B between them or, one time in eight, at one of `strides`. Err for what the recorder refuses
    fn drawn(r: &Rec, ty: Ty, ne: [i64; 4], strides: &[usize], below: &mut dyn FnMut(usize) -> usize)
             -> Result<Tn, String> {
        let axes = [[1, 0, 2, 3], [0, 2, 1, 3], [0, 3, 2, 1], [0, 1, 3, 2]][below(4)];
        let from: [i64; 4] = from_fn(|k| ne[axes[k] as usize]);
        let shape = if below(4) == 0 { from } else { ne };
        let mut nb = [0; 3];
        let mut next = ty.size();
        for k in 0..3 {
            next = next.wrapping_mul(shape[k] as usize).wrapping_add([0, 0, 8, 16][below(4)]);
            if !strides.is_empty() && below(8) == 0 { next = strides[below(strides.len())]; }
            nb[k] = next;
        }
        let t = if below(3) == 0 {
            r.leaf(ty, &shape)?
        } else {
            r.view_4d(r.leaf(ty, &[1 << 36])?, shape, nb, [0, 2, 4, 8, 64][below(5)])?
        };
        if shape == ne { Ok(t) } else { r.permute(t, axes) }
    }

    /// The numbers of round `round`: a next one below n at each call
    fn dice(round: usize) -> impl FnMut(usize) -> usize {
        let mut state = (round as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        move |n| {
            (0..3).for_each(|k| state ^= if k == 1 { state >> 7 } else { state << [13, 0, 17][k] });
            (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
        }
    }

    /// Every launch that a safe builder leads to stays inside the extents its tensors declare, and writes as many
    /// elements as its output has: over whole tensors, views at any strides and permuted ones, with dims of 0 and 1,
    /// sizes at the edge of 32 bits, and one tensor for two sources. What a builder refuses is not looked at: that is
    /// `safe_builders_hold_each_condition`'s and `copies_move_each_element_to_its_place`'s. What a kernel reaches is
    /// `Launched::reach`'s, a model of its text: who changes a kernel changes it too
    #[test]
    fn safe_builders_stay_within_their_tensors() {
        const DIMS: [i64; 16] = [0, 1, 2, 3, 5, 7, 9, 16, 1022, 1023, 1024, 4096, 1 << 22, (1 << 32) - 1, 1 << 32,
                                 1 << 33];
        const BYTES: [usize; 16] = [0, 2, 4, 8, 12, 16, 32, 40, 64, 96, 4096, (1 << 34) - 8, (1 << 34) - 4, 1 << 34,
                                    (1 << 34) + 32, usize::MAX - 31];
        type Call = fn(&Rec, &[Tn], i64) -> Result<Tn, String>;
        let builders: [(&str, Call); 32] = [
            ("add", |r, t, _| add(r, t[0], t[1])), ("scale", |r, t, _| scale(r, t[0], 2.0)),
            ("swiglu", |r, t, _| swiglu(r, t[0], t[1], 7.0)),
            ("softmax_rows", |r, t, n| softmax_rows(r, t[0], t[1], 1.0, n)), ("mmv", |r, t, _| mmv(r, t[0], t[1])),
            ("rms_norm", |r, t, _| rms_norm(r, t[0], t[1], 1e-6)),
            ("rms_norm_gate", |r, t, _| rms_norm_gate(r, t[0], t[1], t[2], 1e-6)),
            ("rms_norm_pair", |r, t, _| rms_norm_pair(r, t[0], t[1], t[2], t[3], 1e-6)),
            ("l2_norm", |r, t, _| l2_norm(r, t[0], 1e-6)),
            ("layer_norm", |r, t, _| layer_norm(r, t[0], t[1], t[2], 1e-6)),
            ("to_f16", |r, t, _| to_f16(r, t[0])), ("copy", |r, t, _| copy(r, t[0], t[1])),
            ("cast", |r, t, n| cast(r, t[0], if n == 1 { F16 } else { F32 })), ("cont", |r, t, _| cont(r, t[0])),
            ("widen", |r, t, _| widen(r, t[0])), ("concat_rows", |r, t, _| concat_rows(r, t[0], t[1])),
            ("l2_norm_add_eps", |r, t, _| l2_norm_add_eps(r, t[0], 1e-6)),
            ("gdn_gate", |r, t, n| gdn_gate(r, t[0], t[1], t[2], t[3], n)),
            ("spread", |r, t, _| spread(r, t[0]).map(|y| y.tensor())),
            ("gated_residual_read", |r, t, n| {
                let w = residual_of(r, r.d(t[0]).ne[0], 8 * (1 + n % 9))?;
                gated_residual_read(r, Branches::new(r, t[0])?, &w).map(|(input, _)| input)
            }),
            ("gated_residual_mix", |r, t, n| {
                let w = mixer_of(r, r.d(t[0]).ne[0], 16 * (1 + n % 5))?;
                gated_residual_mix(r, Branches::new(r, t[0])?, &w)
            }),
            ("gated_residual_write", |r, t, n| {
                let w = residual_of(r, r.d(t[0]).ne[0], 8 * (1 + n % 9))?;
                let (_, site) = gated_residual_read(r, Branches::new(r, t[0])?, &w)?;
                gated_residual_write(r, site, t[1]).map(|y| y.tensor())
            }),
            ("gated_residual_read_blas", |r, t, n| {
                let w = residual_of(r, r.d(t[0]).ne[0], 8 * (1 + n % 99))?;
                gated_residual_read_blas(r, Branches::new(r, t[0])?, &w).map(|(input, _)| input)
            }),
            ("gated_residual_mix_blas", |r, t, n| {
                let w = mixer_of(r, r.d(t[0]).ne[0], 16 * (1 + n % 55))?;
                gated_residual_mix_blas(r, Branches::new(r, t[0])?, &w)
            }),
            ("rms_norm_rope", |r, t, n| {
                let (ne, pairs) = (r.d(t[0]).ne, 1 + n.rem_euclid(5));
                let w = NormRope::new(r, r.leaf(F32, &[ne[0]])?, r.leaf(F32, &[pairs])?, 1e-6)?;
                rms_norm_rope(r, t[0], &w, t[1])
            }),
            ("chosen_cells", |r, t, n| {
                let (blocks, queries) = (r.d(t[0]).ne[1], r.d(t[2]).ne[1]);
                let (q, cache) = (r.leaf(F32, &[128, 4, queries])?, r.leaf(F16, &[128, blocks])?);
                let (pos, pbase) = (r.leaf(F32, &[queries])?, r.leaf(I32, &[queries])?);
                let k = blocks.min(1 + n.rem_euclid(600)) as u32;
                let choice = unsafe { block_choice(r, q, cache, pos, pbase, blocks - n % 2, k) }?;
                let (tail, base) = (r.leaf(I32, &[3, queries])?, r.leaf(F32, &[queries])?);
                let chosen = chosen_cells(r, &choice, t[0], t[1], (n > 1).then_some(base), tail, t[2])?;
                r.sink(chosen.cells());
                Ok(chosen.mask())
            }),
            ("softmax_router", |r, t, n| softmax_router(r, t[0], 1 + n.rem_euclid(33)).map(|routing| routing.ids())),
            ("moe_combine_gated", |r, t, _| {
                let [_, used, rows, _] = r.d(t[0]).ne;
                let routing = softmax_router(r, r.leaf(F32, &[256, rows])?, used)?;
                moe_combine_gated(r, t[0], &routing, t[1], t[2])
            }),
            ("ngram_embedding", |r, t, _| {
                let w = ngram_of(r, r.d(t[0]).ne[0])?;
                ngram_embedding(r, Branches::new(r, t[0])?, t[1], t[2], &w, t[3]).map(|(x, _)| x.tensor())
            }),
            ("ngram_keep", |r, t, n| {
                let (w, x) = (ngram_of(r, r.d(t[0]).ne[0])?, Branches::new(r, t[0])?);
                let (_, rows) = ngram_embedding(r, x, t[1], t[2], &w, t[3])?;
                ngram_keep(r, &rows, t[3], n)
            }),
            ("exl3_share", |r, t, _| exl3_share(r, t[0]).map(|shared| shared.table())),
            ("stream_rows", |r, t, _| stream_rows(r, t[0]).map(|y| y.tensor())),
        ];
        let mut launched = [0; 32];
        for round in 0..192_000usize {
            let mut below = dice(round);
            let (which, r) = (round % 32, Rec::new());
            let ne: [i64; 4] = from_fn(|k| match below(8) {
                0 if k < 3 => DIMS[below(16)],
                _ => [1, 2, 3, 4, 6, 8][below(6)],
            });
            let (ty, row) = (if below(2) == 0 { F16 } else { F32 }, [ne[0], 1, 1, 1]);
            let shapes: Vec<(Ty, [i64; 4])> = match which {
                0 => vec![(F32, ne); 2],
                1 | 8 | 16 => vec![(F32, ne)],
                2 => vec![(ty, ne); 2],
                3 => vec![(F32, ne), (F32, [ne[0].saturating_add(below(3) as i64), ne[2], ne[3], 1])],
                4 => vec![(ty, [ne[0] & !1, ne[1], ne[2], 1]), (F32, [ne[0] & !1, 1 + below(9) as i64, ne[2], 1])],
                5 => vec![(F32, ne), (F32, row)],
                6 => vec![(F32, ne), (F32, row), (F32, ne)],
                7 => vec![(F32, ne), (F32, row), (F32, [ne[0], ne[2], ne[1], ne[3]]), (F32, row)],
                9 => vec![(F32, ne), (F32, row), (F32, row)],
                10 => vec![(F32, [ne[0], ne[1], ne[2], 1])],
                11 => vec![(ty, ne), (if below(2) == 0 { F16 } else { F32 }, [ne[1], ne[0], ne[3], ne[2]])],
                12 => vec![(ty, ne)],
                13 => vec![(if below(4) == 0 { F16 } else { F32 }, [ne[0], ne[1], ne[2], [1, 1, 1, 2][below(4)]])],
                14 => vec![(F16, ne)],
                17 => vec![(F32, ne), (F32, row), (F32, row), (F32, [ne[0], ne[2], ne[1], ne[3]])],
                18 => vec![(F32, ne)],
                19 | 20 | 22 | 23 => vec![(F32, [16 * ne[0], 4, ne[1], 1])],
                21 => vec![(F32, [16 * ne[0], 4, ne[1].saturating_mul(ne[2]), 1]),
                           (F32, [16 * ne[0], ne[2], ne[1], 1])],
                24 => vec![(F32, [ne[0], ne[1], ne[2], 1]), (F32, [1, ne[2], 1, 1])],
                // at most a slab of queries: the launches past it start within their tensors
                25 => {
                    let queries = 1 + ne[1].rem_euclid(256);
                    vec![(I32, [4, ne[0], 1, 1]), (F32, [4, ne[0], 1, 1]), (F32, [3, queries, 1, 1])]
                }
                26 => vec![(F32, [256, ne[1], 1, 1])],
                27 => vec![(F32, [ne[0], ne[1], ne[2], 1]), (F32, [ne[0], ne[2], 1, 1]), (F32, [1, ne[2], 1, 1])],
                28 | 29 => {
                    let d = 8 * ne[0];
                    vec![(F32, [d, 4, ne[1], 1]), (F32, [4 * d, ne[1], 1, 1]), (F32, [d, ne[1], 1, 1]),
                         (F32, [9, d + 8, 1, 1])]
                }
                30 => vec![(I32, [ne[0], ne[1], 1, 1])],
                31 => vec![(F32, [ne[0], 4, ne[1], 1])],
                _ => vec![(F32, [ne[0], ne[1], 1, 1]), (F32, [ne[0], ne[2], 1, 1])],
            };
            let mut made: Vec<Tn> = Vec::new();
            for (i, &(ty, ne)) in shapes.iter().enumerate() {
                if i > 0 && shapes[i - 1] == (ty, ne) && below(4) == 0 { made.push(made[i - 1]); continue; }
                made.extend(drawn(&r, ty, ne, &BYTES, &mut below));
                if made.len() <= i { break; }
            }
            if made.len() < shapes.len() { continue; }
            let (name, call) = builders[which];
            let Ok(y) = call(&r, &made, [1, 2, ne[1], 0][below(4)]) else { continue };
            r.sink(y);
            let mut p = Planned::default();
            if r.finish(None, &mut p).is_err() || p.tape().ops.is_empty() { continue; }
            for (i, op) in p.tape().ops.iter().enumerate() {
                let (lines, mut written) = (p.tape().step_lines(i), 0);
                let (to, from) = passed(&p, op);
                for line in lines.iter().filter(|l| !l.starts_with("refused")) {
                    launched[which] += 1;
                    let launch = Launched::of(line);
                    let (reached, wrote) = launch.reach();
                    written += wrote;
                    assert!(launch.grid[0] * launch.block < 1 << 32, "{name}'s threads: {line}");
                    for (pointer, end) in reached {
                        let (slot, offs) = launch.place(pointer);
                        // the output's rows after a's, no other pointer's
                        let after = (op.lk.name(), pointer) == ("concat_rows", "y");
                        assert!(offs == 0 || after, "{name}'s {pointer}: {line}");
                        let T { ty, ne, nb, .. } = if slot == 1 { to } else { from[slot - 2] };
                        let d = Desc { ty, ne, nb };
                        let have = d.checked_nbytes().expect("an extent that fits") as u128;
                        assert!(offs + end * ty.size() as u128 <= have, "{name}'s {pointer}, {end} of {d:?}: {line}");
                    }
                }
                if lines.iter().any(|l| l.starts_with("refused")) { continue; }
                assert_eq!(written, to.nelements() as u128, "{name}'s output: {lines:?}");
            }
        }
        assert!(launched.iter().all(|&n| n > 300), "too few launches: {launched:?}");
    }

    /// Each copy builder puts each element where it belongs: the output's i-th, in its shape's order and at its
    /// strides, is the source's i-th, a's rows before b's in concat_rows. Over small tensors, whole ones, views and
    /// permuted ones, each of which is taken, but by widen one that is not contiguous; over a row whose other dims, of
    /// 1, have odd strides, which nothing steps by; and `cont` and `to_f16` over every set of a few dims and strides,
    /// those of a transpose and those that miss one by a single stride among them. What a kernel moves is
    /// `Launched::moves`'s, a model of its text
    #[test]
    fn copies_move_each_element_to_its_place() {
        type Call = fn(&Rec, &[Tn], Ty) -> Result<Tn, String>;
        let builders: [(&str, Call); 6] = [
            ("to_f16", |r, t, _| to_f16(r, t[0])), ("copy", |r, t, _| copy(r, t[0], t[1])),
            ("cast", |r, t, ty| cast(r, t[0], ty)), ("cont", |r, t, _| cont(r, t[0])),
            ("widen", |r, t, _| widen(r, t[0])), ("concat_rows", |r, t, _| concat_rows(r, t[0], t[1])),
        ];
        // where each element of a tensor of `d` lies in it, in its shape's order
        let places = |d: Desc| -> Vec<u128> {
            (0..d.nelements() as usize).map(|i| {
                let ([n0, n1, n2, _], [b0, b1, b2, b3]) = (d.ne.map(|n| n as usize), d.nb);
                let (i1, i2) = (i / n0, i / n0 / n1);
                (i % n0 * b0 + i1 % n1 * b1 + i2 % n2 * b2 + i2 / n2 * b3) as u128
            }).collect()
        };
        let mut moved: HashMap<String, usize> = HashMap::new();
        let mut held = |name: &str, r: &Rec, made: &[Tn], y: Result<Tn, String>| {
            let of: Vec<Desc> = made.iter().map(|&t| r.d(t)).collect();
            let y = y.unwrap_or_else(|e| panic!("{name} of {of:?}: {e}"));
            r.sink(y);
            let mut p = Planned::default();
            r.finish(None, &mut p).expect("a plan");
            let (mut got, lines) = (Vec::new(), p.tape().step_lines(0));
            for launch in lines.iter().map(|l| Launched::of(l)) {
                let source = launch.place("x").0 - 2;
                got.extend(launch.moves().into_iter().map(|(from, to)| (to, source, from)));
            }
            let sources = if name == "copy" { &of[..1] } else { &of[..] };
            let from = sources.iter().enumerate().flat_map(|(k, &d)| places(d).into_iter().map(move |at| (k, at)));
            let mut want: Vec<_> = places(r.d(y)).into_iter().zip(from).map(|(to, (k, at))| (to, k, at)).collect();
            got.sort_unstable();
            want.sort_unstable();
            assert!(got == want, "{name}: {of:?} into {:?}: {lines:?}", r.d(y));
            *moved.entry(format!("{name} {}", Launched::of(&lines[0]).name)).or_default() += 1;
        };
        for round in 0..9_000 {
            let (mut below, (name, call), r) = (dice(round), builders[round % 6], Rec::new());
            let ne: [i64; 4] = from_fn(|k| if k < 2 { [1, 2, 3, 5, 33, 40][below(6)] } else { [1, 1, 2, 3][below(4)] });
            let [ty, to] = [(); 2].map(|()| if below(2) == 0 { F16 } else { F32 });
            let shapes = match name {
                "to_f16" => vec![(F32, [ne[0], ne[1], ne[2], 1])],
                "copy" => vec![(ty, ne), (to, [ne[1], ne[0], ne[3], ne[2]])],
                "widen" => vec![(F16, ne)],
                "concat_rows" => vec![(F32, [ne[0], ne[1], 1, 1]), (F32, [ne[0], ne[2], 1, 1])],
                _ => vec![(ty, ne)],
            };
            // a source's elements may lie over one another, a copy's destination's not
            let strides = |k: usize| if (name, k) == ("copy", 1) { &[][..] } else { &[0, 4, 8, 12, 40, 264][..] };
            let made: Result<Vec<Tn>, String> = if name == "cont" && below(3) == 0 {
                // a whole tensor's first two dims swapped, which few of the others are
                r.leaf(F32, &[ne[1], ne[0], ne[2]]).and_then(|t| r.permute(t, [1, 0, 2, 3])).map(|t| vec![t])
            } else {
                shapes.into_iter().enumerate().map(|(k, (ty, ne))| drawn(&r, ty, ne, strides(k), &mut below)).collect()
            };
            // a view at 2 B of an f32 tensor is none
            let Ok(made) = made else { continue };
            let y = call(&r, &made, to);
            if name == "widen" && !r.d(made[0]).contiguous() {
                assert!(y.is_err(), "widen of {:?}", r.d(made[0]));
                continue;
            }
            held(name, &r, &made, y);
        }
        for (name, call) in builders {
            let r = Rec::new();
            let row = |ty| {
                let all = r.leaf(ty, &[64]).expect("a leaf");
                r.view_4d(all, [3, 1, 1, 1], [5, 7, 9], 0).expect("a view")
            };
            let made = [row(if name == "widen" { F16 } else { F32 }), row(F32)];
            held(name, &r, &made[..if ["copy", "concat_rows"].contains(&name) { 2 } else { 1 }], call(&r, &made, F16));
        }
        let (dims, steps) = ([1, 2, 3], [0, 4, 8, 12, 20, 24]);
        for i in 0..27 * 216 {
            let ne = [dims[i % 3], dims[i / 3 % 3], dims[i / 9 % 3]];
            let nb = [steps[i / 27 % 6], steps[i / 162 % 6], steps[i / 972]];
            for (name, call) in [builders[0], builders[3]] {
                let r = Rec::new();
                let all = r.leaf(F32, &[64]).expect("a leaf");
                let x = r.view_4d(all, [1, ne[0], ne[1], ne[2]], nb, 0).and_then(|v| r.permute(v, [3, 0, 1, 2]));
                let x = x.expect("a view, its dims from the second on moved to the first");
                assert_eq!((&r.d(x).ne[..3], &r.d(x).nb[..3]), (&ne[..], &nb[..]));
                held(name, &r, &[x], call(&r, &[x], F16));
            }
        }
        let mut kinds: Vec<_> = moved.iter().map(|(kind, &n)| (kind.as_str(), n)).collect();
        kinds.sort_unstable();
        let all = ["cast copy_ff", "cast copy_fh", "cast copy_hf", "cast copy_hh", "concat_rows copy_ff",
                   "cont copy_ff", "cont copy_hh", "cont permute3", "cont transpose", "copy copy_ff", "copy copy_fh",
                   "copy copy_hf", "copy copy_hh", "to_f16 permute3_h", "widen widen_h"];
        assert!(kinds.iter().map(|k| k.0).eq(all) && kinds.iter().all(|k| k.1 > 40), "each kernel's: {kinds:?}");
    }

    /// mmv, l2_norm in both forms and layer_norm step along each dim at its own stride: x's rows, channels and samples
    /// each at one that no other quantity equals, and mmv's over both its sources
    #[test]
    fn each_dim_is_launched_at_its_own_stride() {
        type Call = fn(&mut Tensors) -> Result<Tn, String>;
        let calls: [(Call, &str); 4] = [
            (|b| {
                let all = b.t("all", F32, &[4096]);
                let x = b.strided("x", all, [8, 3, 4, 5], [40, 136, 560]);
                l2_norm(&b.r, x, 1e-6)
            }, "ncols=0x8 nrows=0x3 nchannels=0x4 s_row=0xa s_channel=0x22 s_sample=0x8c"),
            (|b| {
                let all = b.t("all", F32, &[4096]);
                let x = b.strided("x", all, [8, 3, 4, 5], [40, 136, 560]);
                l2_norm_add_eps(&b.r, x, 1e-6)
            }, "ncols=0x8 nrows=0x3 nchannels=0x4 s_row=0xa s_channel=0x22 s_sample=0x8c"),
            (|b| {
                let (all, w, bias) = (b.t("all", F32, &[4096]), b.t("w", F32, &[8]), b.t("b", F32, &[8]));
                let x = b.strided("x", all, [8, 3, 4, 5], [40, 136, 560]);
                layer_norm(&b.r, x, w, bias, 1e-6)
            }, "ncols=0x8 nrows=0x3 nchannels=0x4 s_row=0xa s_channel=0x22 s_sample=0x8c"),
            (|b| {
                let (all, wide) = (b.t("all", F16, &[4096]), b.t("wide", F32, &[4096]));
                let w = b.strided("w", all, [6, 5, 3, 1], [28, 172, 516]);
                let x = b.strided("x", wide, [6, 2, 3, 1], [48, 104, 312]);
                mmv(&b.r, w, x)
            }, "k=0x6 ncols=0x2 stride_row=0xe stride_col_y=0xc stride_col_dst=0x5 stride_ch_x=0x56 stride_ch_y=0x1a \
                stride_ch_dst=0xa"),
        ];
        for (call, want) in calls {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let y = call(&mut b).expect("a node");
            b.r.sink(y);
            let mut p = Planned::default();
            b.r.finish(None, &mut p).expect("a plan");
            let step = &p.tape().step_lines(0)[0];
            for field in want.split(' ') { assert!(step.split(' ').any(|f| f == field), "{field}: {step}"); }
        }
    }

    /// The launchers and the sizes of scratches past 32 bits: a product of sizes that each fit is refused, or comes out
    /// whole; and a launch of 2^32 threads along x, whose product HIP would take in 32 bits, is refused, and one of a
    /// block fewer is not
    #[test]
    fn a_product_of_sizes_is_never_cut() {
        const HALF: u32 = 1 << 31;
        type Launch<'a> = dyn Fn(u32, u32) -> Result<Dispatch, String> + 'a;
        let (f, h) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(64));
        let (i, u) = (without_provenance_mut::<i32>(64), without_provenance_mut::<u32>(64));
        let any = f.cast_const().cast();
        // each at a product that fits, at 2^32, whose low word is 0, and at 2^32 + 2, whose low word is 2
        let square = |a, b| [a, 1, b, 1];
        let row = [1, 1, 1, 1];
        let set = |n| kernels::set_rows(f, any, false, f.cast(), true, n, [1; 3], [1; 2], [1; 3], [1; 3]);
        let launchers: [(&str, &Launch); 10] = [
            ("copy: ", &|a, b| kernels::copy(any, false, square(a, b), row, f.cast(), true, square(b, a), row)),
            // y's count alone, whose low word is x's
            ("copy: ", &|a, b| kernels::copy(any, false, [a.wrapping_mul(b).max(1), 1, 1, 1], row, f.cast(), true,
                                             square(b, a), row)),
            ("set_rows: ", &|a, b| set(square(a, b))),
            ("hc_mean: ", &|a, b| kernels::hc_mean(f, f, a, 4, b)),
            ("indexer_pool: ", &|a, b| kernels::indexer_pool(h, h, a, f, i, f, a, b)),
            ("hc_post: ", &|a, b| kernels::hc_post(any, f, f, f, f, a, b, 1, [1; 8], false)),
            ("hc_post: ", &|a, b| kernels::hc_post(any, f, f, f, f, a, 1, b, [1; 8], true)),
            ("moe_combine: ", &|a, b| kernels::moe_combine(f, f, f, f, a, 4, b)),
            ("moe_combine_gated: ", &|a, b| kernels::moe_combine_gated(f, f, f, f, f, a, 4, b, 257)),
            ("kda_win: ", &|a, b| kernels::kda_win(f, f, f, i, a, b, 4, 1)),
        ];
        for (what, launch) in launchers {
            assert!(launch(3, 1 << 20).is_ok(), "{what}{:?}", launch(3, 1 << 20));
            for (a, b) in [(HALF, 2), (2, HALF), (1 << 16, 1 << 16), (3, u32::MAX / 3 + 1)] {
                let made = launch(a, b);
                assert!(made.as_ref().is_err_and(|e| e.starts_with(what)), "{what}{a} x {b}: {made:?}");
            }
        }
        // a product past a u64 too: 2^64 + 4, whose low words are 4, into as many, from 4 and into 4
        let four = [4 * 5 * 5581, 8681, 49477, 384773];
        let copied = |nx, ny| kernels::copy(any, false, nx, row, f.cast(), true, ny, row);
        for made in [copied(four, four), copied([4, 1, 1, 1], four), copied(four, [4, 1, 1, 1]), set(four)] {
            assert!(made.as_ref().is_err_and(|e| e.ends_with("a product that a u32 does not hold")), "{made:?}");
        }
        let gate = |n| kernels::kda_gate(f, f, f, f, n, 2, 1, 0.5, f, 2, 2);
        assert!(gate(1 << 20).is_ok() && gate(HALF).is_err_and(|e| e.starts_with("kda_gate: ")), "beta beside as many");
        let gates = |heads, rows, head_dim| kernels::gdn_gate(f, f, f, f, f, heads, rows, head_dim, [heads; 2]);
        assert!(gates(32, 1 << 18, 128).is_ok());
        for (heads, rows, head_dim) in [(HALF, 2, 1), (2, HALF, 1), (1 << 16, 1 << 16, 3), (1, 1, u32::MAX),
                                        (3, 1, u32::MAX / 3), (0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            let made = gates(heads, rows, head_dim);
            assert!(made.as_ref().is_err_and(|e| e.starts_with("gdn_gate: ")), "{heads} {rows} {head_dim}: {made:?}");
        }
        let cells = |k, kpool| kernels::sel_expand(0, i, i, f, f, i, f, f, u, k, kpool, 1);
        assert!(cells(1 << 20, 4).is_ok());
        for (k, kpool) in [(HALF, 2), (u32::MAX, 1 << 4), ((1 << 30) - 1, 4), (3, (1 << 30) + 1), (0, 0), (5, 0)] {
            let made = cells(k, kpool);
            assert!(made.as_ref().is_err_and(|e| e.starts_with("sel_expand: ")), "{k} pools of {kpool}: {made:?}");
        }
        // 8 tile rows in one split, 32 tile columns a group: 512 floats a slot
        assert_eq!([1, 1 << 23, 1 << 30].map(|n| kernels::exl3_part_floats_ids(8, 32, n)), [512, 1 << 32, 1 << 39]);
        assert_eq!(kernels::exl3_part_floats(8, 32, 1), 512);
        let wide = kernels::exl3_part_floats(8, 1 << 31, 8);
        assert_eq!(wide, 512 * (1 << 26) * 8, "8 rows of 2^26 groups");
        assert_eq!(kernels::exl3_part_floats_ids(8, u32::MAX, u32::MAX), usize::MAX, "past a usize");
        // 2^29 blocks a split: past the cap at any, so the fewest splits that fit the LDS, 512 tile rows each
        assert_eq!(kernels::exl3_ksplit_ids(8192, 1 << 31), 16);
        let split = |kts| kernels::exl3_linear_split(1, f, h, f, f, f, f, u, kts, 8, 4, 1);
        assert!(split(512).is_ok() && split(1 << 31).is_err(), "2^31 tile rows in one split: 2^37 B of activations");
        // more than half of the 1024 tile rows whose activations alone would fill the LDS
        assert_eq!(kernels::exl3_ksplit_ids(640, 1 << 31), 1);
        // up's rows after gate's, 2^32 floats and more: 65,535 slots of 16 x 4112
        let (trellis, scales) = ([h.cast_const(); 2], [f.cast_const(); 2]);
        let gu = kernels::exl3_moe_gu(f, i, trellis, scales, scales, i, h, f, 65535, 8, 8, 4112, 2, 1);
        let y = gu.expect("launches")[4].pointers().find(|(field, _)| field.name == "y").expect("up's rows").1;
        assert_eq!(y, 64 + 4 * 65535 * 16 * 4112);
        let moe = |kts| kernels::exl3_moe_gemm(f, h, i, f, f, i, h, f, 8, 8, kts, 256, 2, 1, true);
        assert!(moe(32).is_ok() && moe((1 << 28) + 32).is_err(), "an input of 2^32 + 512");
        let mixed = |d| [kernels::hc_mix(f, h, f, f, f, 1, d, 0.5, 0.5, 1), kernels::hc_mix_part(f, h, f, 1, d)];
        assert!(mixed(4096).iter().all(Result::is_ok));
        assert!(mixed((1 << 30) + 4096).iter().all(Result::is_err), "4 streams: 2^32 + 2^14");
        for (n, ok) in [(1u32 << 20, true), (((1u64 << 32) - 256) as u32, true), (((1u64 << 32) - 255) as u32, false)] {
            let made = kernels::add_f32(f, f, f, n);
            assert_eq!(made.is_ok(), ok, "{n} floats in blocks of 256: {made:?}");
        }
        // and of those that `Dispatches::add` makes in their place
        let attention = |tokens| kernels::sparse_attn(f, f, h, i, f, 1, 64, tokens, 1.0).map(|ds| ds.len());
        assert_eq!(attention((1 << 23) - 1), Ok(1), "blocks of 512");
        assert!(attention(1 << 23).is_err_and(|e| e.ends_with("threads: more than a launch takes")));
        for k in (0..20_000).step_by(2) {
            assert!(kernels::mmv_block(k) <= inspiral_kernel_abi::mmv::MAX_BLOCK, "{k} columns");
        }
    }

    /// The kernel an EXL3 launcher takes for each K. The kernels that take K do not check it, and run one they are not
    /// for as 5; those of K 8 are not told it. So only the launcher keeps a trellis from the wrong one: 8 goes to its
    /// own, at the geometry of the others and with their arguments but `k`, and a K without a kernel is refused.
    #[test]
    fn an_exl3_launch_is_of_its_rate() {
        // addresses that nothing reads, each its own: two arguments changed for one another show
        let f = |n: usize| without_provenance_mut::<f32>(n << 32);
        let (h, w) = (without_provenance_mut::<u16>(8 << 32), without_provenance_mut::<u16>(9 << 32));
        let (u, i) = (without_provenance_mut::<u32>(10 << 32), without_provenance_mut::<i32>(11 << 32));
        // each launcher at K, with its kernel's name at K 2 to 5 and at 8; 32 x 40 tiles: a last group in part
        let dense = |k| {
            let rows = [1, 2, 3, 4, 3, 3, 4, 4];
            let mut made: Vec<_> = (1..).zip(rows).map(|(rows, r)| {
                let made = kernels::exl3_linear(rows, f(1), h, f(2), f(3), f(4), f(5), u, 32, 40, k);
                (format!("exl3_linear_r{r}"), format!("exl3_linear8_r{r}"), made)
            }).collect();
            let split = kernels::exl3_linear_split(8, f(1), h, f(2), f(3), f(4), f(5), u, 32, 40, k, 1);
            made.push(("exl3_linear_r4".into(), "exl3_linear8_r4".into(), split));
            let fold = kernels::exl3_fold2(h, f(2), f(3), w, 32, 40, k);
            made.push(("exl3_fold2".into(), "exl3_fold8".into(), fold));
            let fold_t = kernels::exl3_fold2t(h, f(2), f(3), w, 32, 40, k);
            made.push(("exl3_fold2t".into(), "exl3_fold8t".into(), fold_t));
            made
        };
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        for k in 2..=5 {
            for (name, _, made) in dense(k) {
                let made = text(made);
                assert!(made.starts_with(&format!("{name} grid ")) && made.contains(&format!(" k={k:#x}")), "{made}");
            }
        }
        for ((name, own, four), (.., eight)) in dense(4).into_iter().zip(dense(8)) {
            let four = text(four);
            assert!(four.starts_with(&name) && four.matches(" k=0x4").count() == 1, "{four}");
            assert_eq!(text(eight), four.replacen(&name, &own, 1).replacen(" k=0x4", "", 1));
        }
        for k in [0, 1, 6, 7, 9, 16, 40, 8 << 16, u32::MAX] {
            for (name, _, made) in dense(k) {
                assert!(made.as_ref().is_err_and(|e| e.contains(&format!(" K={k}, "))), "{name} at K {k}: {made:?}");
            }
        }
        // the others have none for 8, and the routed FFN's two halves none past 3
        for k in 0..=9 {
            let (whole, half) = ((2..=5).contains(&k), (2..=3).contains(&k));
            let ids = kernels::exl3_linear_ids(8, f(1), h, f(2), f(3), f(4), f(5), u, i, 32, 40, k, 8);
            let shared = kernels::exl3_linear_shared(8, f(1), h, f(2), f(3), f(4), f(5), u, i, 32, 40, k, 8);
            let gemm = |v2| kernels::exl3_moe_gemm(f(1), h, i, f(2), f(3), i, w, f(4), 8, 8, 32, 48, k, 8, v2).is_ok();
            let (t, s) = ([h.cast_const(); 2], [f(2).cast_const(); 2]);
            let gu = kernels::exl3_moe_gu(f(1), i, t, s, s, i, w, f(4), 8, 8, 32, 48, k, 8);
            let down = kernels::exl3_moe_down(f(1), i, h, f(2), f(3), i, w, f(4), 8, 8, 32, 48, k, 1.0);
            let made = [ids.is_ok(), shared.is_ok(), kernels::exl3_dequant_t(h, w, 32, 40, k, 1).is_ok(), gemm(false),
                        gemm(true)];
            assert_eq!((made, gu.is_ok(), down.is_ok()), ([whole; 5], half, half), "K {k}");
        }
    }

    /// An EXL3 builder refuses a K that its launcher has no kernel for, and no other: an Err of the recording, not of
    /// the run. Of two lists of rates, one in the builder and one in the launcher, neither can change alone
    #[test]
    fn exl3_builders_refuse_a_rate_without_a_kernel() {
        for k in 1..=17 {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (x, ids) = (b.t("x", F32, &[512, 1]), b.t("ids", I32, &[1]));
            let (trellis, suh, svh) = (b.t("trellis", I16, &[16 * k, 40, 32]), b.t("suh", F32, &[512]),
                                       b.t("svh", F32, &[640]));
            let counters = b.counters(2);
            let one = Exl3Matrix::new(&b.r, trellis, suh, svh).expect("a matrix");
            let stack = Exl3Stack::new(&b.r, trellis, suh, svh).expect("a stack of one");
            let (r, shared) = (&b.r, exl3_share(&b.r, ids).expect("a table"));
            let made = unsafe {
                [("exl3_linear", exl3_linear(r, x, one, &counters)), ("exl3_fold", exl3_fold(r, one)),
                 ("exl3_fold_t", exl3_fold_t(r, one)), ("exl3_dequant", exl3_dequant(r, trellis)),
                 ("exl3_linear_ids", exl3_linear_ids(r, x, ids, stack, &counters)),
                 ("exl3_linear_shared", exl3_linear_shared(r, x, &shared, stack, &counters))]
            };
            for (name, made) in made {
                let Ok(y) = made else {
                    let few = ["exl3_linear_ids", "exl3_linear_shared", "exl3_dequant"].contains(&name);
                    let rates = if few { "[2, 3, 4, 5]" } else { "[2, 3, 4, 5, 8]" };
                    assert_eq!(made.err(), Some(format!("exl3::{name}: K {k}: it has kernels for {rates}")));
                    assert!(!(2..=5).contains(&k) && (k != 8 || few));
                    continue;
                };
                r.sink(y);
            }
            let mut p = Planned::default();
            r.finish(None, &mut p).expect("a plan");
            for op in 0..p.tape().ops.len() {
                let steps = p.tape().step_lines(op);
                assert!(steps.iter().all(|step| !step.starts_with("refused")), "K {k}: {steps:?}");
            }
        }
    }

    /// The launchers' own checks of rows that would lie within one another, and of a row longer than its block goes
    /// over: behind a safe builder's, and the only ones of a caller that launches by itself
    #[test]
    fn launchers_refuse_rows_within_one_another() {
        let f = without_provenance_mut::<f32>(64);
        let norm = |stride| kernels::rms_norm(f, f, f, f, 2, 8, stride, 1e-6);
        let pair = |s0, s1| kernels::rms_norm_pair(f, f, f, f, f, 2, 8, s0, s1, 1e-6);
        let softmax = |n, stride| kernels::softmax_rows(f, f, f, 2, n, 1, stride, 1.0);
        let gate = |x, b| kernels::gdn_gate(f, f, f, f, f, 8, 2, 4, [x, b]);
        assert!(norm(8).is_ok() && norm(7).is_err());
        assert!(gate(8, 8).is_ok() && gate(7, 8).is_err() && gate(8, 7).is_err());
        assert!(pair(8, 8).is_ok() && pair(7, 8).is_err() && pair(8, 7).is_err());
        assert!(softmax(8, 8).is_ok() && softmax(8, 7).is_err());
        assert!(softmax(4096, 4096).is_ok() && softmax(4097, 4097).is_err());
    }

    /// The gated residual's launchers take one token to the kernels for one, and others to those for eight, at one
    /// block for eight tokens or a part of them; they refuse a size of none, a d or a rank that the kernels do not
    /// divide, and packed rows without the values that are read there
    #[test]
    fn a_gated_residual_is_launched_by_its_tokens() {
        let (f, h) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(64));
        let down = |inject, d, rank, nt| kernels::gated_residual_down(f, h, h, inject, f, d, rank, nt, 1e-6);
        let up = |d, rank, nt, row| kernels::gated_residual_up(f, h, h, f, f, d, rank, nt, row);
        let write = |d, nt, row| kernels::gated_residual_write(f, f, f, f, d, nt, row);
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        for (nt, kernel, blocks, lds) in [(1, "r1", 1, 1024), (2, "r8", 1, 8192), (8, "r8", 1, 8192),
                                          (9, "r8", 2, 8192), (1027, "r8", 129, 8192)] {
            for (inject, groups) in [(null_mut(), 64), (h, 65)] {
                let made = text(down(inject.cast_const(), 2048, 256, nt));
                let want = format!("gated_residual_down_{kernel} grid {groups}x{blocks}x1 block 32 lds 0 ");
                assert!(made.starts_with(&want), "{made}");
            }
            let made = text(up(2048, 256, nt, 264));
            let want = format!("gated_residual_up_{kernel} grid 32x{blocks}x1 block 256 lds {lds} ");
            assert!(made.starts_with(&want), "{made}");
            let made = text(write(2048, nt, 264));
            assert!(made.starts_with(&format!("gated_residual_write grid 8x4x{nt} block 256 lds 0 ")), "{made}");
        }
        for (d, rank, nt) in [(0, 256, 1), (2048, 0, 1), (2048, 256, 0), (2044, 256, 1), (2048, 252, 1)] {
            assert!(down(h, d, rank, nt).is_err_and(|e| e.starts_with("gated_residual_down: ")), "{d} {rank} {nt}");
        }
        for (d, rank, nt, row) in [(0, 256, 1, 264), (2048, 0, 1, 264), (2048, 256, 0, 264), (2048, 252, 1, 264),
                                   (2048, 256, 1, 259), (2048, 256, 1, 255)] {
            let made = up(d, rank, nt, row);
            assert!(made.is_err_and(|e| e.starts_with("gated_residual_up: ")), "{d} {rank} {nt} {row}");
        }
        assert!(up(2048, 256, 1, 260).is_ok(), "rows without scales");
        for (d, nt, row) in [(0, 1, 264), (2048, 0, 264), (2048, 1, 7)] {
            assert!(write(d, nt, row).is_err_and(|e| e.starts_with("gated_residual_write: ")), "{d} {nt} {row}");
        }
    }

    /// The launches around a library's products, for any number of tokens: the roots and the scales by the kernel for
    /// one token, without a rank and a block for each token, the others a value for each thread. They refuse a size of
    /// none, a d that the kernel does not divide, no inject, and rows without the roots
    #[test]
    fn a_library_s_products_have_four_launches_around_them() {
        let (f, h) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(128));
        let scales = |inject, d, nt| kernels::gated_residual_scales(f, h, inject, f, d, nt, 1e-6);
        let wide = |d, nt, row| kernels::gated_residual_wide(f, h, f, h, d, nt, row);
        let low = |rank, nt| kernels::gated_residual_low(f, h, rank, nt);
        let gates = |d, nt, row| kernels::gated_residual_gates(f, h, f, f, f, d, nt, row);
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        for nt in [1, 9, 1027] {
            let made = text(scales(h, 2048, nt));
            assert!(made.starts_with(&format!("gated_residual_down_r1 grid 1x{nt}x1 block 32 lds 0 ")), "{made}");
            assert!(made.contains(" down=0x80 inject=0x80 ") && made.contains(" rank=0x0 "), "{made}");
            let made = text(wide(2056, nt, 8));
            assert!(made.starts_with(&format!("gated_residual_wide grid 9x4x{nt} block 256 lds 0 ")), "{made}");
            let made = text(low(256, nt));
            assert!(made.starts_with(&format!("gated_residual_low grid 1x{nt}x1 block 256 lds 0 ")), "{made}");
            let made = text(gates(2048, nt, 8));
            assert!(made.starts_with(&format!("gated_residual_gates grid 8x{nt}x1 block 256 lds 0 ")), "{made}");
        }
        for (inject, d, nt) in [(h, 0, 1), (h, 2048, 0), (h, 2044, 1), (null_mut(), 2048, 1)] {
            let made = scales(inject.cast_const(), d, nt);
            assert!(made.is_err_and(|e| e.starts_with("gated_residual_scales: ")), "{inject:p} {d} {nt}");
        }
        for (d, nt, row) in [(0, 1, 8), (2048, 0, 8), (2048, 1, 3)] {
            assert!(wide(d, nt, row).is_err_and(|e| e.starts_with("gated_residual_wide: ")), "{d} {nt} {row}");
            assert!(gates(d, nt, row).is_err_and(|e| e.starts_with("gated_residual_gates: ")), "{d} {nt} {row}");
        }
        for (rank, nt) in [(0, 1), (256, 0)] {
            assert!(low(rank, nt).is_err_and(|e| e.starts_with("gated_residual_low: ")), "{rank} {nt}");
        }
    }

    /// The sparse attention's launchers at their sizes: a wave for each vector, a block for each 256 values, a group of
    /// 64 queries or one alone for each 128 keys, and a block for each token. The top k is the radix select's, whose
    /// equal scores are in the blocks' order, where ggml's network would be the indexer's choice, and a slab's launches
    /// start at its queries. They refuse a size of none and what the kernels do not take
    #[test]
    fn a_sparse_attention_is_launched_by_its_sizes() {
        let (f, h) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(128));
        let (i, u) = (without_provenance_mut::<i32>(256), without_provenance_mut::<u32>(512));
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        let rope = |n, heads, rows, pairs| {
            kernels::rms_norm_rope(f, f, f, f, f, n, heads, rows, pairs, [512, 8192], 1e-6)
        };
        let made = text(rope(256, 16, 1027, 32));
        assert!(made.starts_with("rms_norm_rope grid 16x1027x1 block 32 lds 0 "), "{made}");
        assert!(rope(64, 1, 1, 32).is_ok() && rope(1, 1, 1, 0).is_ok(), "all of a vector turns, or none");
        for (n, heads, rows, pairs) in [(0, 1, 1, 0), (64, 0, 1, 32), (64, 1, 0, 32), (64, 1, 1, 33), (65, 1, 1, 33)] {
            let made = rope(n, heads, rows, pairs);
            assert!(made.is_err_and(|e| e.starts_with("rms_norm_rope: ")), "{n} {heads} {rows} {pairs}");
        }
        let mean = |row, n, pools| kernels::rows_mean(h, i, f, row, n, pools);
        for (pools, groups) in [(1, 1), (2, 1), (3, 2), (512, 256)] {
            let made = text(mean(128, 128, pools));
            assert!(made.starts_with(&format!("rows_mean grid {groups}x1x1 block 256 lds 0 ")), "{made}");
        }
        for (row, n, pools) in [(128, 0, 1), (128, 128, 0), (127, 128, 1), (1 << 20, 1 << 20, 1 << 12)] {
            assert!(mean(row, n, pools).is_err_and(|e| e.starts_with("rows_mean: ")), "{row} {n} {pools}");
        }
        let scores = |p, t, nq| kernels::block_scores(f, h, f, f, p, t, u, nq);
        let sizes = [(1, 1, 1, "1x1x1"), (129, 3, 1, "2x3x1"), (512, 64, 64, "4x1x1"), (512, 65, 64, "4x2x1")];
        for (p, t, nq, grid) in sizes {
            let made = text(scores(p, t, nq));
            assert!(made.starts_with(&format!("block_scores grid {grid} block 256 lds 36864 ")), "{made}");
        }
        for (p, t, nq) in [(0, 1, 1), (1, 0, 1), (1, 1, 2), (1, 64, 16), (1, 1, 0)] {
            assert!(scores(p, t, nq).is_err_and(|e| e.starts_with("block_scores: ")), "{p} {t} {nq}");
        }
        // queries, blocks and k of a choice, and the launches
        let choice = |p, t, k| {
            let slabs = kernels::block_choice(f, h, f, p, t, k, f, i, u, t >= 16);
            slabs.collect::<Result<Vec<_>, _>>().map(|slabs| {
                slabs.iter().flat_map(|ds| ds.as_ref().to_vec()).map(|d| text(Ok(d))).collect::<Vec<_>>()
            })
        };
        for (p, t, k, slabs) in [(1, 1, 1, 1), (512, 256, 512, 1), (1024, 257, 512, 2), (32768, 2048, 512, 8)] {
            let made = choice(p, t, k).expect("launches");
            let names: Vec<&str> = made.iter().filter_map(|l| l.split(' ').next()).collect();
            assert_eq!(names, ["block_scores", "topk_radix"].repeat(slabs), "{p} {t} {k}");
            for (slab, of) in made.chunks(2).enumerate() {
                let (at, block) = (|by: usize, from: usize| format!("={:#x} ", from + slab * 256 * by), " pos");
                let (q, pos, sel) = (at(4 * 512, 64), at(4, 64), at(4 * k as usize, 256));
                assert!(of[0].contains(&format!(" q{q}")) && of[0].contains(&format!("{block}{pos}")), "{}", of[0]);
                assert!(of[0].contains(&format!(" pbase{}", at(4, 512))), "{}", of[0]);
                let choice = format!("{} ", of[1]);
                assert!(choice.contains(&format!("{block}{pos}")) && choice.contains(&format!(" sel{sel}")),
                        "{}", of[1]);
            }
        }
        for (p, t, k) in [(0, 1, 1), (512, 1, 0), (512, 1, 513), (100, 1, 101), (1 << 20, 1, 513)] {
            assert!(choice(p, t, k).is_err(), "{p} {t} {k}");
        }
        let attention = |n_sel, n_tok| kernels::sparse_attn_kv(f, f, h, h, i, f, f, n_sel, n_tok, [512, 8192]);
        for n_tok in [1, 1027] {
            let made = text(attention(2051, n_tok));
            assert!(made.starts_with(&format!("sparse_attn_kv grid {n_tok}x1x1 block 1024 lds 34816 ")), "{made}");
        }
        for (n_sel, n_tok) in [(0, 1), (2051, 0)] {
            assert!(attention(n_sel, n_tok).is_err_and(|e| e.starts_with("sparse_attn_kv: ")), "{n_sel} {n_tok}");
        }
    }

    /// The split attention has a block for each piece of a token's cells, the last one's too, and a wave of the second
    /// launch for each head and part of its values; its scratch has room for the pieces that the first launch writes
    #[test]
    fn a_split_attention_has_all_cells() {
        let (f, h, i) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(512),
                         without_provenance_mut::<i32>(256));
        let split = |n_sel, n_tok| kernels::sparse_attn_split(f, h, i, f, f, f, n_sel, n_tok, 0.5);
        let sizes = [(1, 1, 1), (208, 2, 1), (209, 2, 2), (416, 1, 2), (2051, 3, 10), (2081, 15, 11)];
        for (n_sel, n_tok, pieces) in sizes {
            let ds = split(n_sel, n_tok).expect("the launches");
            let [part, fold] = [0, 1].map(|k| Step::Kernel(ds[k]).text());
            let says = |made: &str, all: &[String]| {
                let words: Vec<&str> = made.split(' ').collect();
                assert!(all.iter().all(|w| words.contains(&w.as_str())), "{all:?}: {made}");
            };
            let pieces_are = format!("pieces={pieces:#x}");
            assert!(part.starts_with(&format!("sparse_attn_part grid {pieces}x{n_tok}x1 block 512 ")), "{part}");
            says(&part, &[format!("n_sel={n_sel:#x}"), pieces_are.clone()]);
            assert!(fold.starts_with(&format!("sparse_attn_fold grid 32x{n_tok}x1 block 256 lds 0 ")), "{fold}");
            says(&fold, &[format!("n_tok={n_tok:#x}"), pieces_are]);
            let floats = kernels::sparse_attn_part_floats(n_sel, n_tok);
            assert_eq!(floats, (pieces * n_tok) as usize * (64 * 512 + 64 * 2), "{n_sel} {n_tok}");
        }
        for (n_sel, n_tok) in [(0, 1), (2051, 0)] {
            assert!(split(n_sel, n_tok).is_err_and(|e| e.starts_with("sparse_attn_split: ")), "{n_sel} {n_tok}");
        }
        // and the builder refuses them while it records
        for (n_sel, n_tok, taken) in [(1, 1, true), (0, 1, false), (2051, 0, false)] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            // SAFETY: nothing runs it
            let made = unsafe { attention_split(&mut b, n_sel, n_tok, 100, 0) };
            assert!(made.is_ok() == taken, "{n_sel} {n_tok}: {made:?}");
        }
        assert_eq!(kernels::sparse_attn_part_floats(u32::MAX, u32::MAX), usize::MAX, "past a usize");
    }

    /// Qwen4's split attention: a block for each piece of a token's cells, the last one's too, then a block for each
    /// head, the two launches over the same scratch, which has room for all pieces
    #[test]
    fn a_split_attention_of_qwen4_has_all_cells() {
        let at = |k: usize| without_provenance_mut::<f32>(k * 4096);
        let half = |k: usize| without_provenance_mut::<u16>(k * 4096);
        let split = |n_sel, n_tok| kernels::sparse_attn_kv_split(at(1), at(2), half(3), half(4),
                                                                 without_provenance_mut(5 * 4096), at(6), at(7), at(8),
                                                                 n_sel, n_tok, [512, 8192]);
        for (n_sel, n_tok, pieces) in [(1, 1, 1), (224, 2, 1), (225, 2, 2), (448, 1, 2), (2051, 8, 10), (2241, 3, 11)] {
            let ds = split(n_sel, n_tok).expect("the launches");
            let [part, fold] = [0, 1].map(|k| Step::Kernel(ds[k]).text());
            assert_eq!(part, format!("sparse_attn_kv_part grid {pieces}x{n_tok}x1 block 1024 lds 34816 q=0x1000 \
                                      k=0x3000 v=0x4000 cells=0x5000 mask=0x6000 part=0x7000 n_sel={n_sel:#x} \
                                      pieces={pieces:#x}"));
            assert_eq!(fold, format!("sparse_attn_kv_fold grid 16x{n_tok}x1 block 256 lds 0 part=0x7000 gate=0x2000 \
                                      out=0x8000 pieces={pieces:#x} s_head=0x200 s_row=0x2000"));
            let floats = kernels::sparse_attn_kv_part_floats(n_sel, n_tok);
            assert_eq!(floats, (pieces * n_tok) as usize * (16 * 256 + 16 * 2), "{n_sel} {n_tok}");
        }
        for (n_sel, n_tok) in [(0, 1), (2051, 0)] {
            assert!(split(n_sel, n_tok).is_err_and(|e| e.starts_with("sparse_attn_kv_split: ")), "{n_sel} {n_tok}");
        }
        assert_eq!(kernels::sparse_attn_kv_part_floats(u32::MAX, u32::MAX), usize::MAX, "past a usize");
    }

    /// The blocks that a choice is of are at least its k, which is at most 512, and no more than the cache has or the
    /// cells have, and its cache begins where the kernel can read 16 values at once; the values of a mean are a u32;
    /// and the epsilon and the pairs of a norm's rotation
    #[test]
    fn a_choice_holds_its_sizes() {
        let r = Rec::new();
        let [q, pos] = [[128, 4, 1], [1, 1, 1]].map(|ne| r.leaf(F32, &ne).expect("a leaf"));
        let (cache, pbase) = (r.leaf(F16, &[128, 700]).expect("a leaf"), r.leaf(I32, &[1]).expect("a leaf"));
        for (blocks, k, builds) in [(700, 512, true), (512, 512, true), (1, 1, true), (701, 512, false),
                                    (700, 513, false), (511, 512, false), (700, 0, false), (0, 0, false),
                                    (-1, 1, false)] {
            let made = unsafe { block_choice(&r, q, cache, pos, pbase, blocks, k) };
            assert_eq!(made.is_ok(), builds, "the best {k} of {blocks}");
        }
        for (offs, builds) in [(0, true), (32, true), (256, true), (2, false), (4, false), (16, false)] {
            let keys = r.view_2d(cache, 128, 699, 256, offs).expect("a view");
            let made = unsafe { block_choice(&r, q, keys, pos, pbase, 600, 512) };
            assert_eq!(made.is_ok(), builds, "a cache from {offs} B on");
        }
        let x = r.leaf(F16, &[1 << 20, 4]).expect("a leaf");
        for (blocks, builds) in [(4095, true), (4096, false)] {
            let made = unsafe { rows_mean(&r, x, r.leaf(I32, &[4, blocks]).expect("a leaf")) };
            assert_eq!(made.is_ok(), builds, "the means of {blocks} blocks");
        }
        let choice = unsafe { block_choice(&r, q, cache, pos, pbase, 600, 512) }.expect("a choice");
        let [tail, tail_pos] = [I32, F32].map(|ty| r.leaf(ty, &[3]).expect("a leaf"));
        for (blocks, builds) in [(600, true), (700, true), (599, false), (512, false)] {
            let [cells, ends] = [I32, F32].map(|ty| r.leaf(ty, &[4, blocks]).expect("a leaf"));
            let made = chosen_cells(&r, &choice, cells, ends, None, tail, tail_pos);
            assert_eq!(made.is_ok(), builds, "cells of {blocks} blocks for a choice of 600");
        }
        let t = |n: i64| r.leaf(F32, &[n]).expect("a leaf");
        for (n, pairs, builds) in [(64, 32, true), (65, 32, true), (2, 1, true), (63, 32, false), (1, 1, false),
                                   (64, 0, false)] {
            assert_eq!(NormRope::new(&r, t(n), t(pairs), 1e-6).is_ok(), builds, "{pairs} pairs of {n}");
        }
        for (eps, builds) in [(1e-6, true), (0.0, false), (-1e-6, false), (f32::NAN, false), (f32::INFINITY, false)] {
            assert_eq!(NormRope::new(&r, t(64), t(32), eps).is_ok(), builds, "eps {eps}");
        }
    }

    /// The weights of a norm's rotation, a choice and its cells are of the recording they were made in, as a stream is
    #[test]
    fn a_choice_stays_in_its_recording() {
        let refused = |what: &str| format!("sparse::{what}: weights, a Gu, a stream, a choice or a table of \
                                            another recording, or of this Rec before it was cleared");
        let leaf = |r: &Rec, ty: Ty, ne: &[i64]| r.leaf(ty, ne).expect("a leaf");
        let w = |r: &Rec| NormRope::new(r, leaf(r, F32, &[8]), leaf(r, F32, &[4]), 1e-6).expect("weights");
        let choice = |r: &Rec| {
            let (q, cache) = (leaf(r, F32, &[128, 4]), leaf(r, F16, &[128, 9]));
            unsafe { block_choice(r, q, cache, leaf(r, F32, &[1]), leaf(r, I32, &[1]), 9, 8) }.expect("a choice")
        };
        let turn = |r: &Rec, w: &NormRope| {
            rms_norm_rope(r, leaf(r, F32, &[8]), w, leaf(r, F32, &[1])).map(|_| ())
        };
        let cells = |r: &Rec, c: &Choice| {
            let (tail, tail_pos) = (leaf(r, I32, &[3]), leaf(r, F32, &[3]));
            chosen_cells(r, c, leaf(r, I32, &[4, 9]), leaf(r, F32, &[4, 9]), None, tail, tail_pos)
        };
        let attend = |r: &Rec, c: &Chosen| {
            let (q, k) = (leaf(r, F32, &[256, 16]), leaf(r, F16, &[512, 36]));
            unsafe { sparse_attn_kv(r, q, q, k, k, c) }.map(|_| ())
        };
        let split = |r: &Rec, c: &Chosen| {
            let (q, k) = (leaf(r, F32, &[256, 16]), leaf(r, F16, &[512, 36]));
            unsafe { sparse_attn_kv_split(r, q, q, k, k, c) }.map(|_| ())
        };
        let (a, b) = (Rec::new(), Rec::new());
        let chosen = |r: &Rec| cells(r, &choice(r)).expect("cells");
        assert_eq!((turn(&a, &w(&a)), attend(&a, &chosen(&a))), (Ok(()), Ok(())));
        assert_eq!(split(&a, &chosen(&a)), Ok(()));
        assert_eq!(turn(&a, &w(&b)), Err(refused("rms_norm_rope")));
        assert_eq!(cells(&a, &choice(&b)).map(|_| ()), Err(refused("chosen_cells")));
        assert_eq!(attend(&a, &chosen(&b)), Err(refused("sparse_attn_kv")));
        assert_eq!(split(&a, &chosen(&b)), Err(refused("sparse_attn_kv_split")));
        // after a clear, with as many tensors at the same places as before it
        let (before, of, at) = (w(&a), choice(&a), chosen(&a));
        a.clear();
        let _ = (w(&a), choice(&a), chosen(&a));
        assert_eq!(turn(&a, &before), Err(refused("rms_norm_rope")));
        assert_eq!(cells(&a, &of).map(|_| ()), Err(refused("chosen_cells")));
        assert_eq!(attend(&a, &at), Err(refused("sparse_attn_kv")));
        assert_eq!(split(&a, &at), Err(refused("sparse_attn_kv_split")));
    }

    /// A table of shared experts is of the recording it was made in, and the product through it takes an input for each
    /// token or slot of it, and no other
    #[test]
    fn a_table_of_shared_experts_stays_in_its_recording() {
        // SAFETY: nothing copies, runs over or reads them
        let counters = unsafe { Exl3Counters::fake(1 << 40, 64) };
        let t = |r: &Rec, ty, ne: &[i64]| r.leaf(ty, ne).expect("a leaf");
        let table = |r: &Rec| exl3_share(r, t(r, I32, &[4, 3])).expect("a table");
        let product = |r: &Rec, shared: &SharedExperts, ty, x: &[i64]| {
            let (trellis, suh, svh) = (t(r, I16, &[48, 40, 24, 6]), t(r, F32, &[384, 6]), t(r, F32, &[640, 6]));
            let w = Exl3Stack::new(r, trellis, suh, svh).expect("a stack");
            // SAFETY: nothing runs it
            unsafe { exl3_linear_shared(r, t(r, ty, x), shared, w, &counters) }.map(|y| r.d(y).ne)
        };
        let refused = Err("exl3::exl3_linear_shared: weights, a Gu, a stream, a choice or a table of \
                           another recording, or of this Rec before it was cleared".to_string());
        let (a, b) = (Rec::new(), Rec::new());
        for x in [[384, 1, 3], [384, 4, 3]] {
            assert_eq!(product(&a, &table(&a), F32, &x), Ok([640, 4, 3, 1]));
            assert_eq!(product(&a, &table(&b), F32, &x), refused);
        }
        for (ty, x) in [(F16, [384, 1, 3, 1]), (F32, [368, 1, 3, 1]), (F32, [384, 2, 3, 1]), (F32, [384, 3, 4, 1]),
                        (F32, [384, 1, 2, 1]), (F32, [384, 1, 4, 1]), (F32, [384, 1, 3, 2]), (F32, [384, 12, 1, 1])] {
            let made = product(&a, &table(&a), ty, &x);
            let said = ": x F32 [384, 1|4, 3], contiguous; 12 slots × 2 groups of counters";
            assert!(made.as_ref().is_err_and(|e| e.ends_with(said)), "{x:?}: {made:?}");
        }
        let before = table(&a);
        a.clear();
        let _ = (table(&a), table(&a));
        assert_eq!(product(&a, &before, F32, &[384, 1, 3]), refused);
    }

    /// One table serves the three products of a layer's experts, launched once and before them. Each is launched as
    /// `exl3_linear_ids` is, but for the table in place of the ids: so at its split, which a slot's bits hang on
    #[test]
    fn one_table_serves_a_layer() {
        let plan = |shared: bool| {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (x, ids, counters) = (b.t("x", F32, &[4096, 1, 3]), b.t("ids", I32, &[8, 3]), b.counters(200));
            let [gate, up, down] = [("gate", [32, 128, 256, 9]), ("up", [32, 128, 256, 9]), ("down", [48, 256, 128, 9])]
                .map(|(w, ne)| stack(&mut b, w, ne).expect("a stack"));
            let (r, table) = (&b.r, if shared { exl3_share(&b.r, ids).ok() } else { None });
            // SAFETY: nothing runs them
            let of = |x, w| unsafe {
                match &table {
                    Some(table) => exl3_linear_shared(r, x, table, w, &counters),
                    None => exl3_linear_ids(r, x, ids, w, &counters),
                }.expect("a product")
            };
            r.sink(of(swiglu(r, of(x, gate), of(x, up), f32::INFINITY).expect("the product"), down));
            let mut p = Planned::default();
            r.finish(None, &mut p).expect("a plan");
            p
        };
        let (shared, own) = (plan(true), plan(false));
        let names = |p: &Planned| p.tape().ops.iter().map(|op| op.lk.name()).collect::<Vec<_>>();
        let of = ["exl3_linear_shared", "exl3_linear_shared", "swiglu", "exl3_linear_shared"];
        assert_eq!(names(&shared), [&["exl3_share"][..], &of].concat());
        assert_eq!(names(&own), of.map(|name| name.replace("shared", "ids")));
        let ops = &shared.tape().ops;
        for (i, of) in [(1, 0), (2, 1), (4, 3)] {
            assert_eq!(ops[i].srcs[6], ops[0].dst, "the table");
            let (step, like) = (shared.tape().step_lines(i), own.tape().step_lines(of));
            let rest = |lines: &[String]| {
                assert_eq!(lines.len(), 1);
                let words = lines[0].split(' ').skip(1);
                words.filter(|w| !w.starts_with("ids=") && !w.starts_with("table=")).map(str::to_string)
                     .collect::<Vec<_>>()
            };
            assert_eq!(rest(&step), rest(&like));
            assert_eq!(rest(&step).len(), step[0].split(' ').count() - 2, "but for the name and the table");
        }
    }

    /// The launchers' own limits: the slots that a block's LDS has room for, and the tile rows of two slots, which the
    /// builder holds to already
    #[test]
    fn shared_experts_are_launched_within_their_lds() {
        let (f, i) = (without_provenance_mut::<f32>(64), without_provenance_mut::<i32>(256));
        let (h, u) = (without_provenance_mut::<u16>(512), without_provenance_mut::<u32>(1024));
        for slots in [1, 24, 256] {
            let made = Step::Kernel(kernels::exl3_share(slots, i, i).expect("a launch")).text();
            assert!(made.starts_with("exl3_share grid 1x1x1 block 64 lds 3072 "), "{made}");
        }
        for slots in [0, 257, 1 << 20] {
            assert!(kernels::exl3_share(slots, i, i).is_err_and(|e| e.starts_with("exl3_share: ")), "{slots}");
        }
        let shared = |slots, kts, nts, x_div| {
            kernels::exl3_linear_shared(slots, f, h, f, f, f, f, u, i, kts, nts, 2, x_div)
        };
        for (kts, nts, lds) in [(256, 128, 10256), (128, 256, 10256), (512, 4096, 65536)] {
            let made = Step::Kernel(shared(8, kts, nts, 8).expect("a launch")).text();
            assert!(made.contains(&format!(" lds {lds} ")), "{made}");
        }
        // 640 tile rows in one block, as `exl3_linear_ids` takes them
        assert!(kernels::exl3_linear_ids(8, f, h, f, f, f, f, u, i, 640, 4096, 2, 8).is_ok());
        for (slots, kts, nts, x_div) in [(8, 640, 4096, 8), (8, 0, 128, 8), (8, 4, 128, 8), (8, 256, 12, 8),
                                         (8, 256, 128, 0), (8, 256, 128, 3)] {
            let made = shared(slots, kts, nts, x_div);
            assert!(made.is_err_and(|e| e.starts_with("exl3_linear_shared: ")), "{slots} {kts} {nts} {x_div}");
        }
        // SAFETY: nothing copies, runs over or reads them
        let (r, counters) = (Rec::new(), unsafe { Exl3Counters::fake(1 << 40, 1024) });
        let t = |ty, ne: &[i64]| r.leaf(ty, ne).expect("a leaf");
        let table = exl3_share(&r, t(I32, &[8, 1])).expect("a table");
        for (kts, nts, said) in [(512, 4096, None), (640, 4096, Some("640 tile rows in 1 parts take 81920 B of LDS")),
                                 (4, 128, Some("4 x 128 tiles: not whole blocks"))] {
            let (suh, svh) = (t(F32, &[16 * kts, 9]), t(F32, &[16 * nts, 9]));
            let w = Exl3Stack::new(&r, t(I16, &[32, nts, kts, 9]), suh, svh).expect("a stack");
            // SAFETY: nothing runs it
            let made = unsafe { exl3_linear_shared(&r, t(F32, &[16 * kts, 1, 1]), &table, w, &counters) };
            let said = said.map(|said| format!("exl3::exl3_linear_shared: {said}"));
            let as_said = match (&made, &said) {
                (Err(e), Some(said)) => e.starts_with(said),
                (made, said) => made.is_ok() && said.is_none(),
            };
            assert!(as_said, "{kts} x {nts}: {made:?}");
        }
    }

    /// A routing is of the recording it was made in, as a choice is
    #[test]
    fn a_routing_stays_in_its_recording() {
        let leaf = |r: &Rec, ne: &[i64]| r.leaf(F32, ne).expect("a leaf");
        let routing = |r: &Rec| softmax_router(r, leaf(r, &[256, 3]), 4).expect("a routing");
        let combine = |r: &Rec, routing: &Routing| {
            moe_combine_gated(r, leaf(r, &[16, 4, 3]), routing, leaf(r, &[16, 3]), leaf(r, &[1, 3])).map(|_| ())
        };
        let refused = Err("moe::moe_combine_gated: weights, a Gu, a stream, a choice or a table of \
                           another recording, or of this Rec before it was cleared".to_string());
        let (a, b) = (Rec::new(), Rec::new());
        assert_eq!(combine(&a, &routing(&a)), Ok(()));
        assert_eq!(combine(&a, &routing(&b)), refused);
        // after a clear, with as many tensors at the same places as before it
        let before = routing(&a);
        a.clear();
        let _ = (routing(&a), routing(&a));
        assert_eq!(combine(&a, &before), refused);
        assert!(before.out(&a).is_err_and(|e| e.starts_with("moe::Routing::out: ")) && routing(&a).out(&b).is_err());
    }

    /// The weights are of the router's launch, which is the ids' node. So each that has them has the router before it,
    /// where nothing else in the plan comes from the ids: the combine, and the routing's own outputs
    #[test]
    fn a_routings_weights_come_after_its_router() {
        let plan = |of: &dyn Fn(&Rec, &Routing)| {
            let r = Rec::new();
            of(&r, &softmax_router(&r, r.leaf(F32, &[256, 3]).expect("a leaf"), 4).expect("a routing"));
            let mut p = Planned::default();
            r.finish(None, &mut p).expect("a plan");
            p.tape().ops.iter().map(|op| op.lk.name()).collect::<Vec<_>>()
        };
        let combine = |r: &Rec, routing: &Routing| {
            let leaf = |ne: &[i64]| r.leaf(F32, ne).expect("a leaf");
            r.out(moe_combine_gated(r, leaf(&[16, 4, 3]), routing, leaf(&[16, 3]), leaf(&[1, 3])).expect("a combine"));
        };
        let out = |r: &Rec, routing: &Routing| routing.out(r).expect("its own recording");
        assert_eq!(plan(&combine), ["softmax_router", "moe_combine_gated"]);
        assert_eq!(plan(&out), ["softmax_router"]);
        let r = Rec::new();
        let routing = softmax_router(&r, r.leaf(F32, &[256, 3]).expect("a leaf"), 4).expect("a routing");
        out(&r, &routing);
        let weights = r.src(routing.ids(), 1).expect("the weights");
        assert_eq!((&*r.outs_i32(), &*r.outs()), (&[routing.ids()][..], &[weights][..]));
        let both = ["softmax_router", "moe_combine_gated"];
        assert_eq!(plan(&|r, routing| { combine(r, routing); out(r, routing) }), both);
        assert_eq!(plan(&|r, routing| { out(r, routing); combine(r, routing) }), both);
    }

    /// The router's launcher and the gated combine's at their sizes: a wave for each token, a block for each 256
    /// values. They refuse a size of none and more experts than a wave writes
    #[test]
    fn a_routing_is_launched_by_its_tokens() {
        let (f, i) = (without_provenance_mut::<f32>(64), without_provenance_mut::<i32>(256));
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        let route = |rows, used| kernels::softmax_router(f, i, f, rows, 257, used);
        for (rows, used) in [(1, 1), (1, 8), (1027, 32)] {
            let made = text(route(rows, used));
            assert!(made.starts_with(&format!("softmax_router grid {rows}x1x1 block 32 lds 0 ")), "{made}");
        }
        for (rows, used) in [(0, 8), (1, 0), (1, 33)] {
            assert!(route(rows, used).is_err_and(|e| e.starts_with("softmax_router: ")), "{rows} {used}");
        }
        let combine = |n_embd, used, rows| kernels::moe_combine_gated(f, f, f, f, f, n_embd, used, rows, 257);
        for (n_embd, rows, groups) in [(1, 1, 1), (256, 1, 1), (257, 1, 2), (2048, 1, 8), (2048, 512, 4096)] {
            let made = text(combine(n_embd, 8, rows));
            assert!(made.starts_with(&format!("moe_combine_gated grid {groups}x1x1 block 256 lds 0 ")), "{made}");
        }
        for (n_embd, used, rows) in [(0, 8, 1), (2048, 0, 1), (2048, 8, 0)] {
            let made = combine(n_embd, used, rows);
            assert!(made.is_err_and(|e| e.starts_with("moe_combine_gated: ")), "{n_embd} {used} {rows}");
        }
    }

    /// Qwen4's experts from the router's product to the output, for 3 tokens: one product has the router's logits and
    /// the shared expert's gate, the three stacks take the routing's ids, and the combine its weights, which the plan
    /// keeps from the router's launch to it
    #[test]
    fn a_mixture_of_experts_goes_through_the_builders() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let t = 3i64;
        let (x, router) = (b.t("x", F32, &[2048, t]), b.t("router", F16, &[2048, 257]));
        let counters = b.counters(96);
        let all = mmv(&b.r, router, x).expect("the product");
        let logits = b.r.view_2d(all, 256, t, 1028, 0).expect("a view");
        let gate = b.r.view_2d(all, 1, t, 1028, 1024).expect("a view");
        let routing = softmax_router(&b.r, logits, 8).expect("a routing");
        let stacks = [("gate", [64, 32, 128, 256]), ("up", [64, 32, 128, 256]), ("down", [64, 128, 32, 256])]
            .map(|(w, ne)| stack(&mut b, w, ne).expect("a stack"));
        let [sg, su, sd] = [("sg", [128, 32, 128, 1]), ("su", [128, 32, 128, 1]), ("sd", [128, 128, 32, 1])]
            .map(|(w, ne)| matrix(&mut b, w, ne).expect("a matrix"));
        let [gates, ups, downs] = stacks;
        let each = b.r.view_3d(x, [2048, 1, t], 8192, 8192, 0).expect("a view");
        // SAFETY: nothing runs them
        let (experts, shared) = unsafe {
            let of = |x, w| exl3_linear_ids(&b.r, x, routing.ids(), w, &counters).expect("the experts");
            let gu = swiglu(&b.r, of(each, gates), of(each, ups), f32::INFINITY).expect("the experts' product");
            let one = |x, w| exl3_linear(&b.r, x, w, &counters).expect("the shared expert");
            (of(gu, downs), one(swiglu(&b.r, one(x, sg), one(x, su), f32::INFINITY).expect("its product"), sd))
        };
        let y = moe_combine_gated(&b.r, experts, &routing, shared, gate).expect("the output");
        b.r.sink(y);
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        assert_eq!(names, ["mmv", "softmax_router", "exl3_linear_ids", "exl3_linear_ids", "swiglu", "exl3_linear_ids",
                           "exl3_linear", "exl3_linear", "swiglu", "exl3_linear", "moe_combine_gated"]);
        let lines: Vec<String> = (0..ops.len()).flat_map(|op| p.tape().step_lines(op)).collect();
        for (i, fields) in [(0, "257x1x1 k=0x800 ncols=0x3 stride_col_dst=0x101"), (1, "3x1x1 row=0x101 n_used=0x8"),
                            (2, "1x16x24 kts=0x80 nts=0x20 k=0x4 x_div=0x8"), (4, "n=0x3000 limit=0x7f800000"),
                            (5, "4x4x24 kts=0x20 nts=0x80 k=0x4 x_div=0x1"), (8, "n=0x600 limit=0x7f800000"),
                            (10, "24x1x1 n_embd=0x800 n_used=0x8 n=0x1800 row=0x101")] {
            let words: Vec<&str> = lines[i].split(' ').collect();
            assert!(fields.split(' ').all(|f| words.contains(&f)), "{fields}: {}", lines[i]);
        }
        // each op's sources that a launch made, by the launch; those that are views of one, and the weights, which the
        // router writes beside its output, are not seen here. The combine names the router by the ids
        let maker = |j: u32| ops.iter().position(|op| op.dst == j);
        let made: Vec<Vec<usize>> = ops.iter().map(|op| op.srcs.iter().filter_map(|&j| maker(j)).collect()).collect();
        let want: [&[usize]; 11] = [&[], &[], &[1], &[1], &[2, 3], &[4, 1], &[], &[], &[6, 7], &[8], &[5, 9, 1]];
        assert_eq!(made, want);
        // the weights are one tensor in both launches
        assert_eq!(ops[10].srcs[1], ops[1].srcs[1]);
    }

    /// Qwen4's sparse attention from the projections to the output, over 9 tokens in a cache of two slots: each launch
    /// reads what the one before it made, the keys, the values and the blocks' keys out of the caches after they were
    /// written there, and the cells and the mask of one choice at the queries' positions
    #[test]
    fn a_sparse_attention_goes_through_the_builders() {
        const ROW: usize = 8192 * 4;
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let t = 9i64;
        let (pos, rates) = (b.t("pos", F32, &[t]), b.t("rates", F32, &[32]));
        let norms = ["q", "k", "index q", "index k"].map(|name| {
            let w = b.t(name, F32, &[if name.len() == 1 { 256 } else { 128 }]);
            NormRope::new(&b.r, w, rates, 1e-6).expect("weights")
        });
        let (qg, rows) = (b.t("qg", F32, &[8192, t]), b.t("rows", I32, &[t]));
        let half = |offs| b.r.view_4d(qg, [256, 16, t, 1], [2048, ROW, 9 * ROW], offs).expect("a view");
        let (q, gate) = (half(0), half(1024));
        let q = rms_norm_rope(&b.r, q, &norms[0], pos).expect("the queries");
        // the keys and the values go to the caches
        let caches = ["keys", "values"].map(|name| b.t(name, F16, &[512, 8192]));
        let proj = b.t("k's", F32, &[256, 2, t]);
        let k = rms_norm_rope(&b.r, proj, &norms[1], pos).expect("the keys");
        let k = b.r.view_2d(k, 512, t, 2048, 0).expect("a view");
        let v = b.t("v's", F32, &[512, t]);
        // SAFETY: nothing runs it
        let [k, v] = [(caches[0], k), (caches[1], v)]
            .map(|(to, x)| unsafe { set_rows(&b.r, to, x, rows) }.expect("rows"));
        // the indexer's: 4 queries and a raw key a row, two blocks that end in the chunk
        let qk = b.t("qk", F32, &[640, t]);
        let iq = b.r.view_4d(qk, [128, 4, t, 1], [512, 2560, 9 * 2560], 0).expect("a view");
        let iq = rms_norm_rope(&b.r, iq, &norms[2], pos).expect("the indexer's queries");
        let raw = b.r.view_2d(qk, 128, t, 2560, 2048).expect("a view");
        let (raw_cache, members) = (b.t("raw keys", F16, &[128, 8192]), b.t("members", I32, &[4, 2]));
        let (starts, at) = (b.t("starts", F32, &[2]), b.t("at", I32, &[2]));
        let (pools, pbase) = (b.t("blocks", F16, &[128, 2048]), b.t("pbase", I32, &[t]));
        // SAFETY: nothing runs it
        let choice = unsafe {
            let raw = set_rows(&b.r, raw_cache, raw, rows).expect("rows");
            let key = rows_mean(&b.r, raw, members).expect("the means");
            let key = b.r.view_4d(key, [128, 1, 2, 1], [512, 512, 1024], 0).expect("a view");
            let key = rms_norm_rope(&b.r, key, &norms[3], starts).expect("the blocks' keys");
            let key = b.r.view_2d(key, 128, 2, 512, 0).expect("a view");
            let pools = set_rows(&b.r, pools, key, at).expect("rows");
            block_choice(&b.r, iq, pools, pos, pbase, 1024, 512)
        }.expect("a choice");
        let (cells, ends) = (b.t("cells", I32, &[4, 1024]), b.t("ends", F32, &[4, 1024]));
        let (base, tail, tail_pos) = (b.t("base", F32, &[t]), b.t("tail", I32, &[3, t]), b.t("tail_pos", F32, &[3, t]));
        let chosen = chosen_cells(&b.r, &choice, cells, ends, Some(base), tail, tail_pos).expect("the cells");
        // SAFETY: nothing runs it
        let y = unsafe { sparse_attn_kv(&b.r, q, gate, k, v, &chosen) }.expect("the attention");
        b.r.sink(y);
        // the other form of it, over the same
        // SAFETY: nothing runs it
        let y = unsafe { sparse_attn_kv_split(&b.r, q, gate, k, v, &chosen) }.expect("the attention");
        b.r.sink(y);
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        assert_eq!(names, ["rms_norm_rope", "rms_norm_rope", "set_rows", "set_rows", "rms_norm_rope", "set_rows",
                           "rows_mean", "rms_norm_rope", "set_rows", "block_choice", "sel_expand", "sel_expand",
                           "sparse_attn_kv", "sparse_attn_kv_split"]);
        let lines: Vec<String> = (0..ops.len()).flat_map(|op| p.tape().step_lines(op)).collect();
        for (i, fields) in [(0, "16x9x1 ncols=0x100 nheads=0x10 pairs=0x20 s_head=0x200 s_row=0x2000"),
                            (1, "2x9x1 nheads=0x2 s_head=0x100 s_row=0x200"),
                            (4, "4x9x1 ncols=0x80 nheads=0x4 s_head=0x80 s_row=0x280"), (6, "1x1x1 row=0x80 n=0x100"),
                            (7, "1x2x1 nheads=0x1 s_row=0x80"), (9, "8x9x1 p=0x400 t=0x9 nq=0x1"),
                            (10, "9x1x1 p=0x400 k=0x200"), (11, "9x9x1 select_k=0x200"), (12, "9x9x1 select_k=0x200"),
                            (13, "9x1x1 n_sel=0x803 s_head=0x200 s_row=0x2000"),
                            (14, "10x9x1 n_sel=0x803 pieces=0xa"),
                            (15, "16x9x1 pieces=0xa s_head=0x200 s_row=0x2000")] {
            let words: Vec<&str> = lines[i].split(' ').collect();
            assert!(fields.split(' ').all(|f| words.contains(&f)), "{fields}: {}", lines[i]);
        }
        // each op's sources that a launch made or wrote to, by the launch: a cache is its writer's from then on. Those
        // that are views of one are not seen here
        let maker = |j: u32| ops.iter().position(|op| op.dst == j);
        let made: Vec<Vec<usize>> = ops.iter().map(|op| op.srcs.iter().filter_map(|&j| maker(j)).collect()).collect();
        let want: [&[usize]; 14] = [&[], &[], &[], &[], &[], &[], &[5], &[], &[], &[4, 8], &[9], &[9],
                                    &[0, 2, 3, 10, 11], &[0, 2, 3, 10, 11]];
        assert_eq!(made, want);
    }

    /// The conditions that a safe builder's proof rests on, each broken alone: the builder refuses it, and takes the
    /// same tensors as they should be. And those of the sparse attention's other builders, whose rules are on the
    /// indices alone
    #[test]
    fn safe_builders_hold_each_condition() {
        // a builder's name and its call, over the tensors of `good` with one of them, `k`, as `bad` says
        type Tensor = (Ty, [i64; 4], How);
        #[derive(Clone, Copy, Debug)]
        enum How { Packed, Rows([usize; 3]), Steps([usize; 3]) }
        use How::{Packed, Rows, Steps};
        type Call = fn(&Rec, &[Tn]) -> Result<Tn, String>;
        type Table<'a> = (&'a str, Call, &'a [Tensor], &'a [(usize, Tensor)]);
        let plain = |ty, ne: [i64; 4]| (ty, ne, Packed);
        let (x, w) = (plain(F32, [8, 6, 2, 1]), plain(F32, [8, 1, 1, 1]));
        // rows of 8 floats 40 B apart, all at one stride; the last dim's at another; within a float; and rows where
        // they lie in x, but of floats 8 B apart
        let (wide, uneven) = ((F32, x.1, Rows([40, 240, 480])), (F32, x.1, Rows([40, 480, 960])));
        let (odd, loose) = ((F32, x.1, Rows([42, 252, 504])), (F32, x.1, Steps([8, 32, 192])));
        let apart = (F32, w.1, Steps([8, 32, 32]));
        let vector = [plain(F32, [7, 1, 1, 1]), plain(F32, [9, 1, 1, 1]), plain(I32, w.1), apart];
        let vectors = |k: usize| vector.map(|v| (k, v));
        let same = [plain(I32, x.1), plain(F32, [8, 6, 1, 1]), plain(F32, [6, 8, 2, 1]), wide, loose];
        let sames = |k: usize| same.map(|t| (k, t));
        let (weight, column) = (plain(F16, [8, 5, 2, 1]), plain(F32, [8, 3, 2, 1]));
        let mask = plain(F32, [10, 2, 1, 1]);
        // a copy's: a stride of parts of an element along each dim, F32 and F16
        let parts = [(F32, x.1, Steps([6, 48, 288])), (F32, x.1, Rows([34, 204, 408])),
                     (F32, x.1, Rows([32, 194, 388])), (F16, x.1, Steps([3, 24, 144])),
                     (F16, x.1, Rows([17, 102, 204])), (F16, x.1, Rows([16, 97, 194]))];
        let cut = |k: usize| parts.map(|t| (k, t));
        let (other, half) = (plain(F16, [6, 8, 1, 2]), plain(F16, x.1));
        let rows = plain(F32, [8, 5, 1, 1]);
        let matrices = |k: usize| [plain(I32, rows.1), plain(F16, rows.1), plain(F32, [7, 5, 1, 1]),
                                   plain(F32, [9, 5, 1, 1]), plain(F32, [8, 5, 2, 1]), plain(F32, [8, 5, 1, 2]),
                                   plain(F32, [8, 0, 1, 1]), (F32, rows.1, Rows([34, 170, 170])),
                                   (F32, rows.1, Steps([6, 48, 240]))].map(|t| (k, t));
        // the stream of 6 tokens, norm, down, up, inject and a block's output: d 16, rank 32
        let site = [plain(F32, [16, 4, 6, 1]), plain(F16, [64, 1, 1, 1]), plain(F16, [64, 32, 1, 1]),
                    plain(F16, [32, 64, 1, 1]), plain(F16, [64, 4, 1, 1]), plain(F32, [16, 6, 1, 1])];
        let residual: Call = |r, t| {
            let x = Branches::new(r, t[0])?;
            let w = GatedResidual::new(r, Mixer::new(r, t[1], t[2], t[3], 1e-6)?, t[4])?;
            let (_, site) = gated_residual_read(r, x, &w)?;
            gated_residual_write(r, site, t[5]).map(|y| y.tensor())
        };
        let by_library: Call = |r, t| {
            let x = Branches::new(r, t[0])?;
            let w = GatedResidual::new(r, Mixer::new(r, t[1], t[2], t[3], 1e-6)?, t[4])?;
            let (_, site) = gated_residual_read_blas(r, x, &w)?;
            gated_residual_write(r, site, t[5]).map(|y| y.tensor())
        };
        // a vector's 3 heads of 8 over 6 rows, w, 4 pairs' rates and the rows' positions
        let turned = [plain(F32, [8, 3, 6, 1]), w, plain(F32, [4, 1, 1, 1]), plain(F32, [6, 1, 1, 1])];
        let rope: Call = |r, t| rms_norm_rope(r, t[0], &NormRope::new(r, t[1], t[2], 1e-6)?, t[3]);
        // 5 queries of the indexer, its cache of 50 blocks, pos and pbase; then the cells of 40 blocks and their ends,
        // a base, tails and their positions; then q, its gate, k and v of 70 rows
        let sparse = [plain(F32, [128, 4, 5, 1]), plain(F16, [128, 50, 1, 1]), plain(F32, [5, 1, 1, 1]),
                      plain(I32, [5, 1, 1, 1]), plain(I32, [4, 40, 1, 1]), plain(F32, [4, 40, 1, 1]),
                      plain(F32, [5, 1, 1, 1]), plain(I32, [3, 5, 1, 1]), plain(F32, [3, 5, 1, 1]),
                      plain(F32, [256, 16, 5, 1]), (F32, [256, 16, 5, 1], Rows([2048, 32768, 163840])),
                      plain(F16, [512, 70, 1, 1]), plain(F16, [512, 70, 1, 1])];
        // the queries of 5 tokens, a cache of 70 rows, and 30 cells a token with their mask
        let split = [plain(F32, [512, 64, 5, 1]), plain(F16, [512, 70, 1, 1]), plain(I32, [30, 5, 1, 1]),
                     plain(F32, [30, 5, 1, 1])];
        let attention: Call = |r, t| unsafe {
            let choice = block_choice(r, t[0], t[1], t[2], t[3], 40, 24)?;
            let chosen = chosen_cells(r, &choice, t[4], t[5], Some(t[6]), t[7], t[8])?;
            sparse_attn_kv(r, t[9], t[10], t[11], t[12], &chosen)
        };
        let attention_split: Call = |r, t| unsafe {
            let choice = block_choice(r, t[0], t[1], t[2], t[3], 40, 24)?;
            let chosen = chosen_cells(r, &choice, t[4], t[5], Some(t[6]), t[7], t[8])?;
            sparse_attn_kv_split(r, t[9], t[10], t[11], t[12], &chosen)
        };
        // the logits of 5 tokens in rows of 257, the outputs of 4 experts for each, the shared expert's and its gates
        let routed = [(F32, [256, 5, 1, 1], Rows([1028, 5140, 5140])), plain(F32, [16, 4, 5, 1]),
                      plain(F32, [16, 5, 1, 1]), (F32, [1, 5, 1, 1], Rows([1028, 5140, 5140]))];
        let mixture: Call = |r, t| moe_combine_gated(r, t[1], &softmax_router(r, t[0], 4)?, t[2], t[3]);
        // the experts of 3 tokens, 8 each
        let slots = plain(I32, [8, 3, 1, 1]);
        // the n-gram embedding of 6 tokens, d 16: the stream, key, value, the window read, the three norms, conv, the
        // window stored; then windows of 3 lanes, those of 7 rows, and a descriptor
        let ngrams = [plain(F32, [16, 4, 6, 1]), plain(F32, [64, 6, 1, 1]), plain(F32, [16, 6, 1, 1]),
                      plain(F32, [9, 24, 1, 1]), plain(F32, [64, 1, 1, 1]), plain(F32, [64, 1, 1, 1]),
                      plain(F32, [64, 1, 1, 1]), plain(F16, [4, 64, 1, 1]), plain(F32, [9, 24, 1, 1]),
                      plain(F32, [9, 24, 3, 1]), plain(F32, [10, 24, 7, 1]), plain(I32, [4, 8, 1, 1])];
        let embedded: Call = |r, t| {
            let (x, w) = (Branches::new(r, t[0])?, NgramEmbedding::new(r, t[4], t[5], t[6], t[7], 1e-6)?);
            let (_, rows) = ngram_embedding(r, x, t[1], t[2], &w, t[3])?;
            ngram_keep(r, &rows, t[8], 6)
        };
        let in_lanes: Call = |r, t| unsafe {
            let (x, w) = (Branches::new(r, t[0])?, NgramEmbedding::new(r, t[4], t[5], t[6], t[7], 1e-6)?);
            ngram_embedding_lanes(r, x, t[1], t[2], &w, t[9], t[11], 3).map(|(x, _)| x.tensor())
        };
        let put: Call = |r, t| unsafe { ngram_put(r, t[9], t[10], t[11], 3, None) };
        // the key and the value, in rows that may lie apart, and a stream of another d or of more or fewer tokens
        let products = |ty: Ty| {
            let apart = |&(k, (of, _, how)): &(usize, Tensor)| !(of == F32 && matches!(how, Rows(_))) || k > 2;
            let streams = [[32, 4, 6, 1], [8, 4, 6, 1], [16, 4, 5, 1], [16, 4, 7, 1]].map(|ne| (0, plain(F32, ne)));
            let uneven = [(1, (F32, ngrams[1].1, Rows([258, 1548, 1548]))),
                          (2, (F32, ngrams[2].1, Rows([66, 396, 396])))];
            let all = [near(1, ngrams[1], ty), near(2, ngrams[2], ty), uneven.to_vec(), streams.to_vec()].concat();
            all.into_iter().filter(|t| t.0 == 0 || matches!(t.1.2, Rows([a, ..]) if a % 4 != 0) || apart(t))
                .collect::<Vec<_>>()
        };
        // windows of any number of lanes, and of any number of rows
        let many = |k: usize, ty: Ty| {
            near(k, ngrams[k], ty).into_iter()
                .filter(|&(_, (of, ne, how))| !(of == F32 && matches!(how, Packed) && ne[..2] == ngrams[k].1[..2]
                                                && ne[3] == 1)).collect::<Vec<_>>()
        };
        // one of `sparse`'s, of another type, more or fewer along each of its dims, and not contiguous
        let others = |k: usize, ty: Ty| near(k, sparse[k], ty);
        fn near(k: usize, (of, ne, _): Tensor, ty: Ty) -> Vec<(usize, Tensor)> {
            let plain = |ty, ne: [i64; 4]| (ty, ne, Packed);
            let mut all = vec![(k, plain(ty, ne)), (k, plain(I16, ne))];
            for dim in 0..4 {
                for by in [-1, 1] {
                    let mut ne = ne;
                    ne[dim] += by;
                    if ne[dim] > 0 || dim < 2 { all.push((k, plain(of, ne))); }
                }
            }
            let size = of.size();
            let far = [ne[0] as usize * size + 4, (ne[0] as usize * size + 4) * ne[1] as usize, 1 << 18];
            if ne[1] > 1 { all.push((k, (of, ne, Rows(far)))); }
            all.push((k, (of, ne, Steps([2 * size, 1 << 12, 1 << 18]))));
            all
        }
        // q, the gate, k and v of both forms of the attention; the gate may lie at any strides
        let not_attended: Vec<_> = [others(9, F16), others(10, F16), others(11, F32), others(12, F32)].concat()
            .into_iter().filter(|&(k, (ty, ne, how))| {
                k != 10 || ty != F32 || ne != sparse[10].1 || matches!(how, Steps(_))
            }).chain([(10, plain(I32, sparse[10].1))]).collect();
        let tables: [Table; 49] = [
            ("exl3::exl3_share: ", |r, t| exl3_share(r, t[0]).map(|shared| shared.table()), &[slots],
             &[(0, plain(F32, slots.1)), (0, plain(I16, slots.1)), (0, plain(I32, [0, 3, 1, 1])),
               (0, plain(I32, [8, 0, 1, 1])), (0, plain(I32, [8, 33, 1, 1])), (0, plain(I32, [257, 1, 1, 1])),
               (0, plain(I32, [8, 3, 2, 1])), (0, plain(I32, [8, 3, 1, 2])), (0, (I32, slots.1, Rows([36, 108, 108]))),
               (0, (I32, slots.1, Steps([8, 32, 96])))]),
            ("copy::to_f16: ", |r, t| to_f16(r, t[0]), &[x],
             &[&[(0, plain(I32, x.1)), (0, half), (0, plain(F32, [8, 6, 2, 2]))][..], &cut(0)].concat()),
            ("copy::copy: ", |r, t| copy(r, t[0], t[1]), &[x, other],
             &[&[(0, plain(I32, x.1)), (0, plain(I16, x.1)), (0, plain(F32, [8, 6, 1, 1])),
                 (0, plain(F32, [8, 7, 2, 1])), (1, plain(I32, other.1)), (1, plain(I16, other.1)),
                 (1, plain(F16, [6, 8, 1, 1])), (1, plain(F16, [6, 9, 1, 2]))][..], &cut(0), &cut(1)].concat()),
            ("copy::copy: ", |r, t| copy(r, t[0], t[0]), &[x], &[(0, plain(F32, [8, 0, 2, 1]))]),
            ("copy::cast: ", |r, t| cast(r, t[0], F32), &[x],
             &[&[(0, plain(I32, x.1)), (0, plain(I16, x.1)), (0, plain(F32, [8, 0, 2, 1]))][..], &cut(0)].concat()),
            ("copy::cast: ", |r, t| cont(r, t[0]), &[x],
             &[&[(0, plain(I32, x.1)), (0, plain(I16, x.1)), (0, plain(I32, [8, 6, 2, 2]))][..], &cut(0)].concat()),
            ("copy::widen: ", |r, t| widen(r, t[0]), &[half],
             &[(0, plain(I16, x.1)), (0, x), (0, (F16, x.1, Rows([20, 120, 240]))),
               (0, (F16, x.1, Steps([4, 16, 96])))]),
            ("copy::concat_rows: ", |r, t| concat_rows(r, t[0], t[1]), &[rows, plain(F32, [8, 3, 1, 1])],
             &[matrices(0), matrices(1)].concat()),
            ("elem::add: ", |r, t| add(r, t[0], t[1]), &[x, x], &[sames(0), sames(1)].concat()),
            ("elem::scale: ", |r, t| scale(r, t[0], 2.0), &[x],
             &[(0, plain(F16, x.1)), (0, plain(I32, x.1)), (0, wide), (0, loose)]),
            ("elem::swiglu: ", |r, t| swiglu(r, t[0], t[1], 1.0), &[x, x], &[sames(0), sames(1)].concat()),
            ("elem::swiglu: ", |r, t| swiglu(r, t[0], t[0], 1.0), &[plain(F16, x.1)],
             &[(0, plain(I32, x.1)), (0, plain(I16, x.1)), (0, (F16, x.1, Steps([4, 16, 96])))]),
            // 12 rows, 6 a mask's row
            ("elem::softmax_rows: ", |r, t| softmax_rows(r, t[0], t[1], 1.0, 6), &[x, mask],
             &[(0, plain(I32, x.1)), (0, wide), (0, loose), (0, plain(F32, [8, 7, 2, 1])),
               (0, plain(F32, [8, 9, 2, 1])), (0, plain(F32, [11, 6, 2, 1])), (1, plain(I32, mask.1)),
               (1, plain(F32, [7, 2, 1, 1])), (1, plain(F32, [10, 1, 1, 1])), (1, (F32, mask.1, Steps([8, 40, 80]))),
               (1, (F32, [10, 2, 1, 1], Rows([42, 84, 84]))), (1, (F32, [10, 1, 2, 2], Rows([40, 40, 120])))]),
            ("elem::softmax_rows: ", |r, t| softmax_rows(r, t[0], t[0], 1.0, 1), &[plain(F32, [4096, 1, 1, 1])],
             &[(0, plain(F32, [4097, 1, 1, 1]))]),
            ("elem::mmv: ", |r, t| mmv(r, t[0], t[1]), &[weight, column],
             &[(0, plain(I16, weight.1)), (0, plain(I32, weight.1)), (0, (F16, weight.1, Steps([4, 16, 80]))),
               (0, plain(F16, [10, 5, 2, 1])), (0, plain(F16, [6, 5, 2, 1])), (0, plain(F16, [8, 5, 1, 1])),
               (0, plain(F16, [8, 5, 2, 2])), (0, (F16, weight.1, Rows([18, 92, 184]))),
               (0, (F16, weight.1, Rows([16, 82, 164]))), (1, plain(I32, column.1)),
               (1, (F32, column.1, Steps([8, 32, 96]))), (1, plain(F32, [8, 3, 3, 1])),
               (1, plain(F32, [8, 3, 2, 2])), (1, plain(F32, [8, 9, 2, 1])),
               (1, plain(F32, [8, 0, 2, 1])), (1, (F32, column.1, Rows([36, 108, 216]))),
               (1, (F32, column.1, Rows([32, 98, 196])))]),
            // 7 columns of both
            ("elem::mmv: ", |r, t| mmv(r, t[0], t[0]), &[column],
             &[(0, (F32, [7, 3, 2, 1], Rows([32, 96, 192])))]),
            ("norm::rms_norm: ", |r, t| rms_norm(r, t[0], t[1], 1e-6), &[x, w],
             &[&[(0, plain(I32, x.1)), (0, uneven), (0, odd), (0, loose)][..], &vectors(1)].concat()),
            ("norm::rms_norm_gate: ", |r, t| rms_norm_gate(r, t[0], t[1], t[2], 1e-6), &[x, w, x], &sames(2)),
            ("norm::rms_norm_pair: ", |r, t| rms_norm_pair(r, t[0], t[1], t[2], t[3], 1e-6), &[x, w, x, w],
             &[&[(0, plain(I32, x.1)), (0, uneven), (0, odd), (0, loose), (2, plain(I32, x.1)), (2, uneven), (2, odd),
                 (2, loose), (2, plain(F32, [8, 11, 1, 1])), (2, plain(F32, [6, 12, 1, 1])),
                 (2, plain(F32, [6, 8, 2, 1]))][..], &vectors(1), &vectors(3)].concat()),
            ("norm::l2_norm: ", |r, t| l2_norm(r, t[0], 1e-6), &[x],
             &[(0, plain(I32, x.1)), (0, odd), (0, (F32, x.1, Rows([40, 242, 484]))), (0, loose),
               (0, plain(F32, [1024, 1, 1, 1]))]),
            ("norm::layer_norm: ", |r, t| layer_norm(r, t[0], t[1], t[2], 1e-6), &[x, w, w],
             &[&[(0, plain(I32, x.1)), (0, odd), (0, (F32, x.1, Rows([40, 242, 484]))), (0, loose)][..],
               &vectors(1), &vectors(2)].concat()),
            ("norm::layer_norm: ", |r, t| layer_norm(r, t[0], t[0], t[0], 1e-6), &[plain(F32, [1023, 1, 1, 1])],
             &[(0, plain(F32, [1024, 1, 1, 1]))]),
            ("norm::l2_norm_add_eps: ", |r, t| l2_norm_add_eps(r, t[0], 1e-6), &[x],
             &[(0, plain(I32, x.1)), (0, odd), (0, (F32, x.1, Rows([40, 242, 484]))), (0, loose),
               (0, plain(F32, [1024, 1, 1, 1]))]),
            // 12 rows of 8 heads, x's, then b's, the last of them within one another
            ("kda::gdn_gate: ", |r, t| gdn_gate(r, t[0], t[1], t[2], t[3], 4), &[x, w, w, x],
             &[&[0, 3].map(|k| [(k, plain(I32, x.1)), (k, uneven), (k, odd), (k, loose),
                                (k, plain(F32, [8, 11, 1, 1])), (k, plain(F32, [7, 6, 2, 1])),
                                (k, plain(F32, [9, 6, 2, 1])), (k, (F32, x.1, Rows([28, 168, 336])))]).concat()[..],
               &vectors(1), &vectors(2)].concat()),
            ("kda::gdn_gate: ", |r, t| gdn_gate(r, t[0], t[1], t[1], t[0], 4), &[x, w],
             &[(0, plain(F32, [8, 0, 1, 1])), (0, plain(F32, [0, 6, 2, 1]))]),
            ("residual::spread: ", |r, t| spread(r, t[0]).map(|y| y.tensor()), &[x],
             &[(0, plain(I32, x.1)), (0, plain(F16, x.1)), (0, uneven), (0, odd), (0, loose),
               (0, plain(F32, [8, 0, 2, 1])), (0, plain(F32, [0, 6, 2, 1]))]),
            ("residual::stream_rows: ", |r, t| stream_rows(r, t[0]).map(|y| y.tensor()), &[site[0]],
             &[(0, plain(I32, site[0].1)), (0, plain(F16, site[0].1)), (0, plain(F32, [16, 3, 6, 1])),
               (0, plain(F32, [16, 5, 6, 1])), (0, plain(F32, [16, 4, 6, 2])), (0, plain(F32, [16, 4, 0, 1])),
               (0, plain(F32, [0, 4, 6, 1])), (0, plain(F32, [64, 6, 1, 1])),
               (0, (F32, site[0].1, Rows([66, 264, 1584]))), (0, (F32, site[0].1, Rows([64, 258, 1548]))),
               (0, (F32, site[0].1, Steps([6, 96, 384])))]),
            ("residual::Branches: ", residual, &site,
             &[(0, plain(I32, site[0].1)), (0, plain(F16, site[0].1)), (0, plain(F32, [16, 3, 6, 1])),
               (0, plain(F32, [16, 5, 6, 1])), (0, plain(F32, [16, 4, 6, 2])), (0, plain(F32, [16, 4, 0, 1])),
               (0, plain(F32, [0, 4, 6, 1])), (0, plain(F32, [64, 6, 1, 1])),
               (0, (F32, site[0].1, Rows([68, 272, 1632]))), (0, (F32, site[0].1, Rows([64, 260, 1560]))),
               (0, (F32, site[0].1, Steps([8, 128, 512])))]),
            ("residual::Mixer: ", residual, &site,
             &[(1, plain(F32, site[1].1)), (1, plain(I16, site[1].1)), (1, plain(F16, [63, 1, 1, 1])),
               (1, plain(F16, [65, 1, 1, 1])), (1, plain(F16, [128, 1, 1, 1])), (1, plain(F16, [16, 4, 1, 1])),
               (1, (F16, site[1].1, Steps([4, 256, 256]))), (2, plain(F32, site[2].1)), (2, plain(I16, site[2].1)),
               (2, plain(F16, [64, 31, 1, 1])), (2, plain(F16, [64, 48, 1, 1])), (2, plain(F16, [64, 32, 2, 1])),
               (2, plain(F16, [128, 32, 1, 1])), (2, plain(F16, [32, 64, 1, 1])),
               (2, (F16, site[2].1, Rows([130, 4160, 4160]))), (3, plain(F32, site[3].1)), (3, plain(I16, site[3].1)),
               (3, plain(F16, [32, 63, 1, 1])), (3, plain(F16, [16, 64, 1, 1])), (3, plain(F16, [64, 32, 1, 1])),
               (3, plain(F16, [32, 64, 1, 2])), (3, (F16, site[3].1, Rows([66, 4224, 4224])))]),
            ("residual::GatedResidual: ", residual, &site,
             &[(4, plain(F32, site[4].1)), (4, plain(I16, site[4].1)), (4, plain(F16, [64, 3, 1, 1])),
               (4, plain(F16, [64, 5, 1, 1])), (4, plain(F16, [128, 4, 1, 1])), (4, plain(F16, [4, 64, 1, 1])),
               (4, plain(F16, [64, 4, 2, 1])), (4, (F16, site[4].1, Rows([130, 520, 520])))]),
            // a stream of another d, whole
            ("residual::gated_residual_read: ", residual, &site,
             &[(0, plain(F32, [32, 4, 6, 1])), (0, plain(F32, [8, 4, 6, 1]))]),
            ("residual::gated_residual_read_blas: ", by_library, &site,
             &[(0, plain(F32, [32, 4, 6, 1])), (0, plain(F32, [8, 4, 6, 1]))]),
            ("residual::gated_residual_write: ", residual, &site,
             &[(5, plain(F16, site[5].1)), (5, plain(I32, site[5].1)), (5, plain(F32, [16, 5, 1, 1])),
               (5, plain(F32, [16, 7, 1, 1])), (5, plain(F32, [17, 6, 1, 1])), (5, plain(F32, [32, 3, 1, 1])),
               (5, plain(F32, [8, 12, 1, 1])), (5, (F32, site[5].1, Rows([68, 408, 408]))),
               (5, (F32, site[5].1, Steps([8, 128, 768])))]),
            ("ngram::NgramEmbedding: ", embedded, &ngrams,
             &[near(4, ngrams[4], F16), near(5, ngrams[5], F16), near(6, ngrams[6], F16), near(7, ngrams[7], F32)]
                 .concat()),
            ("ngram::ngram_embedding: ", embedded, &ngrams, &[products(F16), near(3, ngrams[3], F16)].concat()),
            ("ngram::ngram_keep: ", embedded, &ngrams, &near(8, ngrams[8], F16)),
            ("ngram::ngram_embedding_lanes: ", in_lanes, &ngrams, &[products(I32), many(9, F16)].concat()),
            ("ngram::ngram_put: ", put, &ngrams,
             &[many(9, F16), many(10, F16),
               // a descriptor of more dims has the same entries first
               near(11, ngrams[11], F32).into_iter().filter(|t| t.1.1[2] * t.1.1[3] == 1).collect()].concat()),
            ("sparse::NormRope: ", rope, &turned,
             &[(1, plain(F16, w.1)), (1, plain(I32, w.1)), (1, plain(F32, [7, 1, 1, 1])), (1, plain(F32, [0, 1, 1, 1])),
               (1, plain(F32, [8, 2, 1, 1])), (1, apart), (2, plain(F16, [4, 1, 1, 1])), (2, plain(I32, [4, 1, 1, 1])),
               (2, plain(F32, [5, 1, 1, 1])), (2, plain(F32, [0, 1, 1, 1])), (2, plain(F32, [4, 2, 1, 1])),
               (2, (F32, [4, 1, 1, 1], Steps([8, 32, 32])))]),
            ("sparse::rms_norm_rope: ", rope, &turned,
             &[(0, plain(F16, turned[0].1)), (0, plain(I32, turned[0].1)), (0, plain(F32, [7, 3, 6, 1])),
               (0, plain(F32, [9, 3, 6, 1])), (0, plain(F32, [8, 3, 5, 1])), (0, plain(F32, [8, 3, 7, 1])),
               (0, plain(F32, [8, 0, 6, 1])), (0, plain(F32, [8, 3, 0, 1])), (0, plain(F32, [8, 3, 6, 2])),
               (0, (F32, turned[0].1, Rows([34, 102, 612]))), (0, (F32, turned[0].1, Rows([32, 98, 588]))),
               (0, (F32, turned[0].1, Steps([8, 64, 192]))), (1, plain(F32, [9, 1, 1, 1])),
               (3, plain(F16, [6, 1, 1, 1])), (3, plain(I32, [6, 1, 1, 1])), (3, plain(F32, [5, 1, 1, 1])),
               (3, plain(F32, [7, 1, 1, 1])), (3, (F32, [6, 1, 1, 1], Steps([8, 48, 48])))]),
            ("sparse::rms_norm_rope: ", |r, t| rms_norm_rope(r, t[0], &NormRope::new(r, t[1], t[2], 1e-6)?, t[3]),
             &[plain(F32, [8, 1, 1, 1]), w, plain(F32, [1, 1, 1, 1]), plain(F32, [1, 1, 1, 1])],
             &[(0, plain(F32, [8, 1, 0, 1])), (3, plain(F32, [0, 1, 1, 1]))]),
            ("sparse::rows_mean: ", |r, t| unsafe { rows_mean(r, t[0], t[1]) },
             &[plain(F16, [8, 9, 1, 1]), plain(I32, [4, 5, 1, 1])],
             &[(0, plain(F32, [8, 9, 1, 1])), (0, plain(I16, [8, 9, 1, 1])), (0, plain(F16, [0, 9, 1, 1])),
               (0, plain(F16, [8, 0, 1, 1])), (0, plain(F16, [8, 9, 2, 1])), (0, plain(F16, [8, 9, 1, 2])),
               (0, (F16, [8, 9, 1, 1], Rows([17, 153, 153]))), (0, (F16, [8, 9, 1, 1], Rows([14, 126, 126]))),
               (0, (F16, [8, 9, 1, 1], Steps([4, 32, 288]))), (1, plain(F32, [4, 5, 1, 1])),
               (1, plain(I16, [4, 5, 1, 1])), (1, plain(I32, [3, 5, 1, 1])), (1, plain(I32, [4, 0, 1, 1])),
               (1, (I32, [4, 5, 1, 1], Rows([20, 100, 100])))]),
            ("sparse::block_choice: ", attention, &sparse,
             &[others(0, F16), others(1, F32), others(2, I32), others(3, F32)].concat().into_iter()
                 // a cache of other rows, and a pos or a pbase of other dims, are as good
                 .filter(|&(k, (ty, ne, how))| !(k == 1 && ty == F16 && matches!(how, Packed) && ne[0] == 128
                                                 && ne[1] >= 40 && ne[2] * ne[3] == 1)).collect::<Vec<_>>()),
            ("sparse::chosen_cells: ", attention, &sparse,
             &[others(4, F32), others(5, I32), others(6, I32), others(7, F32), others(8, I32),
               vec![(4, plain(I32, [4, 39, 1, 1])), (4, plain(I32, [2, 79, 1, 1]))]].concat()),
            ("sparse::sparse_attn_kv: ", attention, &sparse, &not_attended),
            ("sparse::sparse_attn_kv_split: ", attention_split, &sparse, &not_attended),
            ("dsa::sparse_attn_split: ", |r, t| unsafe { sparse_attn_split(r, t[0], t[1], t[2], t[3], 0.5, 0) }, &split,
             &[near(0, split[0], F16), near(1, split[1], F32), near(2, split[2], F32), near(3, split[3], I32),
               vec![(1, plain(F16, [512, 0, 1, 1])), (2, plain(I32, [0, 5, 1, 1])), (2, plain(I32, [29, 5, 1, 1])),
                    (3, plain(F32, [31, 5, 1, 1]))]].concat().into_iter()
                 // a cache of other rows is as good
                 .filter(|&(k, (ty, ne, how))| !(k == 1 && ty == F16 && matches!(how, Packed) && ne[0] == 512
                                                 && ne[1] > 0 && ne[2] * ne[3] == 1)).collect::<Vec<_>>()),
            ("moe::softmax_router: ", |r, t| softmax_router(r, t[0], 4).map(|routing| routing.ids()), &[routed[0]],
             &[(0, plain(F16, routed[0].1)), (0, plain(I32, routed[0].1)), (0, plain(F32, [255, 5, 1, 1])),
               (0, plain(F32, [257, 5, 1, 1])), (0, plain(F32, [256, 0, 1, 1])), (0, plain(F32, [256, 5, 2, 1])),
               (0, plain(F32, [256, 5, 1, 2])), (0, (F32, routed[0].1, Rows([1030, 5150, 5150]))),
               (0, (F32, routed[0].1, Steps([8, 2048, 10240])))]),
            ("moe::moe_combine_gated: ", mixture, &routed,
             &[(1, plain(F16, routed[1].1)), (1, plain(I32, routed[1].1)), (1, plain(F32, [15, 4, 5, 1])),
               (1, plain(F32, [16, 3, 5, 1])), (1, plain(F32, [16, 5, 5, 1])), (1, plain(F32, [16, 4, 4, 1])),
               (1, plain(F32, [16, 4, 6, 1])), (1, plain(F32, [16, 4, 5, 2])), (1, plain(F32, [0, 4, 5, 1])),
               (1, (F32, routed[1].1, Rows([68, 272, 1360]))), (1, (F32, routed[1].1, Steps([8, 128, 512]))),
               (2, plain(F16, routed[2].1)), (2, plain(I32, routed[2].1)), (2, plain(F32, [15, 5, 1, 1])),
               (2, plain(F32, [16, 4, 1, 1])), (2, plain(F32, [16, 6, 1, 1])), (2, plain(F32, [16, 5, 2, 1])),
               (2, plain(F32, [16, 5, 1, 2])), (2, (F32, routed[2].1, Rows([68, 340, 340]))),
               (2, (F32, routed[2].1, Steps([8, 128, 640]))), (3, plain(F16, [1, 5, 1, 1])),
               (3, plain(I32, [1, 5, 1, 1])), (3, plain(F32, [1, 4, 1, 1])), (3, plain(F32, [1, 6, 1, 1])),
               (3, plain(F32, [5, 1, 1, 1])), (3, plain(F32, [2, 5, 1, 1])), (3, plain(F32, [1, 5, 2, 1])),
               (3, plain(F32, [1, 5, 1, 2])), (3, (F32, [1, 5, 1, 1], Rows([1030, 5150, 5150])))]),
        ];
        let tensor = |r: &Rec, (ty, ne, how): Tensor| match how {
            Packed => r.leaf(ty, &ne),
            Rows(nb) => r.view_4d(r.leaf(ty, &[1 << 20]).expect("a root"), ne, nb, 8),
            // the strides of dims 0 to 2, a view's dims 1 to 3 moved there
            Steps(nb) => {
                let v = r.view_4d(r.leaf(ty, &[1 << 20]).expect("a root"), [1, ne[0], ne[1], ne[2]], nb, 8)?;
                r.permute(v, [3, 0, 1, 2])
            }
        };
        for (what, call, good, bads) in tables {
            let made = |bad: Option<(usize, Tensor)>| {
                let r = Rec::new();
                let of = |(k, &t): (usize, &Tensor)| tensor(&r, bad.filter(|b| b.0 == k).map_or(t, |b| b.1));
                call(&r, &good.iter().enumerate().map(|t| of(t).expect("a tensor")).collect::<Vec<_>>())
            };
            assert!(made(None).is_ok(), "{what}as it should be: {:?}", made(None));
            for &(k, (ty, ne, how)) in bads {
                let got = made(Some((k, (ty, ne, how))));
                let at = || format!("{what}tensor {k} {ty:?} {ne:?} {how:?}: {got:?}");
                assert!(got.as_ref().is_err_and(|e| e.starts_with(what)), "{}", at());
            }
        }
        // caches that fit one another and not the attention
        for (what, call) in [("sparse::sparse_attn_kv: ", attention),
                             ("sparse::sparse_attn_kv_split: ", attention_split)] {
            for (ne, builds) in [([512, 70, 1, 1], true), ([511, 70, 1, 1], false), ([512, 0, 1, 1], false),
                                 ([512, 35, 2, 1], false)] {
                let r = Rec::new();
                let of = sparse.iter().enumerate().map(|(k, &t)| tensor(&r, if k < 11 { t } else { plain(F16, ne) }));
                let made = call(&r, &of.map(|t| t.expect("a tensor")).collect::<Vec<_>>());
                assert!(if builds { made.is_ok() } else { made.is_err_and(|e| e.starts_with(what)) }, "{what}{ne:?}");
            }
        }
        // a weight of no elements whose other dims' product is past an i64: an Err, and no overflow
        let r = Rec::new();
        let most = (1 << 31) - 1;
        let none = r.permute(r.leaf(F32, &[0, most, most, most]).expect("a leaf"), [3, 1, 2, 0]).expect("a permute");
        let row = r.leaf(F32, &[8]).expect("a leaf");
        assert!(rms_norm(&r, row, none, 1e-6).is_err() && layer_norm(&r, row, none, none, 1e-6).is_err());
        assert!(rms_norm_pair(&r, row, none, row, none, 1e-6).is_err() && softmax_rows(&r, row, none, 1.0, 1).is_err());
        // and rows of as many dims
        let rows = r.permute(r.leaf(F32, &[8, 0, most, most]).expect("a leaf"), [0, 3, 1, 2]).expect("a permute");
        for (a, b) in [(rows, rows), (rows, row), (row, rows)] {
            assert_eq!(rms_norm_pair(&r, a, row, b, row, 1e-6).is_ok(), a == b, "none against none, or one");
        }
        let r = Rec::new();
        let [x, m] = [tensor(&r, x), tensor(&r, mask)].map(|t| t.expect("a tensor"));
        let w = tensor(&r, w).expect("a tensor");
        for (head_dim, builds) in [(1, true), (128, true), (0, false), (-1, false), (-2, false), (i64::MAX, false),
                                   (i64::MIN, false)] {
            assert_eq!(gdn_gate(&r, x, w, w, x, head_dim).is_ok(), builds, "heads of {head_dim}");
        }
        // a router's experts for each token, and an output of 2^32 floats and of a row less
        let leaf = |ne: &[i64]| r.leaf(F32, ne).expect("a leaf");
        for (used, builds) in [(1, true), (32, true), (0, false), (33, false), (-1, false), (i64::MIN, false)] {
            assert_eq!(softmax_router(&r, leaf(&[256, 3]), used).is_ok(), builds, "{used} experts for each token");
        }
        for (rows, builds) in [(4095, true), (4096, false)] {
            let routing = softmax_router(&r, leaf(&[256, rows]), 1).expect("a routing");
            let (d, s, gate) = (leaf(&[1 << 20, 1, rows]), leaf(&[1 << 20, rows]), leaf(&[1, rows]));
            assert_eq!(moe_combine_gated(&r, d, &routing, s, gate).is_ok(), builds, "{rows} rows of 2^20");
        }
        for (per_mask, builds) in [(6, true), (12, true), (4, false), (5, false), (0, false), (-6, false)] {
            assert_eq!(softmax_rows(&r, x, m, 1.0, per_mask).is_ok(), builds, "12 rows, {per_mask} a row of 2 masks");
        }
        // weights that fit one another, of a d or a rank that the kernels do not divide, or of none
        for (d, rank, builds) in [(8, 8, true), (24, 16, true), (48, 80, true), (12, 16, false), (17, 16, false),
                                  (16, 4, false), (16, 20, false), (0, 16, false), (16, 0, false)] {
            assert_eq!(mixer_of(&r, d, rank).is_ok(), builds, "a mixer of {d}, rank {rank}");
        }
        for (eps, builds) in [(1e-6, true), (0.0, false), (-1e-6, false), (f32::NAN, false), (f32::INFINITY, false)] {
            let t = |ne: &[i64]| r.leaf(F16, ne).expect("a leaf");
            assert_eq!(Mixer::new(&r, t(&[64]), t(&[64, 16]), t(&[16, 64]), eps).is_ok(), builds, "eps {eps}");
            let norm = || leaf(&[64]);
            let made = NgramEmbedding::new(&r, norm(), norm(), norm(), t(&[4, 64]), eps);
            assert_eq!(made.is_ok(), builds, "an n-gram embedding's eps {eps}");
        }
        for (d, builds) in [(8, true), (24, true), (12, false), (4, false), (17, false), (0, false)] {
            assert_eq!(ngram_of(&r, d).is_ok(), builds, "an n-gram embedding of {d}");
        }
        // the window after none of 6 tokens, after all of them, and after tokens that are not there
        let ngrams = ngrams.map(|t| tensor(&r, t).expect("a tensor"));
        let x = || Branches::new(&r, ngrams[0]).expect("a stream");
        let w = ngram_of(&r, 16).expect("weights");
        let (_, rows) = ngram_embedding(&r, x(), ngrams[1], ngrams[2], &w, ngrams[3]).expect("6 tokens");
        for (end, builds) in [(0, true), (1, true), (6, true), (7, false), (-1, false), (i64::MIN, false),
                              (i64::MAX, false)] {
            match ngram_keep(&r, &rows, ngrams[8], end) {
                Ok(_) => assert!(builds, "the window after {end} of 6 tokens"),
                Err(e) => assert!(!builds && e == format!("ngram::ngram_keep: after {end} of 6 tokens"), "{end}: {e}"),
            }
        }
        // a stream and a value of one d, with weights and a key of another
        for d in [8, 32] {
            let made = ngram_embedding(&r, Branches::new(&r, leaf(&[d, 4, 6])).expect("a stream"), ngrams[1],
                                       leaf(&[d, 6]), &w, ngrams[3]);
            assert!(made.is_err_and(|e| e.starts_with("ngram::ngram_embedding: a stream [16, 4, rows]")), "d {d}");
        }
        for (entries, builds) in [(1, true), (8, true), (0, false), (9, false)] {
            // SAFETY: nothing runs them
            let made = unsafe {
                [ngram_embedding_lanes(&r, x(), ngrams[1], ngrams[2], &w, ngrams[9], ngrams[11], entries).is_ok(),
                 ngram_put(&r, ngrams[9], ngrams[10], ngrams[11], entries, None).is_ok()]
            };
            assert_eq!(made, [builds; 2], "{entries} entries");
        }
        // the windows of no lanes
        let none = leaf(&[9, 24, 0]);
        // SAFETY: nothing runs them
        let made = unsafe {
            [ngram_embedding_lanes(&r, x(), ngrams[1], ngrams[2], &w, none, ngrams[11], 1).map(|_| ()),
             ngram_put(&r, none, ngrams[10], ngrams[11], 1, None).map(|_| ())]
        };
        for made in made {
            assert!(made.as_ref().is_err_and(|e| e.contains("windows F32 [9, 24, lanes]")), "{made:?}");
        }
    }

    /// A stream, its site and the weights are of the recording they were made in, as `checked` weights are: none goes
    /// into another recording, nor into the same Rec cleared
    #[test]
    fn a_stream_stays_in_its_recording() {
        let refused = |what: &str| format!("residual::{what}: weights, a Gu, a stream, a choice or a table of \
                                            another recording, or of this Rec before it was cleared");
        let (a, b) = (Rec::new(), Rec::new());
        let stream = |r: &Rec| Branches::new(r, r.leaf(F32, &[16, 4, 3]).expect("a leaf")).expect("a stream");
        let mixer = |r: &Rec| mixer_of(r, 16, 16).expect("a mixer");
        let w = |r: &Rec| residual_of(r, 16, 16).expect("weights");
        let out = |r: &Rec| r.leaf(F32, &[16, 3]).expect("a leaf");
        type Read = fn(&Rec, Branches, &GatedResidual) -> Result<(), String>;
        type Mix = fn(&Rec, Branches, &Mixer) -> Result<(), String>;
        let reads: [(&str, Read); 2] = [
            ("gated_residual_read", |r, x, w| gated_residual_read(r, x, w).map(|_| ())),
            ("gated_residual_read_blas", |r, x, w| gated_residual_read_blas(r, x, w).map(|_| ())),
        ];
        let mixes: [(&str, Mix); 2] = [
            ("gated_residual_mix", |r, x, w| gated_residual_mix(r, x, w).map(|_| ())),
            ("gated_residual_mix_blas", |r, x, w| gated_residual_mix_blas(r, x, w).map(|_| ())),
        ];
        let write = |r: &Rec, site, out| gated_residual_write(r, site, out).map(|_| ());
        let site = |r: &Rec| gated_residual_read(r, stream(r), &w(r)).expect("a read").1;
        assert_eq!(write(&a, site(&a), out(&a)), Ok(()));
        // each of the two of another recording, the other of this one
        for (what, read) in reads {
            assert_eq!(read(&a, stream(&a), &w(&a)), Ok(()));
            for (x, weights) in [(stream(&b), w(&a)), (stream(&a), w(&b))] {
                assert_eq!(read(&a, x, &weights), Err(refused(what)));
            }
        }
        for (what, mix) in mixes {
            assert_eq!(mix(&a, stream(&a), &mixer(&a)), Ok(()));
            for (x, weights) in [(stream(&b), mixer(&a)), (stream(&a), mixer(&b))] {
                assert_eq!(mix(&a, x, &weights), Err(refused(what)));
            }
        }
        assert_eq!(write(&a, site(&b), out(&a)), Err(refused("gated_residual_write")));
        let inject = a.leaf(F16, &[64, 4]).expect("a leaf");
        let made = GatedResidual::new(&a, mixer(&b), inject).map(|_| ());
        assert_eq!(made, Err(refused("GatedResidual")));
        // after a clear, with as many tensors at the same places as before it
        for (what, read) in reads {
            let (x, weights, before) = (stream(&a), w(&a), site(&a));
            a.clear();
            let (_, _, _) = (stream(&a), w(&a), site(&a));
            assert_eq!(read(&a, x, &w(&a)), Err(refused(what)));
            assert_eq!(read(&a, stream(&a), &weights), Err(refused(what)));
            assert_eq!(write(&a, before, out(&a)), Err(refused("gated_residual_write")));
        }
    }

    /// The n-gram embedding takes a stream and weights of its own recording alone, and `ngram_keep` rows of it
    #[test]
    fn an_ngram_embedding_stays_in_its_recording() {
        let refused = |what: &str| format!("ngram::{what}: weights, a Gu, a stream, a choice or a table of \
                                            another recording, or of this Rec before it was cleared");
        let leaf = |r: &Rec, ne: &[i64]| r.leaf(F32, ne).expect("a leaf");
        let stream = |r: &Rec| Branches::new(r, leaf(r, &[16, 4, 3])).expect("a stream");
        let w = |r: &Rec| ngram_of(r, 16).expect("weights");
        let text = |r: &Rec, x, w: &NgramEmbedding| {
            ngram_embedding(r, x, leaf(r, &[64, 3]), leaf(r, &[16, 3]), w, leaf(r, &[9, 24]))
        };
        let lanes = |r: &Rec, x, w: &NgramEmbedding| {
            let desc = r.leaf(I32, &[4, 8]).expect("a leaf");
            // SAFETY: nothing runs it
            unsafe { ngram_embedding_lanes(r, x, leaf(r, &[64, 3]), leaf(r, &[16, 3]), w, leaf(r, &[9, 24]), desc, 1) }
        };
        let both = |r: &Rec, [x, y]: [Branches; 2], w: &NgramEmbedding| {
            [text(r, x, w).map(|_| ()), lanes(r, y, w).map(|_| ())]
        };
        let streams = |r: &Rec| [stream(r), stream(r)];
        let refusals = || [refused("ngram_embedding"), refused("ngram_embedding_lanes")].map(Err);
        let keep = |r: &Rec, rows: &NgramRows| ngram_keep(r, rows, leaf(r, &[9, 24]), 3).map(|_| ());
        let rows = |r: &Rec| text(r, stream(r), &w(r)).expect("3 tokens").1;
        let (a, b) = (Rec::new(), Rec::new());
        assert_eq!((both(&a, streams(&a), &w(&a)), keep(&a, &rows(&a))), ([Ok(()), Ok(())], Ok(())));
        assert_eq!(both(&a, streams(&b), &w(&a)), refusals());
        assert_eq!(both(&a, streams(&a), &w(&b)), refusals());
        assert_eq!(keep(&a, &rows(&b)), Err(refused("ngram_keep")));
        // after a clear, with as many tensors at the same places as before it
        let (x, weights, before) = (streams(&a), w(&a), rows(&a));
        a.clear();
        let _ = (streams(&a), w(&a), rows(&a));
        assert_eq!(both(&a, x, &w(&a)), refusals());
        assert_eq!(both(&a, streams(&a), &weights), refusals());
        assert_eq!(keep(&a, &before), Err(refused("ngram_keep")));
    }

    /// The launchers of the gates and of the convolution at their sizes: a wave for each branch of a token, a block for
    /// each 256 values of one. They refuse a size of none, and the gates a width that is not whole chunks
    #[test]
    fn an_ngram_embedding_is_launched_by_its_tokens() {
        let (f, h) = (without_provenance_mut::<f32>(64), without_provenance_mut::<u16>(64));
        let text = |made: Result<Dispatch, String>| Step::Kernel(made.expect("a launch")).text();
        let gates = |d, nt| kernels::ngram_gates(f, f, f, [f, f], f, d, nt, [4 * d, d], 1e-6);
        let conv = |d, nt| kernels::ngram_conv(f, f, h, f, f, d, nt, [d + 8, 1, d + 8]);
        for (d, nt, groups) in [(8, 1, 1), (256, 3, 1), (264, 1, 2), (2048, 2048, 8)] {
            let (a, b) = (text(gates(d, nt)), text(conv(d, nt)));
            assert!(a.starts_with(&format!("ngram_gates grid 4x{nt}x1 block 32 lds 0 ")), "{a}");
            assert!(b.starts_with(&format!("ngram_conv grid {groups}x4x{nt} block 256 lds 0 ")), "{b}");
        }
        for (d, nt) in [(0, 1), (8, 0), (12, 1)] {
            assert!(gates(d, nt).is_err_and(|e| e.starts_with("ngram_gates: ")), "{d} {nt}");
        }
        for (d, nt) in [(0, 1), (8, 0)] {
            assert!(conv(d, nt).is_err_and(|e| e.starts_with("ngram_conv: ")), "{d} {nt}");
        }
    }

    /// The n-gram embedding of 11 tokens of a text, then the window they leave, in the place of the one they read: that
    /// read comes first. The window after the first 4 is the 9 rows that end with the 4th
    #[test]
    fn a_text_s_window_is_stored_after_it_is_read() {
        for end in [0, 4, 11] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (x, rows) = ngram_model(&mut b, 11).expect("11 tokens");
            let kept = ngram_keep(&b.r, &rows, b.labelled("window"), end).expect("a window");
            b.r.sink(x.tensor());
            b.r.sink(kept);
            let mut p = Planned::default();
            b.r.finish(None, &mut p).expect("a plan");
            passed_as_declared(&b.r, &p).expect("as declared");
            let ops = &p.tape().ops;
            let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
            assert_eq!(names, ["ngram_gates", "concat_rows", "ngram_conv", "copy"]);
            // the copy reads the rows that concat_rows made of the window and the gates' rows
            let of = |op: usize, k: usize| p.tape().tensors[ops[op].srcs[k] as usize];
            assert_eq!((of(3, 0).root, of(3, 0).offs), (ops[1].dst, 4 * 2056 * end as usize), "after {end}");
            assert_eq!((of(1, 0).root, ops[1].srcs[1], ops[2].srcs[1]), (of(3, 1).root, ops[0].dst, ops[1].dst));
        }
    }

    /// A text in two calls of one recording: the second reads the window that `ngram_keep` gives, so its read comes
    /// after the first call's store, which needs no sink then. A store without a reader and a sink is not in the plan
    #[test]
    fn a_text_s_next_tokens_read_the_stored_window() {
        for reads in [true, false] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (first, rows) = ngram_model(&mut b, 11).expect("11 tokens");
            let kept = ngram_keep(&b.r, &rows, b.labelled("window"), 11).expect("a window");
            b.r.sink(first.tensor());
            if reads {
                let w = ngram_of(&b.r, 2048).expect("weights");
                let leaf = |ne: &[i64]| b.r.leaf(F32, ne).expect("a leaf");
                let (x, key, value) = (leaf(&[2048, 4, 2]), leaf(&[8192, 2]), leaf(&[2048, 2]));
                let x = Branches::new(&b.r, x).expect("a stream");
                let (next, _) = ngram_embedding(&b.r, x, key, value, &w, kept).expect("2 tokens");
                b.r.sink(next.tensor());
            }
            let mut p = Planned::default();
            b.r.finish(None, &mut p).expect("a plan");
            passed_as_declared(&b.r, &p).expect("as declared");
            let names: Vec<&str> = p.tape().ops.iter().map(|op| op.lk.name()).collect();
            let call = ["ngram_gates", "concat_rows", "ngram_conv"];
            if !reads { assert_eq!(names, call); continue; }
            assert_eq!(names.len(), 2 * call.len() + 1, "{names:?}");
            let store = names.iter().position(|&name| name == "copy").expect("a store");
            let read = names.iter().rposition(|&name| name == "concat_rows").expect("a read");
            assert!(store < read, "{names:?}");
        }
    }

    /// A round of lanes: 5 rows of them, whose windows come from `kda_win` and go back by `kda_put`, after they are
    /// read. Then a plan that takes the lanes back to fewer of their rows, from the windows of the round
    #[test]
    fn the_lanes_windows_are_stored_after_they_are_read() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let (x, w) = ngram(&mut b, 2048, 5, 1e-6).expect("a stream");
        let (key, value) = (b.t("key", F32, &[8192, 5]), b.t("value", F32, &[2048, 5]));
        let (windows, desc) = (b.t("windows", F32, &[9, 2056, 3]), b.t("desc", I32, &[4, 8]));
        // SAFETY: nothing runs them
        let (x, win) = unsafe { ngram_embedding_lanes(&b.r, x, key, value, &w, windows, desc, 2) }.expect("5 rows");
        let put = unsafe { ngram_put(&b.r, windows, win, desc, 2, None) }.expect("a put");
        b.r.sink(x.tensor());
        b.r.sink(put);
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        passed_as_declared(&b.r, &p).expect("as declared");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        assert_eq!(names, ["ngram_gates", "kda_win", "ngram_conv", "kda_put"]);
        let (gates, gathered, conv, put) = (&ops[0], &ops[1], &ops[2], &ops[3]);
        assert_eq!((gathered.srcs[0], conv.srcs[1], put.srcs[3]), (gates.dst, gathered.dst, gathered.dst));
        assert_eq!((put.srcs[0], put.srcs[4]), (gathered.srcs[1], gathered.srcs[2]), "the windows, the descriptor");

        let (r, from) = (Rec::new(), PlanId::next());
        let ext = |at: usize, ty: Ty, ne: &[i64]| {
            let place = DevPtr(NonZeroU64::new(at as u64).expect("a place"));
            Ext::fixture(ExtKey(at), Desc::new(ty, ne), place, Name::new(""))
        };
        let (windows, desc) = (r.external(&ext(1 << 40, F32, &[9, 2056, 3])), r.external(&ext(1 << 41, I32, &[4, 8])));
        let win = r.import(&Import { from, key: ExtKey(1), d: Desc::new(F32, &[10, 2056, 5]), offs: 1 << 28,
                                     name: Name::new("") });
        // SAFETY: as above
        let put = unsafe { ngram_put(&r, windows, win, desc, 2, Some(&ext(1 << 42, F32, &[1]))) }.expect("a put");
        let mut p = Planned::default();
        r.finish_ordered(&[put], from, &mut p).expect("an ordered plan");
        let held = passed_as_declared(&r, &p).and_then(|_| digests(&r, "", &mut p, 0, Some(1 << 44)));
        held.unwrap_or_else(|e| panic!("{e}"));
        for at in [1 << 45, 1 << 44] {
            p.resolve(0, Some(at)).expect("linked");
            // SAFETY: tapped runs nothing
            let (ran, steps) = tapped(|| unsafe { p.tape().run(null_mut()) });
            let [Step::Kernel(put)] = &steps[..] else { panic!("{} steps", steps.len()) };
            let to: Vec<usize> = put.pointers().map(|(_, to)| to).collect();
            let win = at + (1 << 28);
            assert_eq!((ran, to), (Ok(()), vec![1 << 40, win, win, win, 1 << 41]), "a producer at {at:#x}");
        }
    }

    /// Qwen4's stream from the embedding to the output head, over two blocks and 9 tokens: each read is of what the
    /// write before it left, a write goes into the stream its block read, at the scales of that read, and adds that
    /// block's output, and the last mixer, which has no `inject`, reads the last write's
    #[test]
    fn a_stream_goes_from_block_to_block() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let embedding = b.t("embedding", F32, &[2048, 9]);
        let mut x = spread(&b.r, embedding).expect("a stream");
        for _ in 0..2 {
            let w = residual_of(&b.r, 2048, 256).expect("weights");
            let (input, site) = gated_residual_read(&b.r, x, &w).expect("a read");
            let out = scale(&b.r, input, 0.5).expect("a block");
            x = gated_residual_write(&b.r, site, out).expect("a write");
        }
        let y = gated_residual_mix(&b.r, x, &mixer_of(&b.r, 2048, 256).expect("weights")).expect("a vector a token");
        b.r.sink(y);
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        let block = ["gated_residual_down", "gated_residual_up", "scale", "gated_residual_write"];
        let want = [&["spread"][..], &block, &block, &block[..2]].concat();
        assert_eq!(names, want);
        // each op's sources that a launch made, by the launch
        let maker = |j: u32| ops.iter().position(|op| op.dst == j);
        let made: Vec<Vec<usize>> = ops.iter().map(|op| op.srcs.iter().filter_map(|&j| maker(j)).collect()).collect();
        let want: [&[usize]; 11] =
            [&[], &[0], &[0, 1], &[2], &[0, 1, 3], &[4], &[4, 5], &[6], &[4, 5, 7], &[8], &[8, 9]];
        assert_eq!(made, want);
        let lines: Vec<String> = (0..ops.len()).flat_map(|op| p.tape().step_lines(op)).collect();
        assert_eq!(lines.len(), 11);
        for (i, fields) in [(0, "8x4x9 n0=0x800 n1=0x4 s0=0x1 s1=0x0 s2=0x800"), (1, "65x2x1 rank=0x100 nt=0x9"),
                            (2, "32x2x1 rank=0x100 nt=0x9 row=0x108"), (4, "8x4x9 d=0x800 row=0x108"),
                            (9, "64x2x1 inject=0x0"), (10, "32x2x1 row=0x104")] {
            let words: Vec<&str> = lines[i].split(' ').collect();
            assert!(fields.split(' ').all(|f| words.contains(&f)), "{fields}: {}", lines[i]);
        }
    }

    /// The last of 9 tokens alone goes from a block to the output head: its copy is made of what the block's write
    /// left, from the last token's place, and the mixer reads the copy
    #[test]
    fn the_last_token_goes_to_the_head() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let embedding = b.t("embedding", F32, &[2048, 9]);
        let x = spread(&b.r, embedding).expect("a stream");
        let w = residual_of(&b.r, 2048, 256).expect("weights");
        let (input, site) = gated_residual_read(&b.r, x, &w).expect("a read");
        let x = gated_residual_write(&b.r, site, input).expect("a write").tensor();
        let last = b.r.view_3d(x, [2048, 4, 1], 8192, 32768, 8 * 32768).expect("a view");
        let last = stream_rows(&b.r, last).expect("a stream");
        assert_eq!(b.r.d(last.tensor()), Desc::new(F32, &[2048, 4, 1]));
        b.r.sink(gated_residual_mix(&b.r, last, &mixer_of(&b.r, 2048, 256).expect("weights")).expect("a vector"));
        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        let read = ["gated_residual_down", "gated_residual_up"];
        assert_eq!(names, [&["spread"][..], &read, &["gated_residual_write", "cont"], &read].concat());
        assert!(ops[5].srcs[0] == ops[4].dst && ops[6].srcs[0] == ops[4].dst, "the mixer reads the copy");
        let source = p.tape().tensors[ops[4].srcs[0] as usize];
        assert_eq!((source.root, source.offs), (ops[3].dst, 8 * 32768), "the last token of what the write left");
    }

    /// The same stream over a block and 9 tokens where a library makes the products: the roots are made first and go to
    /// the norm, the gates and the write, `down` takes the norm and `up` what `low` made of it, and the last mixer's
    /// launch of the roots reads `down` in the place of an `inject`
    #[test]
    fn a_library_s_products_take_what_the_kernels_make() {
        let r = Rec::new();
        let x = spread(&r, r.leaf(F32, &[2048, 9]).expect("an embedding")).expect("a stream");
        let (input, site) =
            gated_residual_read_blas(&r, x, &residual_of(&r, 2048, 256).expect("weights")).expect("a read");
        let x = gated_residual_write(&r, site, scale(&r, input, 0.5).expect("a block")).expect("a write");
        let w = mixer_of(&r, 2048, 256).expect("weights");
        r.sink(gated_residual_mix_blas(&r, x, &w).expect("a vector a token"));
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan");
        let ops = &p.tape().ops;
        let names: Vec<&str> = ops.iter().map(|op| op.lk.name()).collect();
        let read = ["gated_residual_scales", "gated_residual_wide", "dense_gemm", "gated_residual_low", "dense_gemm",
                    "gated_residual_gates"];
        assert_eq!(names, [&["spread"][..], &read, &["scale", "gated_residual_write"], &read].concat());
        let maker = |j: u32| ops.iter().position(|op| op.dst == j);
        let made: Vec<Vec<usize>> = ops.iter().map(|op| op.srcs.iter().filter_map(|&j| maker(j)).collect()).collect();
        let want: [&[usize]; 15] = [&[], &[0], &[0, 1], &[2], &[3], &[4], &[0, 5, 1], &[6], &[0, 1, 7], &[8], &[8, 9],
                                    &[10], &[11], &[12], &[8, 13, 9]];
        assert_eq!(made, want);
        // the matrices of the two reads: the products', and the third source of the roots' launch
        let same = |a: usize, k: usize, b: usize, l: usize| ops[a].srcs[k] == ops[b].srcs[l];
        assert!(!same(1, 2, 3, 0) && same(9, 2, 11, 0) && !same(3, 0, 11, 0), "inject, then down");
        assert!(same(1, 1, 2, 1) && same(1, 1, 6, 1) && same(9, 1, 10, 1) && same(9, 1, 14, 1), "one norm a read");
    }

    /// Qwen4's Gated DeltaNet layer goes through the builders that KDA has, but for its norm and its gates: 16 key
    /// heads for 32 value heads, each key head twice by a stride of 0. The prefill's scan reads q and k side by side,
    /// the lanes' scan wants each contiguous, so they are two norms there. A chunk of 12 rows, then 3 rows of two lanes
    #[test]
    fn a_gated_delta_net_layer_goes_through_the_builders() {
        const HEAD: usize = 128 * 4;
        const ROW: usize = 64 * HEAD;
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let (w, norm) = (b.t("w", F32, &[4, 8192]), b.t("norm", F32, &[128]));
        let (dt_bias, a) = (b.t("dt_bias", F32, &[32]), b.t("a", F32, &[32]));
        // the gates of `rows` rows, and beta
        let gates = |b: &mut Tensors, rows: i64| {
            let ab = b.t("ab", F32, &[64, rows]);
            let (x, beta) = (b.rows("a x", ab, &[32, rows], 256, 0), b.rows("b x", ab, &[32, rows], 256, 128));
            let y = gdn_gate(&b.r, x, dt_bias, a, beta, 128).expect("the gates");
            let at = 4 * 128 * 32 * rows as usize;
            (b.rows("g", y, &[128, 32, rows], HEAD, 0), b.rows("beta", y, &[1, 32, rows], 4, at))
        };
        // the scores' norm and output gate
        let out = |b: &mut Tensors, scores: Tn, rows: i64| {
            let (scores, z) = (b.rows("scores", scores, &[128, 32, rows], HEAD, 0), b.t("z", F32, &[128, 32, rows]));
            rms_norm_gate(&b.r, scores, norm, z, 1e-6).expect("the output")
        };
        let (qkv, window) = (b.t("qkv", F16, &[8192, 12]), b.t("window", F32, &[3, 8192]));
        // SAFETY: nothing runs it
        let conv = unsafe { kda_conv(&b.r, qkv, window, w) }.expect("the convolution");
        let qk = b.r.view_4d(conv, [128, 2, 32, 12], [0, HEAD, ROW], 0).expect("a view");
        let qk = l2_norm_add_eps(&b.r, qk, 1e-6).expect("the norms");
        let half = |b: &mut Tensors, of: Tn, offs: usize| {
            let t = b.r.view_4d(of, [128, 32, 12, 1], [HEAD, ROW, 12 * ROW], offs).expect("a view");
            b.label("half", t)
        };
        let (q, k, v) = (half(&mut b, qk, 0), half(&mut b, qk, ROW / 2), half(&mut b, conv, ROW / 2));
        let ((g, beta), state) = (gates(&mut b, 12), b.t("state", F32, &[128, 128, 32]));
        // SAFETY: nothing runs it
        let scores = unsafe { gdn_scan(&b.r, q, k, v, g, beta, state, 1) }.expect("the scan");
        let y = out(&mut b, scores, 12);
        b.r.sink(y);

        let (qkv, windows) = (b.t("rows", F32, &[8192, 3]), b.t("windows", F32, &[3, 8192, 2]));
        let (states, planes) = (b.t("states", F32, &[128, 128, 32, 2]), b.t("planes", F32, &[128, 128, 32, 2]));
        let desc = b.t("desc", I32, &[4, 8]);
        // SAFETY: nothing runs it
        let conv = unsafe { kda_win(&b.r, qkv, windows, desc, 2).and_then(|win| kda_conv_win(&b.r, win, w)) };
        let conv = conv.expect("the convolution");
        let mut unit = |offs: usize| {
            let x = b.r.view_4d(conv, [128, 2, 16, 3], [0, HEAD, ROW], offs).expect("a view");
            let y = l2_norm_add_eps(&b.r, x, 1e-6).expect("a norm");
            b.rows("unit", y, &[128, 32, 3], HEAD, 0)
        };
        let (q, k) = (unit(0), unit(ROW / 4));
        let v = b.r.view_4d(conv, [128, 32, 3, 1], [HEAD, ROW, 3 * ROW], ROW / 2).expect("a view");
        let (g, beta) = gates(&mut b, 3);
        // SAFETY: nothing runs it
        let scores = unsafe { kda_scan(&b.r, q, k, v, g, beta, states, planes, desc, 2, 0, 0) }.expect("the scan");
        let y = out(&mut b, scores, 3);
        b.r.sink(y);

        let mut p = Planned::default();
        b.r.finish(None, &mut p).expect("a plan");
        let lines: Vec<String> = (0..p.tape().ops.len()).flat_map(|op| p.tape().step_lines(op)).collect();
        let want = [
            ("kda_conv_f16", "ch=0x2000"),
            ("l2_norm_add_eps", "2x32x12 ncols=0x80 nrows=0x2 nchannels=0x20 s_row=0x0 s_channel=0x80 s_sample=0x2000"),
            ("gdn_gate", "heads=0x20 rows=0xc head_dim=0x80 x_stride=0x40 b_stride=0x40"),
            ("gdn_scan", "heads=0x20 rows=0xc sq1=0x80 sq2=0x2000 sv1=0x80 sv2=0x2000 sb1=0x1 sb2=0x20"),
            ("rms_norm_gate_256", "384x1x1 ncols=0x80 stride=0x80"),
            ("kda_win", "rows=0x3 chans=0x2000 d_conv=0x4 entries=0x2"),
            ("kda_conv_win", "ch=0x2000"),
            ("l2_norm_add_eps", "2x16x3 ncols=0x80 nrows=0x2 nchannels=0x10 s_row=0x0 s_channel=0x80 s_sample=0x2000"),
            ("l2_norm_add_eps", "2x16x3 ncols=0x80 nrows=0x2 nchannels=0x10 s_row=0x0 s_channel=0x80 s_sample=0x2000"),
            ("gdn_gate", "heads=0x20 rows=0x3 head_dim=0x80 x_stride=0x40 b_stride=0x40"),
            ("kda_scan", "n_head=0x20 lane_stride=0x80000 v_stride=0x2000"),
            ("rms_norm_gate_256", "96x1x1 ncols=0x80 stride=0x80"),
        ];
        assert_eq!(lines.len(), want.len(), "{lines:#?}");
        for (line, (name, fields)) in lines.iter().zip(want) {
            let words: Vec<&str> = line.split(' ').collect();
            assert!(words[0] == name && fields.split(' ').all(|f| words.contains(&f)), "{name} {fields}: {line}");
        }
    }

    /// What three builders took and could not launch, or launched wrong: kda_scan without a head, whose state has no
    /// size (a panic), kda_put on a state of 2^32 + 3 floats as one of 3, and indexer_pool over rows an odd number of
    /// bytes apart, which its kernel takes in halves
    #[test]
    fn kda_and_the_indexer_refuse_sizes_that_do_not_divide() {
        let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
        let desc = b.t("desc", I32, &[4, 8]);
        // three heads' state is not whole states of two heads
        for (heads, builds) in [(2, true), (3, false), (0, false), (1 << 50, false)] {
            let rows = if heads > 3 { 0 } else { 3 };
            let [q, k, v, g] = ["q", "k", "v", "g"].map(|l| b.t(l, F32, &[128, heads, rows]));
            let (beta, state) = (b.t("beta", F32, &[1, heads, rows]), b.t("state", F32, &[128, 128, 2]));
            // SAFETY: nothing runs it
            let made = unsafe { kda_scan(&b.r, q, k, v, g, beta, state, state, desc, 1, 0, 0) };
            let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with("kda::kda_scan: ") };
            assert!(ok, "{heads} heads: {made:?}");
        }
        let (win, conv_in) = (b.t("win", F32, &[3, 8, 2]), b.t("conv_in", F32, &[4, 8, 2]));
        for (n, builds) in [(6, true), (7, false), ((1 << 32) + 3, false), ((1 << 32) + 2, true)] {
            let (state, whole) = (b.t("state", F32, &[n]), b.t("whole", F32, &[3]));
            for (state, planes) in [(state, whole), (whole, state)] {
                // SAFETY: nothing runs it
                let made = unsafe { kda_put(&b.r, win, state, planes, conv_in, desc, 1, 3, true, None) };
                let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with("kda::kda_put: ") };
                assert!(ok, "states of 3 in {n}: {made:?}");
            }
        }
        let all = b.t("all", F16, &[4096]);
        let (ape, cells) = (b.t("ape", F32, &[16, KP as i64]), b.t("cells", I32, &[KP as i64]));
        for (nb1, builds) in [(32, true), (33, false), (34, true)] {
            let key = b.rows("key", all, &[16, 8], nb1, 0);
            // SAFETY: nothing runs it
            let made = unsafe { indexer_pool(&b.r, key, key, ape, cells) };
            let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with("lid::indexer_pool: ") };
            assert!(ok, "rows {nb1} B apart: {made:?}");
        }
    }

    /// The launches that take one stride for a source's rows get the one the rows lie at, whichever dims the rows are
    /// over and at whatever stride a dim of 1 is; the builder refuses rows at more than one stride and rows that are
    /// not whole floats apart, and so does the lowering, for a node that no builder made
    #[test]
    fn rows_are_launched_at_the_stride_they_lie_at() {
        // a launch over 10 rows of 20 columns: its builder on them, the source they are and its stride's name
        type Call = unsafe fn(&mut Tensors, Tn) -> Result<Tn, String>;
        let calls: [(&str, usize, &str, Call); 5] = [
            ("elem::softmax_rows", 1, "mask_stride", |b, m| {
                let x = b.t("x", F32, &[16, 3, 4, 5]);
                softmax_rows(&b.r, x, m, 0.0625, 6)
            }),
            ("norm::rms_norm", 0, "stride", |b, x| {
                let w = b.t("w", F32, &[20]);
                rms_norm(&b.r, x, w, 1e-6)
            }),
            ("norm::rms_norm", 0, "stride", |b, x| {
                let (w, gate) = (b.t("w", F32, &[20]), b.t("gate", F32, &b.r.d(x).ne));
                rms_norm_gate(&b.r, x, w, gate, 1e-6)
            }),
            ("norm::rms_norm_pair", 0, "s0", |b, x| {
                let (w, other) = (b.t("w", F32, &[20]), b.t("other", F32, &[20, 10]));
                rms_norm_pair(&b.r, x, w, other, w, 1e-6)
            }),
            ("norm::rms_norm_pair", 2, "s1", |b, x| {
                let (w, other) = (b.t("w", F32, &[20]), b.t("other", F32, &[20, 10]));
                rms_norm_pair(&b.r, other, w, x, w, 1e-6)
            }),
        ];
        // the rows' dims and their strides in bytes, and the stride in floats
        type Rows = ([i64; 3], [usize; 3], Option<u32>);
        let rows: [Rows; 14] = [
            ([10, 1, 1], [80, 800, 800], Some(20)),
            ([10, 1, 1], [96, 960, 960], Some(24)),
            ([5, 2, 1], [96, 480, 960], Some(24)),
            ([1, 10, 1], [96, 96, 960], Some(24)),
            // a contiguous [20, 10] permuted
            ([1, 10, 1], [800, 80, 800], Some(20)),
            ([1, 1, 10], [800, 800, 80], Some(20)),
            ([5, 1, 2], [96, 480, 480], Some(24)),
            ([5, 1, 2], [96, 80, 480], Some(24)),
            ([5, 2, 1], [96, 576, 1152], None),
            ([5, 1, 2], [96, 480, 576], None),
            // the first 5 of 8 rows of each of 2
            ([5, 1, 2], [80, 640, 640], None),
            ([1, 2, 5], [96, 96, 288], None),
            ([10, 1, 1], [98, 980, 980], None),
            ([1, 10, 1], [80, 98, 980], None),
        ];
        for (what, k, field, call) in calls {
            for ([n1, n2, n3], nb, stride) in rows {
                let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
                let (all, at) = (b.t("all", F32, &[4096]), format!("{what}: [20, {n1}, {n2}, {n3}] at {nb:?}"));
                let source = b.strided("rows", all, [20, n1, n2, n3], nb);
                let made = unsafe { call(&mut b, source) };
                let Some(stride) = stride else {
                    assert!(made.as_ref().is_err_and(|e| e.starts_with(&format!("{what}: "))), "{at}: {made:?}");
                    continue;
                };
                b.r.sink(made.unwrap_or_else(|e| panic!("{at}: {e}")));
                let mut p = Planned::default();
                b.r.finish(None, &mut p).expect("a plan");
                let step = &p.tape().step_lines(0)[0];
                assert!(step.split(' ').any(|f| f == format!("{field}={stride:#x}")), "{at}: {step}");
                // the same op with that source's rows in two halves, 4 bytes further apart
                let op = p.tape().ops[0];
                let (d, mut srcs) = passed(&p, &op);
                (srcs[k].ne, srcs[k].nb) = ([20, 5, 2, 1], [4, 80, 404, 808]);
                let refused = op.lk.lower()(&mut |_| (), &d, &srcs, &op.lk.params());
                assert!(refused.is_err_and(|e| e.starts_with("rows of F32 [20, 5, 2, 1] at strides ")), "{at}");
            }
        }
    }

    /// The fp16 rows exl3_moe_gu makes hold what each half writes in them, a row a slot: the gather's, as wide as
    /// gate's inputs, and exl3_moe_down's activation's, as wide as down's, which are gate's outputs. Either is the
    /// wider one
    #[test]
    fn gu_makes_rows_for_both_halves() {
        for (nts, kts) in [(48, 16), (16, 48), (32, 32)] {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let (x, ids) = (b.t("x", F32, &[16 * kts, 1, 15]), b.t("ids", I32, &[5, 15]));
            let [gate, up, down] = [("gate", nts, kts), ("up", nts, kts), ("down", 2 * nts, nts)]
                .map(|(w, nts, kts)| stack(&mut b, w, [32, nts, kts, 6]).expect(w));
            let gu = unsafe { exl3_moe_gu(&b.r, x, ids, gate, up) }.expect("gate and up");
            assert_eq!(b.r.d(gu.a16()).nelements(), 75 * 16 * nts.max(kts), "{kts} by {nts} tiles");
            unsafe { exl3_moe_down(&b.r, gu, down, 6.5) }.expect("down");
        }
    }

    /// set_rows refuses an idx empty in dim 1 or 2, whose broadcast over b's dims 2 and 3 would take a remainder by
    /// zero (a panic), and one with dim 3 other than 1, which ggml asserts against; it builds the same idx with those
    /// dims at 1
    #[test]
    fn set_rows_refuses_empty_or_4d_idx() {
        let idxs = [(&[3, 1, 1][..], true), (&[3, 0][..], false), (&[3, 1, 0][..], false), (&[3, 1, 1, 2][..], false)];
        for (ne, builds) in idxs {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let made = unsafe {
                let (a, rows, idx) = (b.t("a", F32, &[32, 10]), b.t("rows", F32, &[32, 3]), b.t("idx", I32, ne));
                set_rows(&b.r, a, rows, idx)
            };
            let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with("copy::set_rows:") };
            assert!(ok, "set_rows at an idx {ne:?}: {made:?}");
        }
    }

    /// copy and cast take what the copy kernels take, and set_rows' destination likewise (esize, shape): f32 or f16
    /// elements at strides of whole elements, no dim empty. Copy from x, copy into x, cast of x and set_rows into x
    /// each build on an f32 or f16 x, a tensor or a view of rows 8 (f32) or 4 (f16) bytes apart, and each refuses an x
    /// of every other Ty, a view of rows 6 or 3 bytes apart and an empty x; cast into any type but f32 and f16 is
    /// refused
    #[test]
    fn copies_refuse_what_their_kernels_cannot_take() {
        let others = [I64, I32, I16, I8, Q8_0];
        assert_eq!(others, Ty::ALL[2..], "every Ty but f32 and f16, in Ty::ALL's order");
        let mut xs = vec![
            ("f32", F32, None, 4, true),
            ("f16", F16, None, 4, true),
            ("f32 rows 8 B apart", F32, Some(8), 4, true),
            ("f16 rows 4 B apart", F16, Some(4), 4, true),
            ("f32 rows 6 B apart", F32, Some(6), 4, false),
            ("f16 rows 3 B apart", F16, Some(3), 4, false),
            ("an empty f32", F32, None, 0, false),
        ];
        xs.extend(others.map(|ty| ("another Ty", ty, None, 4, false)));
        let hows = [("copy from", "copy::copy:"), ("copy into", "copy::copy:"), ("cast", "copy::cast:"),
                    ("set_rows into", "copy::set_rows:")];
        for (what, ty, nb1, ne1, builds) in xs {
            for (k, (how, refused)) in hows.into_iter().enumerate() {
                let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
                let made = unsafe {
                    let t = b.t("t", ty, &[32, ne1, 2]);
                    let x = match nb1 { Some(nb1) => b.rows("x", t, &[1, 4], nb1, 0), None => t };
                    let d = b.r.d(x);
                    let y = b.t("y", F32, &[d.nelements()]);
                    let (rows, idx) = (b.t("rows", F32, &[d.ne[0], 1, d.ne[2], d.ne[3]]), b.t("idx", I32, &[1]));
                    match k {
                        0 => copy(&b.r, x, y),
                        1 => copy(&b.r, y, x),
                        2 => cast(&b.r, x, Ty::F32),
                        _ => set_rows(&b.r, x, rows, idx),
                    }
                };
                let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with(refused) };
                assert!(ok, "{how} {what} ({ty:?}): {made:?}");
            }
        }
        for ty in Ty::ALL {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let x = b.t("x", F32, &[32, 4]);
            let made = cast(&b.r, x, ty);
            let builds = matches!(ty, Ty::F32 | Ty::F16);
            let ok = match &made { Ok(_) => builds, Err(e) => !builds && e.starts_with("copy::cast:") };
            assert!(ok, "cast into {ty:?}: {made:?}");
        }
    }

    /// An op's output and sources as its lowering takes them, each at an address of its own: the funnel refuses a null
    fn passed(p: &Planned, op: &TapeOp) -> (T, [T; MAX_SRC]) {
        let at = |n: usize, j: u32| T { data: without_provenance_mut((n + 1) << 40), ..p.tape().tensors[j as usize].t };
        (at(0, op.dst), from_fn(|k| if op.srcs[k] == NONE { T::NONE } else { at(k + 1, op.srcs[k]) }))
    }

    /// `run`'s cases lowered: each case's node sunk and its recording finished, every launch of the tape as its
    /// steps hold it before any plan is bound, a line a step -- the case, the launch, the step's place, then the kernel
    /// with its geometry and arguments or the BLAS product with its numbers and operands, each pointer a placeholder
    /// (the slot from bit 56, 1 the output and k + 2 source k, over an offset in bytes), or what the lowering refused.
    /// Each launch passes its tensors as its node declares
    /// them (`passed_as_declared`), and each plan resolves and holds its launches to their tensors, there and after a
    /// move (`digests`)
    fn steps(run: Run) -> Vec<String> {
        let mut lines = Vec::new();
        for case in cases().iter().filter(|c| c.run == run) {
            let mut b = Tensors { r: Rec::new(), labels: HashMap::new() };
            let t = (case.call)(&mut b).unwrap_or_else(|e| panic!("{}: {e}", case.what));
            b.r.sink(t);
            let mut p = Planned::default();
            let fit = b.r.finish(None, &mut p);
            for (i, op) in p.tape().ops.iter().enumerate() {
                let steps = p.tape().step_lines(i);
                lines.extend(steps.iter().enumerate().map(|(k, step)| {
                    format!("{}\t{}\t{k}/{}\t{step}", case.what, op.lk.name(), steps.len())
                }));
            }
            passed_as_declared(&b.r, &p).unwrap_or_else(|e| panic!("{}: {e}", case.what));
            digests(&b.r, &format!("{fit:?}"), &mut p, 1 << 44, None).unwrap_or_else(|e| panic!("{}: {e}", case.what));
            assert!(p.at().is_some(), "{}: its plan does not resolve", case.what);
        }
        lines
    }

    /// A restore reads its producer where that lies: that one moved alone, as a due relink of a reader finds it, each
    /// put's planes and convolution input point there, its window, state and descriptor where they always lie
    #[test]
    fn a_restore_follows_its_producer() {
        for (entries, kept) in [(1, 3), (2, 6)] {
            let (r, mut p) = restore(entries, kept);
            let held = passed_as_declared(&r, &p).and_then(|_| digests(&r, "", &mut p, 0, Some(1 << 44)));
            held.unwrap_or_else(|e| panic!("{entries} entries: {e}"));
            for at in [1 << 45, 1 << 44] {
                p.resolve(0, Some(at)).expect("linked");
                let (ran, puts) = tapped(|| unsafe { p.tape().run(null_mut()) });
                let to = |l: usize| {
                    vec![l << 40, l << 40 | 1 << 36, at + ((2 * l) << 28), at + ((2 * l + 1) << 28), 1 << 39]
                };
                let got: Vec<Vec<usize>> = puts.iter().map(|put| match put {
                    Step::Kernel(d) => d.pointers().map(|(_, to)| to).collect(),
                    _ => vec![],
                }).collect();
                assert_eq!((ran, got), (Ok(()), [1, 2, 3].map(to).to_vec()), "{entries} at {at:#x}");
            }
        }
    }

    /// The table's lines (`steps`), a part after the other, against goldens/steps.tsv (`golden`): what holds each
    /// launch's arithmetic, the geometry and arguments its ops fn makes, to the frozen lines
    #[test]
    fn lowered_steps_as_frozen() {
        let lines: Vec<String> = [Run::Here, Run::Defaults, Run::MoeGemm1].into_iter().flat_map(steps).collect();
        let new = concat!(env!("CARGO_MANIFEST_DIR"), "/target/goldens-new");
        golden(new, "steps.tsv", include_str!("../goldens/steps.tsv"), &lines).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("lowered steps: {} lines", lines.len());
    }

    /// The table, each case held (`check_case`); then what it reaches: every builder of ops/, every ops launch,
    /// each case by its own name
    #[test]
    fn roundtrip() {
        let all = cases();
        let mut failed: Vec<String> = all.iter().enumerate()
            .filter_map(|(i, c)| check_case(c).err().map(|e| format!("case {i}, {}: {e}", c.what))).collect();
        let builders: BTreeSet<&str> = SOURCES.iter().filter(|(f, _)| f.starts_with("ops/"))
            .flat_map(|(_, text)| text.lines())
            .filter_map(|l| builder_of(l).map(|(f, _)| f)).collect();
        let reached: BTreeSet<&str> = all.iter().map(|c| builder(c.what)).collect();
        if reached != builders { failed.push(format!("the builders reached: {reached:?}, of {builders:?}")); }
        let reached_launches: BTreeSet<&str> = all.iter().flat_map(|c| c.lks).map(|lk| lk.name()).collect();
        if reached_launches != launches().into_iter().collect() {
            failed.push(format!("the launches reached: {reached_launches:?}, of ops.rs's"));
        }
        if all.iter().map(|c| c.what).collect::<BTreeSet<_>>().len() != all.len() {
            failed.push("a case named twice".into());
        }
        eprintln!("lk table: {} cases, {} builders, {} launches", all.len(), reached.len(), reached_launches.len());
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}
