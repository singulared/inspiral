//! The launches behind inspiral's graph nodes, without ggml. A launch takes a sink, the node's output, its sources
//! (`T::NONE` where absent) and the node's params where its plan is finished, and hands the sink what kernels.rs's
//! launcher makes of them (`lower_into`), or the numbers and operands of one product for a BLAS library (`lower_blas`):
//! the tensors' addresses are placeholders there, which it may offset within their tensor and pass on, and never reads,
//! compares or tests. A node's note (the per-layer counts) goes on its first launch (`lower_noted`). The contract is
//! below, before the builders (ops/); the shape checks are the builders'. Some are made again here
//! (`stride_of`, `bits`): a launch at a wrong stride or rate would run, and give wrong results without an error.

use std::ffi::c_void;

use super::funnel::{lower_blas, lower_into, lower_noted, Gemm, NoteOp, Sink};
use super::kernels;
use super::tensor::{Ty, T};
use super::{lk::Eff, rec::Tn, rocblas};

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
    let (mut stride, mut rows) = (None, 1usize);
    for (&n, &b) in ne[1..].iter().zip(&nb[1..]).filter(|&(&n, _)| n != 1 && !ne[1..].contains(&0)) {
        if b != stride.get_or_insert(b).wrapping_mul(rows) { return None; }
        rows = rows.wrapping_mul(n as usize);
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

/// Shape and element strides as the copy kernels take them (None if a stride is not a whole number of elements).
pub fn shape(t: &T) -> Option<([u32; 4], [u32; 4])> {
    let e = match t.ty { Ty::F32 => 4, Ty::F16 => 2, _ => return None };
    if t.nb.iter().any(|&nb| nb % e != 0) || t.ne.iter().any(|&n| n <= 0 || n > u32::MAX as i64) { return None; }
    Some((t.ne.map(|n| n as u32), t.nb.map(|nb| (nb / e) as u32)))
}

pub fn exl3_dequant(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_dequant_t(t.u16(), d.u16_mut(), t.ne[2] as u32, t.ne[1] as u32,
                                             bits(t)?, t.ne[3] as u32))
}

pub fn exl3_linear(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[1];
    lower_into(sink, kernels::exl3_linear(d.ne[1] as u32, s[0].f32(), t.u16(), s[2].f32(), s[3].f32(), d.f32_mut(),
                                          s[5].f32_mut(), s[4].u32_mut(), t.ne[2] as u32, t.ne[1] as u32,
                                          bits(t)?))
}

pub fn exl3_linear_ids(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[1];
    let slots = (d.ne[1] * d.ne[2]) as u32;
    lower_into(sink, kernels::exl3_linear_ids(slots, s[0].f32(), t.u16(), s[2].f32(), s[3].f32(), d.f32_mut(),
                                              s[5].f32_mut(), s[4].u32_mut(), s[6].i32(), t.ne[2] as u32,
                                              t.ne[1] as u32, bits(t)?, word(p, 0)))
}

pub fn exl3_rot(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let flags = word(p, 0);
    let pre = if flags & 1 != 0 { s[1].f32() } else { std::ptr::null() };
    let post = if flags & 2 != 0 { s[1 + (flags & 1) as usize].f32() } else { std::ptr::null() };
    let n = d.ne[0];
    let rows = d.nelements() / n;
    let (y, y16) = if flags & 4 != 0 { (std::ptr::null_mut(), d.u16_mut()) } else { (d.f32_mut(), std::ptr::null_mut()) };
    lower_into(sink, kernels::exl3_rot(s[0].f32(), pre, post, y, y16, n as u32, rows as u32))
}

pub fn exl3_moe_gemm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[1];
    let slots = (d.ne[1] * d.ne[2]) as u32;
    lower_into(sink, kernels::exl3_moe_gemm(s[0].f32(), t.u16(), s[2].i32(), s[5].f32(), s[6].f32(), s[3].i32_mut(),
                                            s[4].u16_mut(), d.f32_mut(), slots, t.ne[3] as u32, t.ne[2] as u32,
                                            t.ne[1] as u32, bits(t)?, word(p, 0), word(p, 1) != 0))
}

pub fn hc_mix_part(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix_part(x.f32(), s[1].u16(), d.f32_mut(), x.ne[2] as u32, x.ne[0] as u32))
}

pub fn hc_mix_fin(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix_fin(x.f32(), s[1].f32(), s[2].f32(), s[3].f32(), d.f32_mut(), x.ne[2] as u32,
                                         x.ne[0] as u32, real(p, 0), real(p, 1), word(p, 2)))
}

pub fn hc_mix(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mix(x.f32(), s[1].u16(), s[2].f32(), s[3].f32(), d.f32_mut(), x.ne[2] as u32,
                                     x.ne[0] as u32, real(p, 0), real(p, 1), word(p, 2)))
}

pub fn exl3_fold(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_fold2(t.u16(), s[1].f32(), s[2].f32(), d.u16_mut(), t.ne[2] as u32, t.ne[1] as u32,
                                         bits(t)?))
}

pub fn exl3_fold_t(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let t = &s[0];
    lower_into(sink, kernels::exl3_fold2t(t.u16(), s[1].f32(), s[2].f32(), d.u16_mut(), t.ne[2] as u32,
                                          t.ne[1] as u32, bits(t)?))
}

pub fn rms_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let rows = (x.ne[1] * x.ne[2] * x.ne[3]) as u32;
    lower_into(sink, kernels::rms_norm(x.f32(), s[1].f32(), s[2].f32_or_null(), d.f32_mut(), rows, x.ne[0] as u32,
                                       stride_of(x)?, real(p, 0)))
}

pub fn kda_gate(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, a, b) = (&s[0], &s[2], &s[3]);
    let b_stride = if b.ne[1] == 1 { b.ne[0] as u32 } else { (b.nb[1] / 4) as u32 };
    lower_into(sink, kernels::kda_gate(x.f32(), s[1].f32(), a.f32(), d.f32_mut(), x.nelements() as u32,
                                       x.ne[0] as u32, word(p, 0), real(p, 1), b.f32(), b_stride,
                                       a.nelements() as u32))
}

pub fn l2_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let strides = [(x.nb[1] / 4) as u32, (x.nb[2] / 4) as u32, (x.nb[3] / 4) as u32];
    lower_into(sink, kernels::l2_norm(x.f32(), d.f32_mut(), x.ne[0] as u32, x.ne[1] as u32, x.ne[2] as u32,
                                      x.ne[3] as u32, strides, real(p, 0)))
}

pub fn layer_norm(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let strides = [(x.nb[1] / 4) as u32, (x.nb[2] / 4) as u32, (x.nb[3] / 4) as u32];
    lower_into(sink, kernels::layer_norm(x.f32(), s[1].f32(), s[2].f32(), d.f32_mut(), x.ne[0] as u32, x.ne[1] as u32,
                                         x.ne[2] as u32, x.ne[3] as u32, strides, real(p, 0)))
}

pub fn rms_norm_pair(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x0, x1) = (&s[0], &s[2]);
    lower_into(sink, kernels::rms_norm_pair(x0.f32(), s[1].f32(), x1.f32(), s[3].f32(), d.f32_mut(), d.ne[1] as u32,
                                            x0.ne[0] as u32, stride_of(x0)?, stride_of(x1)?,
                                            real(p, 0)))
}

pub fn embed_q8(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (t, ids) = (&s[0], &s[1]);
    lower_into(sink, kernels::embed_q8(t.data as *const u8, t.nb[1] as u32, ids.i32(), d.f32_mut(), d.ne[2] as u32,
                                       d.ne[0] as u32, d.ne[1] as u32))
}

pub fn hc_mean(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::hc_mean(x.f32(), d.f32_mut(), x.ne[0] as u32, x.ne[1] as u32,
                                      (x.ne[2] * x.ne[3]) as u32))
}

pub fn add(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::add_f32(s[0].f32(), s[1].f32(), d.f32_mut(), d.nelements() as u32))
}

pub fn gather_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, idx) = (&s[0], &s[1]);
    let stride = if x.ne[1] == 1 { x.ne[0] as u32 } else { (x.nb[1] / x.nb[0]) as u32 };
    for g in kernels::gather_rows(x.data, idx.i32(), d.f32_mut(), x.ne[0] as u32, d.ne[1] as u32, stride,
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
    let gemm = Gemm::Hip { half: false, m: a.ne[1] as i32, n: b.ne[1] as i32, k: a.ne[0] as i32, lda: f(a.nb[1]) as i32,
                           stride_a: sa, ldb: f(b.nb[1]) as i32, stride_b: sb, batch: b.ne[2] as i32 };
    lower_blas(sink, gemm, a.data, b.data, d.data)
}

pub fn to_f16(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::permute3_h(x.f32(), d.u16_mut(), [x.ne[0] as u32, x.ne[1] as u32, x.ne[2] as u32],
                                         [(x.nb[0] / 4) as u32, (x.nb[1] / 4) as u32, (x.nb[2] / 4) as u32]))
}

pub fn hgemm(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let (k, m, n, b) = (w.ne[0], w.ne[1], x.ne[1], x.ne[2]);
    // ggml: A's batch stride s02 (s03 when ne02 == 1), B contiguous after its conversion
    let sa = if w.ne[2] == 1 { w.nb[3] / 2 } else { w.nb[2] / 2 } as i64;
    let gemm = Gemm::Hip { half: true, m: m as i32, n: n as i32, k: k as i32, lda: (w.nb[1] / 2) as i32, stride_a: sa,
                           ldb: k as i32, stride_b: k * n, batch: b as i32 };
    lower_blas(sink, gemm, w.data, x.data, d.data)
}

pub fn copy(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let a = &s[0];
    let ((nx, sx), (ny, sy)) = (shape(a).ok_or("copy: x's shape")?, shape(d).ok_or("copy: y's shape")?);
    lower_into(sink, kernels::copy(a.data, a.ty == Ty::F16, nx, sx, d.data, d.ty == Ty::F16, ny, sy))
}

pub fn set_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (b, idx) = (&s[1], &s[2]);
    let (ie, ye) = (if idx.ty == Ty::I64 { 8 } else { 4 }, if d.ty == Ty::F16 { 2 } else { 4 });
    lower_into(sink, kernels::set_rows(b.f32(), idx.data, ie == 8, d.data, ye == 2, b.ne.map(|n| n as u32),
                                       [(b.nb[1] / 4) as u32, (b.nb[2] / 4) as u32, (b.nb[3] / 4) as u32],
                                       [idx.ne[1] as u32, idx.ne[2] as u32],
                                       [(idx.nb[0] / ie) as u32, (idx.nb[1] / ie) as u32, (idx.nb[2] / ie) as u32],
                                       [(d.nb[1] / ye) as u32, (d.nb[2] / ye) as u32, (d.nb[3] / ye) as u32]))
}

pub fn scale(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::scale(s[0].f32(), d.f32_mut(), real(p, 0), 0.0, s[0].nelements() as u32))
}

pub fn mmv(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (w, x) = (&s[0], &s[1]);
    let ts = if w.ty == Ty::F16 { 2 } else { 4 };
    let strides = [(w.nb[1] / ts) as u32, (x.nb[1] / 4) as u32, (d.nb[1] / 4) as u32, (w.nb[2] / ts) as u32, (x.nb[2] / 4) as u32,
                   (d.nb[2] / 4) as u32];
    lower_into(sink, kernels::mmv(ts == 2, w.data, x.f32(), d.f32_mut(), w.ne[0] as u32, w.ne[1] as u32,
                                  x.ne[1] as u32, x.ne[2] as u32, strides))
}

pub fn widen(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::widen_h(s[0].u16(), d.f32_mut(), s[0].nelements() as u32))
}

pub fn softmax_rows(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (x, m) = (&s[0], &s[1]);
    lower_into(sink, kernels::softmax_rows(x.f32(), m.f32(), d.f32_mut(), (x.ne[1] * x.ne[2] * x.ne[3]) as u32,
                                           x.ne[0] as u32, word(p, 1), stride_of(m)?, real(p, 0)))
}

pub fn cont(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let f = |nb: usize| (nb / 4) as u32;
    // the transpose of a contiguous [ne1, ne0, ne2] (a permute of its first two axes): through LDS tiles, both sides
    // coalesced, where the plain copy would read one float per 4·ne1 bytes
    if x.nb[1] == 4 && x.nb[0] == 4 * x.ne[1] as usize && x.nb[2] == x.nb[0] * x.ne[0] as usize {
        return lower_into(sink, kernels::transpose(x.f32(), d.f32_mut(), x.ne[1] as u32, x.ne[0] as u32,
                                                   x.ne[2] as u32));
    }
    lower_into(sink, kernels::permute3(x.f32(), d.f32_mut(), [x.ne[0] as u32, x.ne[1] as u32, x.ne[2] as u32],
                                       [f(x.nb[0]), f(x.nb[1]), f(x.nb[2])]))
}

pub fn concat_rows(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (a, b) = (&s[0], &s[1]);
    let ((na, sa), (nb, sb)) = (shape(a).ok_or("concat_rows: a's shape")?, shape(b).ok_or("concat_rows: b's shape")?);
    let row = d.ne[0] as u32;
    let part = |n: [u32; 4]| ([n[0], n[1], 1, 1], [1, row, row * n[1], row * n[1]]);
    let (ya, yb) = (part(na), part(nb));
    let y = d.f32_mut();
    lower_into(sink, kernels::copy(a.data, false, na, sa, y as *mut c_void, false, ya.0, ya.1))?;
    lower_into(sink, kernels::copy(b.data, false, nb, sb, y.wrapping_add((row * na[1]) as usize) as *mut c_void,
                                   false, yb.0, yb.1))
}

pub fn sel_expand(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let sel = &s[0];
    lower_into(sink, kernels::sel_expand(word(p, 0) as usize, sel.i32(), s[1].i32(), s[6].f32_or_null(), s[2].f32(),
                                         s[3].i32(), s[4].f32(), s[5].f32(), d.u32_mut(), sel.ne[0] as u32,
                                         word(p, 1), d.ne[1] as u32))
}

pub fn gdn_scan(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (q, v, b) = (&s[0], &s[2], &s[4]);
    let f = |nb: usize| (nb / 4) as u32;
    let strides = [f(q.nb[1]), f(q.nb[2]), f(v.nb[1]), f(v.nb[2]), f(b.nb[1]), f(b.nb[2])];
    let scale = 1.0f32 / (v.ne[0] as f32).sqrt();             // ggml's `1.0f / sqrtf((float) S_v)`
    lower_into(sink, kernels::gdn_scan(q.f32(), s[1].f32(), v.f32(), s[3].f32(), b.f32(), s[5].f32(), d.f32_mut(),
                                       v.ne[1] as u32, v.ne[2] as u32, strides, scale, word(p, 0)))
}

pub fn indexer_pool(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::indexer_pool(s[0].u16(), s[1].u16(), (s[0].nb[1] / 2) as u32, s[2].f32(), s[3].i32(),
                                           d.f32_mut(), d.ne[0] as u32, d.ne[1] as u32))
}

pub fn kda_conv_win(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let win = &s[0];
    lower_into(sink, kernels::kda_conv_win(win.f32(), s[1].f32(), d.f32_mut(), win.ne[1] as u32, win.ne[2] as u32))
}

pub fn kda_conv(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::kda_conv(x.data, s[1].f32(), s[2].f32(), d.f32_mut(), d.ne[0] as u32, d.ne[1] as u32,
                                       x.ty == Ty::F16))
}

pub fn kda_keep(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::kda_keep(x.data, s[1].f32(), d.f32_mut(), x.ne[0] as u32, word(p, 0),
                                       x.ty == Ty::F16))
}

pub fn hc_post(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let (x, r, p, cb) = (&s[0], &s[1], &s[2], &s[3]);
    let es = x.ty.size();
    let f = |nb: usize| (nb / 4) as u32;
    let strides = [(x.nb[1] / es) as u32, f(r.nb[1]), f(r.nb[2]), f(p.nb[0]), f(p.nb[1]), f(cb.nb[0]), f(cb.nb[1]), f(cb.nb[2])];
    lower_into(sink, kernels::hc_post(x.data, r.f32(), p.f32(), cb.f32(), d.f32_mut(), r.ne[0] as u32, r.ne[1] as u32,
                                      r.ne[2] as u32, strides, x.ty == Ty::F16))
}

pub fn moe_router(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let x = &s[0];
    let rows = (x.ne[1] * x.ne[2] * x.ne[3]) as u32;
    lower_into(sink, kernels::moe_router(x.f32(), s[1].f32(), d.u32_mut(), rows, word(p, 0), real(p, 1), real(p, 2),
                                         d.ty == Ty::I32))
}

pub fn moe_combine(sink: Sink, d: &T, s: &[T], _: &[u8]) -> Result<(), String> {
    let x = &s[0];
    lower_into(sink, kernels::moe_combine(x.f32(), s[1].f32(), s[2].f32_or_null(), d.f32_mut(), x.ne[0] as u32,
                                          x.ne[1] as u32, (x.ne[2] * x.ne[3]) as u32))
}

pub fn swiglu(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::swiglu(s[0].data, s[1].data, d.data, d.nelements() as u32, real(p, 0),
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
    let g = rocblas::Gemm { k: k as i32, n: n as i32, m: m as i32, ldx: k as i32, out: rocblas::F16,
                            compute: if f32acc { rocblas::F32 } else { rocblas::F16 }, w_nk: nn };
    lower_blas(sink, Gemm::Roc(g), w.data, x.data, d.data)
}

pub fn exl3_moe_gu(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[2];
    // the launches take gate's dims and K for up's trellis too
    if s[3].ne != t.ne { return Err(format!("exl3_moe_gu: gate's trellis {:?} and up's {:?}", t.ne, s[3].ne)); }
    let slots = (d.ne[1] * d.ne[2]) as u32;
    lower_into(sink, kernels::exl3_moe_gu(s[0].f32(), s[1].i32(), [s[2].u16(), s[3].u16()], [s[4].f32(), s[5].f32()],
                                          [s[6].f32(), s[7].f32()], s[8].i32_mut(), s[9].u16_mut(), d.f32_mut(), slots,
                                          t.ne[3] as u32, t.ne[2] as u32, t.ne[1] as u32, bits(t)?,
                                          word(p, 0)))
}

pub fn exl3_moe_down(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let t = &s[2];
    let slots = (d.ne[1] * d.ne[2]) as u32;
    lower_into(sink, kernels::exl3_moe_down(s[0].f32(), s[1].i32(), t.u16(), s[3].f32(), s[4].f32(), s[5].i32(),
                                            s[6].u16_mut(), d.f32_mut(), slots, t.ne[3] as u32, t.ne[2] as u32,
                                            t.ne[1] as u32, bits(t)?, real(p, 0)))
}

pub fn sparse_attn(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let attn = kernels::sparse_attn(d.f32_mut(), s[0].f32(), s[1].u16(), s[2].i32(), s[3].f32(), s[2].ne[0] as i32,
                                    s[0].ne[1] as i32, s[0].ne[2] as i32, real(p, 0));
    lower_noted(sink, attn, NoteOp::SparseAttn, word(p, 1))
}

pub fn sparse_attn_wmma(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let attn = kernels::sparse_attn_wmma(d.f32_mut(), s[0].u16(), s[1].u16(), s[2].i32(), s[3].f32(),
                                         s[2].ne[0] as i32, s[0].ne[2] as i32, real(p, 0));
    lower_noted(sink, attn, NoteOp::SparseAttn, word(p, 1))
}

pub fn kda_win(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    lower_into(sink, kernels::kda_win(d.f32_mut(), s[0].f32(), s[1].f32(), s[2].i32(), d.ne[2] as u32, d.ne[1] as u32,
                                      d.ne[0] as u32, word(p, 0)))
}

pub fn kda_scan(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let (n, h) = (d.ne[0], d.ne[1]);
    let scale = 1.0f32 / (n as f32).sqrt();                 // ggml's `1.0f / sqrtf((float) S_v)`
    let scan = kernels::kda_scan(s[0].f32(), s[1].f32(), s[2].f32(), s[3].f32(), s[4].f32(), s[5].f32_mut(),
                                 s[6].f32_mut(), d.f32_mut(), s[7].i32(), word(p, 0), h as u32, (n * n * h) as u32,
                                 scale, (s[2].nb[2] / 4) as u32, word(p, 2));
    lower_noted(sink, scan, NoteOp::Kda, word(p, 1))
}

pub fn kda_put(sink: Sink, d: &T, s: &[T], p: &[u8]) -> Result<(), String> {
    let _ = d;
    lower_into(sink, kernels::kda_put(s[0].f32_mut(), s[1].f32_mut(), s[2].f32(), s[3].f32(), s[4].i32(), word(p, 0),
                                      s[3].ne[1] as u32, s[3].ne[0] as u32, word(p, 1), word(p, 2) != 0))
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
    let t = s[0].ne[1] as u32;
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
    let t = s[0].ne[1] as u32;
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
//     leaves every count zero (the counters of `exl3_linear` and `exl3_linear_ids`).
//
// The kernels' module is loaded with the GPU backend (`kernels::load`, from `Backend::new`), before any node is built:
// a builder needs nothing from it, and a launch finds it loaded or fails.
//
// A builder checks what a recording holds: its tensors' types, shapes and strides. It cannot check their contents,
// which are there only when the plan runs. Some kernels take an index from there and use it as it is, so a wrong one
// reads or writes other memory. The builders of those have a `# Safety` text that says which values the index may have.
// Their caller answers for that in every run of the plan, whatever the run is fed. A rule whose breach gives wrong
// numbers and stays inside the sources is in the builder's own text, not under `# Safety`. No such text means that no
// rule is known: those builders are `unsafe` until each one's checks have been shown to be enough.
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
pub mod blas;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::readers::launches;

    /// The launches of this file, each a `pub fn` over a sink, an output, its sources and its params: 51, no name twice
    /// (a tape names a launch by it)
    #[test]
    fn every_launch_is_named_once() {
        let all = launches();
        assert_eq!((all.len(), all.iter().collect::<BTreeSet<_>>().len()), (51, 51));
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
    use std::num::NonZeroU64;
    use std::ptr::{null_mut, without_provenance_mut};

    use super::blas::{dense_gemm, dense_gemm_rb, hgemm, mm_f16, sgemm};
    use super::counters::Exl3Counters;
    use super::copy::{cast, concat_rows, cont, copy, set_rows, to_f16, widen};
    use super::dsa::{sel_expand, sparse_attn, sparse_attn_wmma};
    use super::elem::{add, embed_q8, gather_rows, mmv, scale, softmax_rows, swiglu};
    use super::exl3::{exl3_dequant, exl3_fold, exl3_fold_t, exl3_linear, exl3_linear_ids, exl3_rot};
    use super::hc::{hc_mean, hc_mix, hc_post};
    use super::kda::{gdn_scan, kda_conv, kda_conv_win, kda_gate, kda_keep, kda_put, kda_scan, kda_win};
    use super::lid::{indexer_pool, lid, lid_wmma};
    use super::moe::{exl3_moe_down, exl3_moe_ffn_fits, exl3_moe_gemm, exl3_moe_gu, moe_combine, moe_router, Gu};
    use super::norm::{l2_norm, layer_norm, rms_norm, rms_norm_gate, rms_norm_pair};
    use super::weights::{Exl3Dims, Exl3Matrix, Exl3Stack};
    use crate::SOURCES;
    use crate::exec::{Op as TapeOp, Step, NONE};
    use crate::funnel::tapped;
    use crate::lk::{DstEff, Eff, Lk};
    use crate::ops::LidParams;
    use crate::ops::readers::launches;
    use crate::rec::{digests, golden, passed_as_declared, Desc, DevPtr, Ext, ExtKey, Import, Mem, Name, Op, Out, PlanId,
                     Planned, Rec, Tn};
    use crate::tests::{engine_thread, tally};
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
            Case { what: "rms_norm over rows of a wider tensor", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[80, 30]);
                       let (x, w) = (b.rows("x", all, &[64, 3, 5, 2], 320, 48), b.t("w", F32, &[16, 4]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[64,3,5,2][4,256,768,3840] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm_gate", run: Run::Here, lks: &[Lk::RmsNorm { eps: 3e-6 }], decl: NEW,
                   call: |b| unsafe {
                       let (x, w) = (b.t("x", F32, &[64, 3, 5, 2]), b.t("w", F32, &[16, 4]));
                       let gate = b.t("gate", F32, &[64, 3, 5, 2]);
                       rms_norm_gate(&b.r, x, w, gate, 3e-6)
                   },
                   line: "rms_norm p=9c534936 d=F32[64,3,5,2][4,256,768,3840] s0=x s1=w s2=gate v=- n=rms_norm_gate" },
            Case { what: "rms_norm of one row of a wider tensor", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[80, 3]);
                       let (x, w) = (b.rows("x", all, &[48], 320, 16), b.t("w", F32, &[6, 8]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[48,1,1,1][4,192,192,192] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm over one row a plane of a wider tensor", run: Run::Here,
                   lks: &[Lk::RmsNorm { eps: 1e-6 }], decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[80, 11]);
                       let (x, w) = (b.rows("x", all, &[64, 1, 5, 2], 320, 48), b.t("w", F32, &[16, 4]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[64,1,5,2][4,256,256,1280] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm of rows of 1280 columns", run: Run::Here, lks: &[Lk::RmsNorm { eps: 1e-6 }],
                   decl: NEW,
                   call: |b| unsafe {
                       let (x, w) = (b.t("x", F32, &[1280, 3]), b.t("w", F32, &[640, 2]));
                       rms_norm(&b.r, x, w, 1e-6)
                   },
                   line: "rms_norm p=bd378635 d=F32[1280,3,1,1][4,5120,15360,15360] s0=x s1=w v=- n=rms_norm" },
            Case { what: "rms_norm_gate of rows of 1280 columns", run: Run::Here, lks: &[Lk::RmsNorm { eps: 3e-6 }],
                   decl: NEW,
                   call: |b| unsafe {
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
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[16, 2, 3, 5]);
                       l2_norm(&b.r, x, 1e-12)
                   },
                   line: "l2_norm p=ccbc8c2b d=F32[16,2,3,5][4,64,128,384] s0=x v=- n=l2_norm" },
            Case { what: "layer_norm", run: Run::Here, lks: &[Lk::LayerNorm { eps: 1e-5 }], decl: NEW,
                   call: |b| unsafe {
                       let (x, w, bias) = (b.t("x", F32, &[16, 3, 5, 7]), b.t("w", F32, &[8, 2]),
                                           b.t("b", F32, &[2, 8]));
                       layer_norm(&b.r, x, w, bias, 1e-5)
                   },
                   line: "layer_norm p=acc52737 d=F32[16,3,5,7][4,64,192,960] s0=x s1=w s2=b v=- n=layer_norm" },
            Case { what: "rms_norm_pair", run: Run::Here, lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| unsafe {
                       let (x0, w0) = (b.t("x0", F32, &[20, 6, 7, 9]), b.t("w0", F32, &[4, 5]));
                       let (x1, w1) = (b.t("x1", F32, &[20, 14, 27]), b.t("w1", F32, &[5, 4]));
                       rms_norm_pair(&b.r, x0, w0, x1, w1, 1e-6)
                   },
                   line: "rms_norm_pair p=bd378635 d=F32[40,378,1,1][4,160,60480,60480] s0=x0 s1=w0 s2=x1 s3=w1 v=- \
                          n=rms_norm_pair" },
            Case { what: "rms_norm_pair over rows of two wider tensors", run: Run::Here,
                   lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| unsafe {
                       let (all0, all1) = (b.t("all0", F32, &[24, 7]), b.t("all1", F32, &[28, 7]));
                       let (x0, w0) = (b.rows("x0", all0, &[20, 6], 96, 8), b.t("w0", F32, &[4, 5]));
                       let (x1, w1) = (b.rows("x1", all1, &[20, 6], 112, 12), b.t("w1", F32, &[5, 4]));
                       rms_norm_pair(&b.r, x0, w0, x1, w1, 1e-6)
                   },
                   line: "rms_norm_pair p=bd378635 d=F32[40,6,1,1][4,160,960,960] s0=x0 s1=w0 s2=x1 s3=w1 v=- \
                          n=rms_norm_pair" },
            Case { what: "rms_norm_pair of one row of 1280 columns of wider tensors", run: Run::Here,
                   lks: &[Lk::RmsNormPair { eps: 1e-6 }], decl: NEW,
                   call: |b| unsafe {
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
                   call: |b| unsafe {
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
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[3, 8, 2]);
                       let xt = b.transposed("xT", x);
                       to_f16(&b.r, xt)
                   },
                   line: "to_f16 p=- d=F16[8,3,2,1][2,16,48,96] s0=xT v=- n=to_f16" },
            Case { what: "widen", run: Run::Here, lks: &[Lk::Widen], decl: NEW,
                   call: |b| unsafe {
                       let y = b.t("y", F16, &[8, 3, 5, 2]);
                       widen(&b.r, y)
                   },
                   line: "widen p=- d=F32[8,3,5,2][4,32,96,480] s0=y v=- n=widen" },
            Case { what: "copy into every other row of two planes", run: Run::Here, lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| unsafe {
                       let (a, dst) = (b.t("a", F32, &[24]), b.t("dst", F32, &[10, 6, 5]));
                       let part = b.rows("dst.part", dst, &[4, 3, 2], 80, 52);
                       copy(&b.r, a, part)
                   },
                   line: "copy p=- d=F32[4,3,2,1][4,80,240,480] s0=a s1=dst.part v=dst+52 n=copy" },
            Case { what: "copy of f32 into f16", run: Run::Here, lks: &[Lk::Copy],
                   decl: Decl { eff: &[(1, Eff::Out)], out: Out::Alias(1), dst: DstEff::Full },
                   call: |b| unsafe {
                       let (a, dst) = (b.t("a", F32, &[24, 10]), b.t("dst", F16, &[8, 3, 5, 2]));
                       copy(&b.r, a, dst)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=a s1=dst v=dst+0 n=copy" },
            Case { what: "cast to f16", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| unsafe {
                       let a = b.t("a", F32, &[8, 3, 5, 2]);
                       cast(&b.r, a, Ty::F16)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=a v=- n=cast" },
            Case { what: "cast to f32", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| unsafe {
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
                   call: |b| unsafe {
                       let a = b.t("a", F32, &[8, 3, 5, 2]);
                       scale(&b.r, a, 0.125)
                   },
                   line: "scale p=0000003e d=F32[8,3,5,2][4,32,96,480] s0=a v=- n=scale" },
            Case { what: "mmv", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (b.t("w", F16, &[16, 6, 3]), b.t("x", F32, &[16, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "mmv of an f32 weight", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (b.t("w", F32, &[16, 6, 3]), b.t("x", F32, &[16, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "mmv of rows of 130, a wider block", run: Run::Here, lks: &[Lk::Mmv], decl: NEW,
                   call: |b| unsafe {
                       let (w, x) = (b.t("w", F16, &[130, 6, 3]), b.t("x", F32, &[130, 2, 3]));
                       mmv(&b.r, w, x)
                   },
                   line: "mmv p=- d=F32[6,2,3,1][4,24,48,144] s0=w s1=x v=- n=mmv" },
            Case { what: "softmax_rows", run: Run::Here, lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 6 }],
                   decl: NEW,
                   call: |b| unsafe {
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.t("mask", F32, &[20, 11]));
                       softmax_rows(&b.r, x, mask, 0.0625, 6)
                   },
                   line: "softmax_rows p=0000803d06 d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "softmax_rows under mask rows of a wider tensor", run: Run::Here,
                   lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 6 }], decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[24, 12]);
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.rows("mask", all, &[20, 11], 96, 8));
                       softmax_rows(&b.r, x, mask, 0.0625, 6)
                   },
                   line: "softmax_rows p=0000803d06 d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "softmax_rows under one mask row of a wider tensor", run: Run::Here,
                   lks: &[Lk::SoftmaxRows { scale: 0.0625, per_mask: 60 }], decl: NEW,
                   call: |b| unsafe {
                       let all = b.t("all", F32, &[24, 3]);
                       let (x, mask) = (b.t("x", F32, &[16, 3, 4, 5]), b.rows("mask", all, &[20], 96, 8));
                       softmax_rows(&b.r, x, mask, 0.0625, 60)
                   },
                   line: "softmax_rows p=0000803d3c d=F32[16,3,4,5][4,64,192,768] s0=x s1=mask v=- n=softmax_rows" },
            Case { what: "cont of an f32 transpose", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[3, 8, 5]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "cont p=- d=F32[8,3,5,1][4,32,96,480] s0=xT v=- n=cont" },
            Case { what: "cont of an f32 permute of its last two dims", run: Run::Here, lks: &[Lk::Cont], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[8, 3, 5]);
                       let xp = b.r.permute(x, [0, 2, 1, 3]).expect("a permute");
                       let xp = b.label("xP", xp);
                       cont(&b.r, xp)
                   },
                   line: "cont p=- d=F32[8,5,3,1][4,32,160,480] s0=xP v=- n=cont" },
            Case { what: "cont of an f32 permute of its last two dims, one row a plane", run: Run::Here,
                   lks: &[Lk::Cont], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[8, 3]);
                       let xp = b.r.permute(x, [0, 2, 1, 3]).expect("a permute");
                       let xp = b.label("xP", xp);
                       cont(&b.r, xp)
                   },
                   line: "cont p=- d=F32[8,1,3,1][4,32,32,96] s0=xP v=- n=cont" },
            Case { what: "cont of an f32 transpose of four dims, a cast", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F32, &[3, 8, 5, 2]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F32[8,3,5,2][4,32,96,480] s0=xT v=- n=cast" },
            Case { what: "cont of an f16 transpose, a cast", run: Run::Here, lks: &[Lk::Copy], decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F16, &[3, 8, 5, 2]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F16[8,3,5,2][2,16,48,240] s0=xT v=- n=cast" },
            Case { what: "cont of an f16 transpose of three dims, a cast", run: Run::Here, lks: &[Lk::Copy],
                   decl: NEW,
                   call: |b| unsafe {
                       let x = b.t("x", F16, &[3, 8, 5]);
                       let xt = b.transposed("xT", x);
                       cont(&b.r, xt)
                   },
                   line: "copy p=- d=F16[8,3,5,1][2,16,48,240] s0=xT v=- n=cast" },
            Case { what: "concat_rows", run: Run::Here, lks: &[Lk::ConcatRows], decl: NEW,
                   call: |b| unsafe {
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
                   call: |b| unsafe {
                       let (g, u) = (b.t("g", F16, &[16, 3, 5, 2]), b.t("u", F16, &[16, 3, 5, 2]));
                       swiglu(&b.r, g, u, 7.0)
                   },
                   line: "swiglu p=0000e040 d=F16[16,3,5,2][2,32,96,480] s0=g s1=u v=- n=swiglu" },
            Case { what: "swiglu of f32", run: Run::Here, lks: &[Lk::Swiglu { limit: 7.0 }], decl: NEW,
                   call: |b| unsafe {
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

    /// exl3_rot over x of 256 columns in three dims more, `pre` and `post` given or not, f16 out or not
    unsafe fn rot(b: &mut Tensors, pre: bool, post: bool, f16: bool) -> Result<Tn, String> {
        let x = b.t("x", F32, &[256, 3, 5, 7]);
        let pre = if pre { Some(b.t("pre", F32, &[256])) } else { None };
        let post = if post { Some(b.t("post", F32, &[256])) } else { None };
        exl3_rot(&b.r, x, pre, post, f16)
    }

    /// exl3_moe_gemm over 7 experts' stacks of 192 inputs (12 k tiles), `nts` n tiles and `k16` 16K, 5 used of 3
    /// tokens, x of `per_token` rows a token (1 or the 5 used); ids padded as `linear_ids`'. exl3_moe_gemm2 (`v2`)
    /// takes K 2 and 3 and n tiles in 16s, exl3_moe_gemm any K and n tiles in 8s
    unsafe fn moe(b: &mut Tensors, per_token: i64, k16: i64, nts: i64, v2: bool) -> Result<Tn, String> {
        let (x, ids) = (b.t("x", F32, &[192, per_token, 3]), b.t("ids", I32, &[5, 3, 4]));
        let (trellis, suh, svh) = (b.t("trellis", I16, &[k16, nts, 12, 7]), b.t("suh", F32, &[192, 7]),
                                   b.t("svh", F32, &[16 * nts, 7]));
        exl3_moe_gemm(&b.r, x, ids, Exl3Stack::new(&b.r, trellis, suh, svh)?, v2)
    }

    /// hc_mix over `nt` tokens of 4 streams of `d`, its params 1e-6, 2e-5 and 20 iterations; base's 24 over two dims
    unsafe fn mix(b: &mut Tensors, d: i64, nt: i64) -> Result<Tn, String> {
        let (x, fnw) = (b.t("x", F32, &[d, 4, nt]), b.t("fn", F16, &[4 * d, 24]));
        let (scale, base) = (b.t("scale", F32, &[3]), b.t("base", F32, &[12, 2]));
        hc_mix(&b.r, x, fnw, scale, base, 1e-6, 2e-5, 20)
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
            ("copy", _) => {
                eff[1] = Eff::Out;
                (Out::Alias(1), DstEff::Full)
            }
            ("set_rows", _) => {
                eff[0] = Eff::OutPart;
                (Out::Alias(0), DstEff::Part)
            }
            ("kda_put", &Lk::KdaPut { restore, .. }) => {
                eff[0] = Eff::OutPart;
                (eff[1], eff[2]) = if restore { (Eff::OutPart, Eff::In) } else { (Eff::Order, Eff::Order) };
                (Out::New, DstEff::Unwritten)
            }
            ("kda_keep", _) => {
                eff[2] = Eff::Order;
                (Out::New, DstEff::Full)
            }
            ("exl3_linear" | "exl3_linear_ids", _) => {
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
            ("kda_win", _) => (Out::New, DstEff::Part),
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
            // the node the builder returns declares the case's, one it reads first (hc_mix's part, a cast) NEW's
            let decl = if node == t { case.decl } else { NEW };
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
        }
        if wrong.is_empty() { Ok(()) } else { Err(wrong.join("\n  ")) }
    }

    /// The builder a case's name begins with
    fn builder(what: &str) -> &str { what.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("") }

    /// The builders whose kernels take an index from a tensor's content and use it unchecked: they have a `# Safety`
    /// text, each with the conditions below, and no other builder has one. A builder that loses its rule leaves this
    /// list, and one that gets a rule enters it. The conditions are here word for word, since a wrong bound in a text
    /// is a caller's bad access: who changes one compares it with the kernel
    #[test]
    fn the_unchecked_indices_have_their_rules() {
        let rules: [(&str, &str); 13] = [
            ("embed_q8", "In every run, each of `ids` is a row of `table`: 0 <= id < vocab."),
            ("gather_rows", "In every run, each of `idx` is a row of `x`: 0 <= idx < n."),
            ("set_rows", "In every run, each of `idx` is a row of `a`: 0 <= idx < a's dim 1."),
            ("exl3_linear_ids", "In every run, each of `ids` is an expert of `w`: 0 <= id < `w.experts()`."),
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
        ];
        let (mut found, mut builders) = (Vec::new(), 0);
        for (f, text) in SOURCES.iter().filter(|(f, _)| f.starts_with("ops/")) {
            let mut doc: Vec<&str> = Vec::new();
            for l in text.lines() {
                if let Some(said) = l.strip_prefix("///") { doc.push(said.trim()); }
                if l.starts_with("///") || l.starts_with("#[") { continue; }
                if let Some(sig) = l.strip_prefix("pub unsafe fn ") {
                    // each is a builder, its first argument spelled as `roundtrip` looks for it
                    let (name, _) = sig.split_once("(ctx: &Rec, ").unwrap_or_else(|| panic!("{f}: {l}"));
                    builders += 1;
                    let rule = doc.iter().position(|l| *l == "# Safety").map(|k| doc[k + 1..].join(" "));
                    found.extend(rule.map(|rule| (name, rule)));
                }
                doc.clear();
            }
        }
        assert_eq!(builders, 52, "the builders read");
        assert_eq!(found.iter().map(|(f, _)| *f).collect::<Vec<_>>(), rules.map(|(f, _)| f), "who has a rule");
        for ((f, rule), (_, said)) in found.iter().zip(rules) {
            assert!(rule.contains(said), "{f}'s rule: {rule}\nnot as here: {said}");
        }
    }

    /// The experts' grouped GEMMs have no rule on their ids, since their kernels clamp each one where they read it: the
    /// three reads in the kernels' exl3.rs, as text. No test of this crate runs a kernel
    #[test]
    fn the_grouped_gemms_clamp_their_ids() {
        let kernels = include_str!("../../../kernels-rs/gpu/src/exl3.rs");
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
        let calls: [(&str, Call); 6] = [
            ("exl3::exl3_linear", |r, [x, _], c, w, _| unsafe { exl3_linear(r, x, w, c) }),
            ("exl3::exl3_linear_ids", |r, [x, ids], c, _, w| unsafe { exl3_linear_ids(r, x, ids, w, c) }),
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
        let refused = |what: &str| format!("{what}: weights or a Gu of another recording, or of this Rec before it was \
                                            cleared");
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
                              ([32, 32, 40], false), ([32, 32, 56], false), ([56, 56, 56], false)] {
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
        let all = ["exl3_dequant", "exl3_fold", "exl3_fold_t", "exl3_linear", "exl3_linear_ids", "exl3_moe_down",
                   "exl3_moe_gemm", "exl3_moe_gu"];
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
        for (bytes, want) in [((1 << 34) - 4, Some(u32::MAX)), ((1 << 34) + 80, None)] {
            assert_eq!(super::row_stride(F32, &[20, 2, 1, 1], &[4, bytes, 0, 0]), want, "rows {bytes} bytes apart");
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
            ("elem::softmax_rows", 1, "mask_stride", |b, m| unsafe {
                let x = b.t("x", F32, &[16, 3, 4, 5]);
                softmax_rows(&b.r, x, m, 0.0625, 6)
            }),
            ("norm::rms_norm", 0, "stride", |b, x| unsafe {
                let w = b.t("w", F32, &[20]);
                rms_norm(&b.r, x, w, 1e-6)
            }),
            ("norm::rms_norm", 0, "stride", |b, x| unsafe {
                let (w, gate) = (b.t("w", F32, &[20]), b.t("gate", F32, &b.r.d(x).ne));
                rms_norm_gate(&b.r, x, w, gate, 1e-6)
            }),
            ("norm::rms_norm_pair", 0, "s0", |b, x| unsafe {
                let (w, other) = (b.t("w", F32, &[20]), b.t("other", F32, &[20, 10]));
                rms_norm_pair(&b.r, x, w, other, w, 1e-6)
            }),
            ("norm::rms_norm_pair", 2, "s1", |b, x| unsafe {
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
            let made = unsafe {
                let x = b.t("x", F32, &[32, 4]);
                cast(&b.r, x, ty)
            };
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
            .filter_map(|l| l.strip_prefix("pub unsafe fn ")?.split_once("(ctx: ").map(|(f, _)| f)).collect();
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
