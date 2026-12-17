// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The elementwise chains: ggml's ops on one element in ggml's order, each result rounded to f32 as ggml's own kernel
//! rounds it, so the chain is ggml's bit for bit in one launch instead of one per op.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;

use core::intrinsics::fmaf32;

use crate::gpu::{block_reduce_sum, expf, fmaxf, opaque, sigmoid, sync_threads, warp_reduce_max};
use inspiral_kernel_abi as abi;

/// KDA's gates (the graph builder's KDA block). The decay gate: ggml's add(dt_bias), mul(a per head), scale(−1),
/// sigmoid, scale(lower); ggml's scale is `s · x + 0` on the device (one rounding, and −0 becomes +0), so the `+ 0.0`
/// stays; its sigmoid is `gpu::sigmoid`. Past it, beta: ggml's sigmoid of fgb's beta columns, read in place.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn kda_gate(x: *const f32, dt_bias: *const f32, a: *const f32, y: *mut f32, n: u32, d_inner: u32, head_dim: u32,
                       lower: f32, b: *const f32, b_stride: u32, n_head: u32, nb: u32) {
    let i = workgroup_id_x() * abi::kda_gate::BLOCK + workitem_id_x();
    if i >= n {
        let j = i - n;
        if j < nb {
            let src = (j / n_head) as usize * b_stride as usize + (j % n_head) as usize;
            unsafe { *y.add(i as usize) = sigmoid(*b.add(src)) };
        }
        return;
    }
    let c = i % d_inner;
    let t = unsafe { (*x.add(i as usize) + *dt_bias.add(c as usize)) * *a.add((c / head_dim) as usize) };
    let t = -1.0 * t + 0.0;
    unsafe { *y.add(i as usize) = lower * sigmoid(t) + 0.0 };
}

/// An element as ggml's casts load and store it: f16 → f32 exactly, f32 → f16 rounded to nearest even from a value
/// already rounded to f32 (`gpu::opaque`).
pub trait Elem: Copy {
    fn get(self) -> f32;
    fn put(v: f32) -> Self;
}

impl Elem for f32 {
    #[inline(always)]
    fn get(self) -> f32 { self }
    #[inline(always)]
    fn put(v: f32) -> f32 { v }
}

impl Elem for f16 {
    #[inline(always)]
    fn get(self) -> f32 { self as f32 }
    #[inline(always)]
    fn put(v: f32) -> f16 { opaque(v) as f16 }
}

/// ggml's clamped SwiGLU (`ggml_cuda_op_swiglu_clamp_single`): silu(min(g, L)) · clamp(u, −L, L), silu as
/// `g / (1 + expf(−g))` with the device's precise exp.
#[inline(always)]
pub unsafe fn swiglu<T: Elem>(g: *const T, u: *const T, y: *mut T, n: u32, limit: f32) {
    let i = (workgroup_id_x() * abi::swiglu::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (gv, uv) = unsafe { ((*g.add(i)).get().min(limit), (*u.add(i)).get().min(limit).max(-limit)) };
    unsafe { *y.add(i) = T::put(gv / (1.0 + expf(-gv)) * uv) };
}

/// ggml's get_rows on a Q8_0 table (its dequant `float(q) · float(d)`, exact in f32), each row written `copies` times (the
/// embedding into the mHC streams, ggml's get_rows then repeat): y[c, s, t] = table[ids[t]][c]. Block (column chunk, row).
#[inline(always)]
pub unsafe fn embed_q8(table: *const u8, row_bytes: u32, ids: *const i32, y: *mut f32, d: u32, copies: u32) {
    let (c, t) = ((workgroup_id_x() * abi::embed_q8::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize);
    if c >= d as usize { return; }
    let blk = unsafe { table.add(*ids.add(t) as usize * row_bytes as usize + (c / 32) * 34) };
    let scale = f16::from_bits(unsafe { u16::from_le_bytes([*blk, *blk.add(1)]) }) as f32;
    let v = unsafe { *(blk.add(2 + c % 32) as *const i8) } as f32 * scale;
    let (d, copies) = (d as usize, copies as usize);
    for s in 0..copies {
        unsafe { *y.add((t * copies + s) * d + c) = v };
    }
}

/// The mean over the mHC streams that ends the model: ggml's adds of the stream views in order, then its scale by
/// 1/hc as `s · x + 0`. x [d, hc, rows] contiguous, y [d, rows].
#[inline(always)]
pub unsafe fn hc_mean(x: *const f32, y: *mut f32, d: u32, hc: u32, n: u32, inv: f32) {
    let i = (workgroup_id_x() * abi::hc_mean::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (d, hc) = (d as usize, hc as usize);
    let x = unsafe { x.add((i / d) * hc * d + i % d) };
    let mut acc = unsafe { *x };
    for s in 1..hc {
        acc = acc + unsafe { *x.add(s * d) };
    }
    unsafe { *y.add(i) = inv * acc + 0.0 };
}

/// ggml's add of two f32 tensors of one shape, contiguous.
#[inline(always)]
pub unsafe fn add(a: *const f32, b: *const f32, y: *mut f32, n: u32) {
    let i = (workgroup_id_x() * abi::add_f32::BLOCK + workitem_id_x()) as usize;
    if i < n as usize { unsafe { *y.add(i) = *a.add(i) + *b.add(i) }; }
}

/// ggml's get_rows on f32 (a copy): y[c, r] = x[c, idx[r]], x's rows `stride` floats apart. Block (column chunk, row).
#[inline(always)]
pub unsafe fn gather_rows<T: Elem>(x: *const T, idx: *const i32, y: *mut f32, d: u32, stride: u32) {
    let (c, r) = ((workgroup_id_x() * abi::gather_rows::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize);
    if c < d as usize { unsafe { *y.add(r * d as usize + c) = (*x.add(*idx.add(r) as usize * stride as usize + c)).get() }; }
}

/// ggml's mHC post (dsv4-hc.cu `dsv4_hc_post_f32`): y[i, s, t] = x[i, t] · post[s, t] + Σ_r res[i, r, t] · comb[s, r, t], the
/// first product rounded on its own, then one FMA per source stream in order (hipcc contracts the `+=`). x is the layer's
/// output in its own type (f16 straight from a dense GEMM: ggml's cast to f32 is exact); y [d, hc, rows] contiguous.
/// One element per thread.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_post<T: Elem>(x: *const T, sx1: u32, res: *const f32, sr1: u32, sr2: u32, post: *const f32, sp0: u32, sp1: u32,
                               comb: *const f32, sc0: u32, sc1: u32, sc2: u32, y: *mut f32, d: u32, hc: u32, n: u32) {
    let i = (workgroup_id_x() * abi::hc_post::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (d, hc) = (d as usize, hc as usize);
    let (i0, s, t) = (i % d, (i / d) % hc, i / (d * hc));
    let mut sum = unsafe { (*x.add(i0 + t * sx1 as usize)).get() * *post.add(s * sp0 as usize + t * sp1 as usize) };
    for r in 0..hc {
        let (rv, cv) = unsafe { (*res.add(i0 + r * sr1 as usize + t * sr2 as usize),
                                 *comb.add(s * sc0 as usize + r * sc1 as usize + t * sc2 as usize)) };
        sum = fmaf32(rv, cv, sum);
    }
    unsafe { *y.add(i) = sum };
}

/// One input of KDA's convolution window as ggml's concat of the state and the transposed q|k|v lays it out: position p
/// of channel c is the stored state's column p below 3, else token p − 3 of q|k|v (its own type, exact to f32).
#[inline(always)]
unsafe fn conv_at<T: Elem>(qkv: *const T, state: *const f32, ch: usize, c: usize, p: usize) -> f32 {
    if p < 3 { unsafe { *state.add(c * 3 + p) } } else { unsafe { (*qkv.add((p - 3) * ch + c)).get() } }
}

/// ggml's causal depthwise convolution over KDA's q|k|v with its fused silu (ssm-conv.cu, d_conv 4): for token t and
/// channel c, s = fma(x[t], w[0], +0), then fma over the next three taps, then +0 (the absent bias, as `b + s`), then
/// s / (1 + expf(−s)). The window is read in place: the stored state for the first three positions, q|k|v (channel
/// fastest, as the GEMM wrote it) after, so ggml's cast, transposing concat and copy into a window never happen. Block
/// (channel chunk, token).
#[inline(always)]
pub unsafe fn kda_conv<T: Elem>(qkv: *const T, state: *const f32, w: *const f32, y: *mut f32, ch: u32) {
    let (c, t) = ((workgroup_id_x() * abi::kda_conv::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize);
    let ch = ch as usize;
    if c >= ch { return; }
    let w = unsafe { w.add(c * 4) };
    let x = |j: usize| unsafe { conv_at(qkv, state, ch, c, t + j) };
    let mut s = fmaf32(x(0), unsafe { *w }, 0.0);
    for j in 1..4 {
        s = fmaf32(x(j), unsafe { *w.add(j) }, s);
    }
    let s = 0.0 + s;
    unsafe { *y.add(t * ch + c) = s / (1.0 + expf(-s)) };
}

/// `kda_conv` over a gathered window (the batched decode's, from `kda_win`): win [4, ch, rows], the same arithmetic as
/// ggml's short-sequence kernel on a one-token sequence (its taps in order, from +0; then +0; then the silu).
#[inline(always)]
pub unsafe fn kda_conv_win(win: *const f32, w: *const f32, y: *mut f32, ch: u32) {
    let (c, t) = ((workgroup_id_x() * abi::kda_conv::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize);
    let ch = ch as usize;
    if c >= ch { return; }
    let (w, x) = unsafe { (w.add(c * 4), win.add((t * ch + c) * 4)) };
    let mut s = fmaf32(unsafe { *x }, unsafe { *w }, 0.0);
    for j in 1..4 {
        s = fmaf32(unsafe { *x.add(j) }, unsafe { *w.add(j) }, s);
    }
    let s = 0.0 + s;
    unsafe { *y.add(t * ch + c) = s / (1.0 + expf(-s)) };
}

/// The conv state to keep: the window's three positions from `end` (ggml's view of its concat, `nt − slot` for a store
/// that undoes `slot` tokens), [3, ch] as the cache holds it. One channel per thread.
#[inline(always)]
pub unsafe fn kda_keep<T: Elem>(qkv: *const T, state: *const f32, y: *mut f32, ch: u32, end: u32) {
    let c = (workgroup_id_x() * abi::kda_conv::BLOCK + workitem_id_x()) as usize;
    let ch = ch as usize;
    if c >= ch { return; }
    for k in 0..3 {
        unsafe { *y.add(c * 3 + k) = conv_at(qkv, state, ch, c, end as usize + k) };
    }
}

/// The DSA indexer's key pooling (the graph builder's `indexer_writes`), ggml's chain for a pool of KP = 4 cached rows
/// bit for bit: logit = gate + ape; ggml's soft_max over the four (x · 1 + 0, the max, expf(x − max), their sum as its
/// 32-lane butterfly leaves it, (e0 + e2) + (e1 + e3), times the sum's reciprocal); its mul by the keys; its sum_rows
/// the same way, each term first added to 0. key and gate are the f16 caches (rows `row` halves apart, read at
/// `cells`), ape F32 [hd, KP]; y [hd, pools]. One (channel, pool) per thread.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn indexer_pool(key: *const f16, gate: *const f16, row: u32, ape: *const f32, cells: *const i32, y: *mut f32, hd: u32, n: u32) {
    const KP: usize = abi::indexer_pool::KP as usize;
    let i = (workgroup_id_x() * abi::indexer_pool::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let hd = hd as usize;
    let (ch, pool) = (i % hd, i / hd);
    let (mut v, mut k) = ([0f32; KP], [0f32; KP]);
    for j in 0..KP {
        let at = unsafe { *cells.add(pool * KP + j) } as usize * row as usize + ch;
        k[j] = unsafe { *key.add(at) } as f32;
        v[j] = (unsafe { *gate.add(at) } as f32 + unsafe { *ape.add(j * hd + ch) }) * 1.0 + 0.0;
    }
    let m = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    let mut e = [0f32; KP];
    for j in 0..KP {
        e[j] = expf(v[j] - m);
    }
    let inv = 1.0 / ((e[0] + e[2]) + (e[1] + e[3]));
    let mut a = [0f32; KP];
    for j in 0..KP {
        a[j] = 0.0 + e[j] * inv * k[j];
    }
    unsafe { *y.add(i) = (a[0] + a[2]) + (a[1] + a[3]) };
}

/// The sparse selection's expansion (the graph builder's `expand`), ggml's chain bit for bit: slot k of query t is
/// member k mod kpool of pool sel[t, k / kpool] (its cell, plus the query's slot base `cbase[t]` through f32 as ggml
/// adds it, null for none; and its position) or, past the pools, the query's own tail; visible iff
/// fma(−1, position − pos[t], 0.5) > 0 (ggml's sub, scale_bias and step, exact on integer positions). MODE 0 writes
/// the cells (I32), 1 the mask (log of visible: 0 or −inf), 2 visible. Block (slot chunk, query).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn sel_expand<const MODE: u32>(sel: *const i32, pc_i: *const i32, cbase: *const f32, pc_f: *const f32, tail_i: *const i32,
                                          tail_f: *const f32, pos: *const f32, out: *mut u32, select_k: u32, kpool: u32) {
    let (k, t) = ((workgroup_id_x() * abi::sel_expand::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize);
    let (sk, kp) = (select_k as usize, kpool as usize);
    let (pooled, n_tail) = (sk * kp, kp - 1);
    if k >= pooled + n_tail { return; }
    let (cell, cellf) = if k < pooled {
        let at = unsafe { *sel.add(t * sk + k / kp) } as usize * kp + k % kp;
        let ci = unsafe { *pc_i.add(at) };
        let ci = if cbase.is_null() { ci } else { (ci as f32 + unsafe { *cbase.add(t) }) as i32 };
        (ci, unsafe { *pc_f.add(at) })
    } else {
        let j = t * n_tail + (k - pooled);
        unsafe { (*tail_i.add(j), *tail_f.add(j)) }
    };
    let visible = if fmaf32(-1.0, cellf - unsafe { *pos.add(t) }, 0.5) > 0.0 { 1.0f32 } else { 0.0 };
    let word = match MODE {
        0 => cell as u32,
        1 => (if visible == 1.0 { 0.0f32 } else { f32::NEG_INFINITY }).to_bits(),
        _ => visible.to_bits(),
    };
    unsafe { *out.add(t * (pooled + n_tail) + k) = word };
}

/// ggml's soft_max_ext (softmax.cu `soft_max_f32<true, 0, 0>`: no column template, 1024 threads a row) bit for bit, a row
/// of `ncols` per block, thread t owning columns t, t + 1024, ...: val = fma(x, scale, mask) (hipcc's contraction; the
/// slope is 1 without ALiBi), the block max, expf(val − max) summed over the thread's columns in order, the block sum,
/// then val · (1 / sum). Row r reads mask row r / `per_mask` (`mask_stride` floats apart): the decode attention's
/// scores [cells, heads, tokens] take their token's mask row in place, where ggml permutes so its mask broadcasts.
#[inline(always)]
pub unsafe fn softmax_rows(x: *const f32, mask: *const f32, y: *mut f32, ncols: u32, per_mask: u32, mask_stride: u32, scale: f32) {
    const B: usize = abi::softmax_rows::BLOCK as usize;
    const CPT: usize = abi::softmax_rows::MAX_COLS as usize / B;
    let (r, tid, n) = (workgroup_id_x() as usize, workitem_id_x() as usize, ncols as usize);
    let (x, y) = unsafe { (x.add(r * n), y.add(r * n)) };
    let mask = unsafe { mask.add((r / per_mask as usize) * mask_stride as usize) };
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    let mut v = [0f32; CPT];
    let mut m = f32::NEG_INFINITY;
    for (j, vj) in v.iter_mut().enumerate() {
        let c = tid + j * B;
        if c < n {
            *vj = fmaf32(unsafe { *x.add(c) }, scale, unsafe { *mask.add(c) });
            m = fmaxf(m, *vj);
        }
    }
    // ggml's block_reduce<MAX>: each wave's butterfly, the wave maxima through LDS, the butterfly again
    let m = warp_reduce_max(m);
    if tid % 32 == 0 { unsafe { *lds.add(tid / 32) = m }; }
    sync_threads();
    let m = warp_reduce_max(if tid % 32 < B / 32 { unsafe { *lds.add(tid % 32) } } else { f32::NEG_INFINITY });
    let mut s = 0f32;
    for (j, vj) in v.iter_mut().enumerate() {
        if tid + j * B < n {
            *vj = expf(*vj - m);
            s = s + *vj;
        }
    }
    // the sum through its own LDS words, so no wave writes them while another still reads the maxima
    let s = unsafe { block_reduce_sum::<B>(s, lds.add(32)) };
    let inv = 1.0 / s;
    for (j, vj) in v.iter().enumerate() {
        let c = tid + j * B;
        if c < n { unsafe { *y.add(c) = *vj * inv }; }
    }
}

/// A copy in another order (ggml's cont of a permute): y [n0, n1, n2] contiguous from x at strides (s0, s1, s2) floats.
/// Block (chunk of n0, i1, i2).
#[inline(always)]
pub unsafe fn permute3(x: *const f32, y: *mut f32, n0: u32, n1: u32, s0: u32, s1: u32, s2: u32) {
    let (i0, i1, i2) = ((workgroup_id_x() * abi::permute3::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize,
                        workgroup_id_z() as usize);
    if i0 >= n0 as usize { return; }
    unsafe { *y.add((i2 * n1 as usize + i1) * n0 as usize + i0) = *x.add(i0 * s0 as usize + i1 * s1 as usize + i2 * s2 as usize) };
}

/// The flat index i of a shape, dimension 0 fastest, as offsets at strides.
#[inline(always)]
fn at4(i: usize, ne: [u32; 4], s: [u32; 4]) -> usize {
    let (i0, r) = (i % ne[0] as usize, i / ne[0] as usize);
    let (i1, r) = (r % ne[1] as usize, r / ne[1] as usize);
    let (i2, i3) = (r % ne[2] as usize, r / ne[2] as usize);
    i0 * s[0] as usize + i1 * s[1] as usize + i2 * s[2] as usize + i3 * s[3] as usize
}

/// One element of ggml's cpy (cont, cast): read as f32 (an f16 widened, exact), written as f32 or rounded to f16.
#[inline(always)]
pub unsafe fn copy<const XH: bool, const YH: bool>(x: *const u8, y: *mut u8, nx: [u32; 4], sx: [u32; 4], ny: [u32; 4], sy: [u32; 4]) {
    let i = (workgroup_id_x() * abi::copy::BLOCK + workitem_id_x()) as usize;
    if i >= nx.iter().map(|&v| v as usize).product::<usize>() { return; }
    let (ox, oy) = (at4(i, nx, sx), at4(i, ny, sy));
    let v = if XH { unsafe { *x.cast::<f16>().add(ox) as f32 } } else { unsafe { *x.cast::<f32>().add(ox) } };
    if YH { unsafe { *y.cast::<f16>().add(oy) = v as f16 } } else { unsafe { *y.cast::<f32>().add(oy) = v } }
}

/// One element of ggml's set_rows (set-rows.cu `k_set_rows`): x's (i0, i1, i2, i3) to row idx[i1, i2 % ni1, i3 % ni2]
/// of y at (i2, i3), converted alone.
#[inline(always)]
pub unsafe fn set_rows<const YH: bool, const I64: bool>(x: *const f32, idx: *const u8, y: *mut u8, n: [u32; 4], sx: [u32; 3],
                                                        ni: [u32; 2], si: [u32; 3], sy: [u32; 3]) {
    let i = (workgroup_id_x() * abi::copy::BLOCK + workitem_id_x()) as usize;
    if i >= n.iter().map(|&v| v as usize).product::<usize>() { return; }
    let (i0, r) = (i % n[0] as usize, i / n[0] as usize);
    let (i1, r) = (r % n[1] as usize, r / n[1] as usize);
    let (i2, i3) = (r % n[2] as usize, r / n[2] as usize);
    let at = i1 * si[0] as usize + (i2 % ni[0] as usize) * si[1] as usize + (i3 % ni[1] as usize) * si[2] as usize;
    let row = if I64 { unsafe { *idx.cast::<i64>().add(at) as usize } } else { unsafe { *idx.cast::<i32>().add(at) as usize } };
    let v = unsafe { *x.add(i0 + i1 * sx[0] as usize + i2 * sx[1] as usize + i3 * sx[2] as usize) };
    let oy = i0 + row * sy[0] as usize + i2 * sy[1] as usize + i3 * sy[2] as usize;
    if YH { unsafe { *y.cast::<f16>().add(oy) = v as f16 } } else { unsafe { *y.cast::<f32>().add(oy) = v } }
}

/// ggml's scale, y = fma(s, x, b).
#[inline(always)]
pub unsafe fn scale(x: *const f32, y: *mut f32, s: f32, b: f32, n: u32) {
    let i = (workgroup_id_x() * abi::copy::BLOCK + workitem_id_x()) as usize;
    if i < n as usize { unsafe { *y.add(i) = fmaf32(s, *x.add(i), b) } };
}

/// `permute3` into f16: the conversion alone, round to nearest even, so ggml's `convert_nc` bit for bit.
#[inline(always)]
pub unsafe fn permute3_h(x: *const f32, y: *mut f16, n0: u32, n1: u32, s0: u32, s1: u32, s2: u32) {
    let (i0, i1, i2) = ((workgroup_id_x() * abi::permute3_h::BLOCK + workitem_id_x()) as usize, workgroup_id_y() as usize,
                        workgroup_id_z() as usize);
    if i0 >= n0 as usize { return; }
    unsafe { *y.add((i2 * n1 as usize + i1) * n0 as usize + i0) = *x.add(i0 * s0 as usize + i1 * s1 as usize + i2 * s2 as usize) as f16 };
}

/// n f16 into f32 (every f16 is an f32: exact).
#[inline(always)]
pub unsafe fn widen_h(x: *const f16, y: *mut f32, n: u32) {
    let i = (workgroup_id_x() * abi::permute3_h::BLOCK + workitem_id_x()) as usize;
    if i < n as usize { unsafe { *y.add(i) = *x.add(i) as f32 } };
}

/// A transpose per batch through LDS tiles (both the read and the write coalesced): x [a, b, batch] contiguous into y
/// [b, a, batch]. Block (tile of b, tile of a, batch), TILE x 8 threads, each moving TILE / 8 elements a way.
#[inline(always)]
pub unsafe fn transpose(x: *const f32, y: *mut f32, a: u32, b: u32) {
    const T: usize = abi::transpose::TILE as usize;
    const ROWS: usize = abi::transpose::BLOCK as usize / T;
    let (tb, ta, z) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let (tid, a, b) = (workitem_id_x() as usize, a as usize, b as usize);
    let (tx, ty) = (tid % T, tid / T);
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    let (x, y) = unsafe { (x.add(z * a * b), y.add(z * a * b)) };
    // read: x's rows (along a) by the tile's b index, x[i_a + i_b * a]
    let mut r = ty;
    while r < T {
        let (ia, ib) = (ta * T + tx, tb * T + r);
        if ia < a && ib < b { unsafe { *lds.add(r * (T + 1) + tx) = *x.add(ib * a + ia) }; }
        r += ROWS;
    }
    sync_threads();
    // write: y's rows (along b) by the tile's a index, y[i_b + i_a * b]
    let mut r = ty;
    while r < T {
        let (ib, ia) = (tb * T + tx, ta * T + r);
        if ia < a && ib < b { unsafe { *y.add(ia * b + ib) = *lds.add(tx * (T + 1) + r) }; }
        r += ROWS;
    }
}
