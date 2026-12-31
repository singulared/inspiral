// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! ggml's `rms_norm` with its weight fused (norm.cu `rms_norm_f32<B, true>`), bit for bit.
//! Per thread the squares of its columns (stride B) in one FMA chain, `block_reduce_sum`, the mean by a correctly rounded
//! division, ROCm's `rsqrtf`, then (scale · x) · w; B is ggml's, 256 below 1024 columns, else 1024 (ROCm 10's ISA).
//! GATE adds KDA's output gate: ggml's fused sigmoid·mul (`unary_gated_op_kernel`), sigmoid(g) · ((scale · x) · w).

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;

use crate::gpu::{block_reduce_sum, fmaxf, rsqrtf, sigmoid, warp_reduce_sum};

/// One row per block: y[row] (contiguous, ncols) = rms_norm(x[row · stride ..]) ⊙ w, with GATE ⊙ sigmoid(g[row]) (g
/// contiguous like y).
#[inline(always)]
pub unsafe fn rms_norm<const B: usize, const GATE: bool>(x: *const f32, w: *const f32, g: *const f32, y: *mut f32, ncols: u32,
                                                          stride: u32, eps: f32) {
    let (row, n) = (workgroup_id_x() as usize, ncols as usize);
    unsafe { rms_norm_row::<B, GATE>(x.add(row * stride as usize), w, g.wrapping_add(row * n), y.add(row * n), ncols, eps) }
}

/// NextN's front: rms_norm(x0)·w0 and rms_norm(x1)·w1 side by side in one row of y [2 · ncols] (ggml's two norms and the
/// concat of them), block (row, part); x0 and x1 rows at their strides.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rms_norm_pair<const B: usize>(x0: *const f32, w0: *const f32, x1: *const f32, w1: *const f32, y: *mut f32, ncols: u32,
                                            s0: u32, s1: u32, eps: f32) {
    let (row, part, n) = (workgroup_id_x() as usize, workgroup_id_y() as usize, ncols as usize);
    let (x, w) = if part == 0 { (unsafe { x0.add(row * s0 as usize) }, w0) } else { (unsafe { x1.add(row * s1 as usize) }, w1) };
    unsafe { rms_norm_row::<B, false>(x, w, core::ptr::null(), y.add(row * 2 * n + part * n), ncols, eps) }
}

/// One row: y = rms_norm(x) ⊙ w (⊙ sigmoid(g) with GATE), x, g and y at that row.
#[inline(always)]
unsafe fn rms_norm_row<const B: usize, const GATE: bool>(x: *const f32, w: *const f32, g: *const f32, y: *mut f32, ncols: u32, eps: f32) {
    let (tid, n) = (workitem_id_x() as usize, ncols as usize);
    let mut s = 0f32;
    let mut c = tid;
    while c < n {
        let v = unsafe { *x.add(c) };
        s = fmaf32(v, v, s);
        c += B;
    }
    let s = unsafe { block_reduce_sum::<B>(s, gpu_launch_sized_workgroup_mem::<f32>()) };
    let scale = rsqrtf(s / ncols as f32 + eps);
    let mut c = tid;
    while c < n {
        let v = unsafe { scale * *x.add(c) * *w.add(c) };
        unsafe { *y.add(c) = if GATE { sigmoid(*g.add(c)) * v } else { v } };
        c += B;
    }
}

/// ggml's l2_norm (norm.cu `l2_norm_f32<32>`, fewer than 1024 columns): one wave per row, its squares in one FMA chain
/// over the lane's columns (stride 32), the wave's butterfly, scale = rsqrtf(fmaxf(sum, eps²)), y = scale · x. The grid is
/// ggml's (row, channel, sample), each with its stride into x; y contiguous in that order.
/// With ADD the scale is rsqrtf(sum + eps), Gated DeltaNet's: this project's own form of the same loop.
#[inline(always)]
pub unsafe fn l2_norm<const ADD: bool>(x: *const f32, y: *mut f32, ncols: u32, nrows: u32, nchannels: u32, s_row: u32,
                                       s_channel: u32, s_sample: u32, eps: f32) {
    let (row, channel, sample) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let (tid, n) = (workitem_id_x() as usize, ncols as usize);
    let x = unsafe { x.add(sample * s_sample as usize + channel * s_channel as usize + row * s_row as usize) };
    let y = unsafe { y.add(((sample * nchannels as usize + channel) * nrows as usize + row) * n) };
    let mut s = 0f32;
    let mut c = tid;
    while c < n {
        let v = unsafe { *x.add(c) };
        s = fmaf32(v, v, s);
        c += 32;
    }
    let s = warp_reduce_sum(s);
    let scale = rsqrtf(if ADD { s + eps } else { fmaxf(s, eps * eps) });
    let mut c = tid;
    while c < n {
        unsafe { *y.add(c) = scale * *x.add(c) };
        c += 32;
    }
}

/// ggml's norm (norm.cu `norm_f32<32>`, fewer than 1024 columns) and the mul by w and add of b after it: one wave per row,
/// the lane's sum (adds) and squares (an FMA chain) over its columns (stride 32), each butterflied, mean = Σ/n,
/// var = fma(−mean, mean, Σx²/n) (hipcc contracts it), rsqrtf(var + eps), then ((x − mean) · inv) · w + b, three
/// roundings as ggml's three kernels. Grid and strides as `l2_norm`'s.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn layer_norm(x: *const f32, w: *const f32, b: *const f32, y: *mut f32, ncols: u32, nrows: u32, nchannels: u32, s_row: u32,
                         s_channel: u32, s_sample: u32, eps: f32) {
    let (row, channel, sample) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let (tid, n) = (workitem_id_x() as usize, ncols as usize);
    let x = unsafe { x.add(sample * s_sample as usize + channel * s_channel as usize + row * s_row as usize) };
    let y = unsafe { y.add(((sample * nchannels as usize + channel) * nrows as usize + row) * n) };
    let (mut s, mut q) = (0f32, 0f32);
    let mut c = tid;
    while c < n {
        let v = unsafe { *x.add(c) };
        s += v;
        q = fmaf32(v, v, q);
        c += 32;
    }
    let (s, q) = (warp_reduce_sum(s), warp_reduce_sum(q));
    let mean = s / ncols as f32;
    let var = fmaf32(-mean, mean, q / ncols as f32);
    let inv = rsqrtf(var + eps);
    let mut c = tid;
    while c < n {
        unsafe { *y.add(c) = (*x.add(c) - mean) * inv * *w.add(c) + *b.add(c) };
        c += 32;
    }
}
