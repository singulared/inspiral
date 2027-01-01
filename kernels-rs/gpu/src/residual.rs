//! Qwen4's gated residual (`abi::gated_residual`): what a block reads from the stream between the layers, in two
//! kernels, and what it adds to it, in one. Three more are for a read whose products a library makes: with `down` for
//! the roots and the scales, they do all but the products.
//!
//! The norm of a branch needs the branch's sum of squares, which is there only after a pass over it. `down` makes that
//! pass and its products at once: a product with a branch is linear in the branch's scale, so the scale goes onto the
//! branch's sum of products. That also keeps the stream itself, whose size nothing bounds, out of f16: only the weights
//! are in it.
//!
//! For one token nearly all the time is the reading of the weights. So a wave reads whole rows, one after another, and
//! has 4 KiB of them under way at a time. On gfx1151 the 4 MiB of Qwen4's `down` then take 24 us, no longer than a
//! plain read of them; with all loads of a wave under way at once they take 36 us and more.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::arch::asm;
use core::array::from_fn;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::intrinsics::{fmaf32, sqrtf32};

use inspiral_kernel_abi::gated_residual::{row, BRANCHES, CHUNK, DOWN_ROWS, UP_ROWS, WRITE_BLOCK};

use crate::gpu::{opaque, sigmoid, sync_threads, warp_reduce_sum};

const B: usize = BRANCHES as usize;
const N: usize = DOWN_ROWS as usize;
const C: usize = CHUNK as usize;
/// The values that a wave takes in a step.
const STEP: usize = 32 * C;

/// K steps from input `at` on: the squares of R tokens, and their products with N rows of `w`, a row after another.
#[inline(always)]
unsafe fn steps<const R: usize, const K: usize>(x: [*const f32; R], norm: *const f16, w: *const f16, width: usize,
                                                at: usize, sums: &mut [[f32; N]; R], squares: &mut [f32; R]) {
    let ns: [[f16; C]; K] = from_fn(|k| unsafe { *norm.add(at + k * STEP).cast() });
    let mut vs: [[[f32; C]; K]; R] = from_fn(|t| from_fn(|k| unsafe { *x[t].add(at + k * STEP).cast() }));
    for t in 0..R {
        for k in 0..K {
            for i in 0..C {
                let x = vs[t][k][i];
                squares[t] = fmaf32(x, x, squares[t]);
                vs[t][k][i] = x * (ns[k][i] as f32 + 1.0);
            }
        }
    }
    for n in 0..N {
        in_order();
        let ws: [[f16; C]; K] = from_fn(|k| unsafe { *w.add(n * width + at + k * STEP).cast() });
        for t in 0..R {
            for k in 0..K {
                for i in 0..C { sums[t][n] = fmaf32(ws[k][i] as f32, vs[t][k][i], sums[t][n]); }
            }
        }
    }
}

/// The compiler moves no load over this, and by itself it puts the loads of all rows before the first row's sums. Sums
/// may still move down over it, as they do where a step is of 256 values: that costs time at a branch's end alone.
#[inline(always)]
fn in_order() { unsafe { asm!("", options(nostack, preserves_flags)) } }

/// 0, which the compiler takes for a value of each lane's own. An address with it is loaded into vector registers: for
/// several tokens the values that all lanes share are more than the scalar registers hold, and would be spilled.
#[inline(always)]
fn zero_of_a_lane() -> usize {
    let mut zero = 0u32;
    unsafe { asm!("; {0}", inout(vgpr32) zero, options(pure, nomem, nostack)) };
    zero as usize
}

/// `down` and `inject` for R tokens, and the branches' reciprocal roots: a wave has N rows, K steps of them at once.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn down<const R: usize, const K: usize>(x: *const f32, norm: *const f16, down: *const f16,
                                                   inject: *const f16, y: *mut f32, d: u32, rank: u32, nt: u32,
                                                   eps: f32) {
    let (lane, g, t0) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize * R);
    let row = row(rank, !inject.is_null()) as usize;
    let (d, rank, nt) = (d as usize, rank as usize, nt as usize);
    let width = B * d;
    let injects = g * N >= rank;
    let w = if injects { inject } else { unsafe { down.add(g * N * width) } };
    let w = if R > 1 { unsafe { w.add(zero_of_a_lane()) } } else { w };
    // tokens past nt repeat the last one
    let xs: [*const f32; R] = from_fn(|t| unsafe { x.add((t0 + t).min(nt - 1) * width) });
    let mut all = [[0f32; N]; R];
    for b in 0..B {
        let (mut sums, mut squares) = ([[0f32; N]; R], [0f32; R]);
        let (first, mut s) = (b * d + lane * C, 0);
        if K > 1 {
            while s + K * STEP <= d {
                unsafe { steps::<R, K>(xs, norm, w, width, first + s, &mut sums, &mut squares) };
                s += K * STEP;
            }
        }
        while s + lane * C < d {
            unsafe { steps::<R, 1>(xs, norm, w, width, first + s, &mut sums, &mut squares) };
            s += STEP;
        }
        for t in 0..R {
            let root = 1.0 / sqrtf32(warp_reduce_sum(squares[t]) / d as f32 + eps);
            for n in 0..N { all[t][n] = fmaf32(root, warp_reduce_sum(sums[t][n]), all[t][n]); }
            if g == 0 && lane == 0 && t0 + t < nt { unsafe { *y.add((t0 + t) * row + rank + b) = root }; }
        }
    }
    // every lane has all sums and writes one of them. Taken by a loop: an index that differs by lane would put `all`
    // into scratch memory or LDS
    let (t, n) = (lane / N, lane % N);
    if t >= R || t0 + t >= nt { return; }
    let mut v = 0f32;
    for i in 0..R * N {
        if i == lane { v = all[i / N][i % N] / B as f32; }
    }
    let y = unsafe { y.add((t0 + t) * row) };
    if injects {
        unsafe { *y.add(rank + B + n) = 2.0 * sigmoid(v) };
    } else {
        unsafe { *y.add(g * N + n) = v * sigmoid(v) };
    }
}

/// A block's input for R tokens: the block has UP_ROWS outputs, a row of `up` for each of their branches, and each of
/// its waves 32 of these rows, A at once. Then thread j has output j, for each fourth token.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn up<const R: usize, const A: usize>(x: *const f32, norm: *const f16, up: *const f16, low: *const f32,
                                                 y: *mut f32, d: u32, rank: u32, nt: u32, row: u32) {
    const O: usize = UP_ROWS as usize;
    let (d, rank, nt, row) = (d as usize, rank as usize, nt as usize, row as usize);
    let (tid, first) = (workitem_id_x() as usize, workgroup_id_x() as usize * O);
    let (wave, lane, t0) = (tid / 32, tid % 32, workgroup_id_y() as usize * R);
    // tokens past nt repeat the last one, outputs past d too
    let lows: [*const f32; R] = from_fn(|t| unsafe { low.add((t0 + t).min(nt - 1) * row) });
    // LDS: [branch][output][token]
    let gates = gpu_launch_sized_workgroup_mem::<f32>();
    let mut r = wave * 32;
    while r < wave * 32 + 32 {
        let ws: [*const f16; A] =
            from_fn(|a| unsafe { up.add(((r + a) / O * d + (first + (r + a) % O).min(d - 1)) * rank) });
        let mut sums = [[0f32; A]; R];
        let mut c = lane * C;
        while c < rank {
            let ws: [[f16; C]; A] = from_fn(|a| unsafe { *ws[a].add(c).cast() });
            let vs: [[f32; C]; R] = from_fn(|t| unsafe { *lows[t].add(c).cast() });
            for t in 0..R {
                for a in 0..A {
                    for i in 0..C { sums[t][a] = fmaf32(ws[a][i] as f32, vs[t][i], sums[t][a]); }
                }
            }
            c += STEP;
        }
        for t in 0..R {
            for a in 0..A {
                let sum = warp_reduce_sum(sums[t][a]);
                if lane == 0 { unsafe { *gates.add((r + a) * R + t) = sum }; }
            }
        }
        r += A;
    }
    sync_threads();
    let (j, mut t) = (first + tid % O, tid / O);
    if j >= d { return; }
    let ns: [f32; B] = from_fn(|b| unsafe { *norm.add(b * d + j) } as f32 + 1.0);
    while t < R && t0 + t < nt {
        let (x, roots) = unsafe { (x.add((t0 + t) * B * d + j), low.add((t0 + t) * row + rank)) };
        let mut sum = 0f32;
        for b in 0..B {
            let n = unsafe { *x.add(b * d) * *roots.add(b) } * ns[b];
            sum += sigmoid(unsafe { *gates.add((b * O + tid % O) * R + t) }) * n;
        }
        unsafe { *y.add((t0 + t) * d + j) = sum / B as f32 };
        t += B;
    }
}

/// The stream after the block: a value of one branch of one token for each thread.
#[inline(always)]
pub unsafe fn write(x: *const f32, reads: *const f32, out: *const f32, y: *mut f32, d: u32, row: u32) {
    let (d, row) = (d as usize, row as usize);
    let i = workgroup_id_x() as usize * WRITE_BLOCK as usize + workitem_id_x() as usize;
    let (b, t) = (workgroup_id_y() as usize, workgroup_id_z() as usize);
    if i >= d { return; }
    let at = (t * B + b) * d + i;
    let scale = unsafe { *reads.add(t * row + row - B + b) };
    unsafe { *y.add(at) = *x.add(at) + scale * *out.add(t * d + i) };
}

/// The value of a thread: its place in a row of `len`, or None past the end.
#[inline(always)]
fn value(len: u32) -> Option<usize> {
    let i = workgroup_id_x() as usize * WRITE_BLOCK as usize + workitem_id_x() as usize;
    (i < len as usize).then_some(i)
}

/// The normed stream in f16, for a library's product with `down`.
#[inline(always)]
pub unsafe fn wide(x: *const f32, norm: *const f16, reads: *const f32, y: *mut f16, d: u32, row: u32) {
    let Some(i) = value(d) else { return };
    let (b, t, d) = (workgroup_id_y() as usize, workgroup_id_z() as usize, d as usize);
    let at = (t * B + b) * d + i;
    let n = unsafe { *x.add(at) * *reads.add(t * row as usize + b) * (*norm.add(b * d + i) as f32 + 1.0) };
    unsafe { *y.add(at) = opaque(n) as f16 };
}

/// `down`'s products into what `up` multiplies, in f16.
#[inline(always)]
pub unsafe fn low(x: *const f32, y: *mut f16, rank: u32) {
    let Some(i) = value(rank) else { return };
    let at = workgroup_id_y() as usize * rank as usize + i;
    let v = unsafe { *x.add(at) } / B as f32;
    unsafe { *y.add(at) = opaque(v * sigmoid(v)) as f16 };
}

/// A block's input from `up`'s products: an output of one token for each thread, summed as `up` sums it.
#[inline(always)]
pub unsafe fn gates(x: *const f32, norm: *const f16, gates: *const f32, reads: *const f32, y: *mut f32, d: u32,
                    row: u32) {
    let Some(j) = value(d) else { return };
    let (t, d) = (workgroup_id_y() as usize, d as usize);
    let mut sum = 0f32;
    for b in 0..B {
        let (at, root) = ((t * B + b) * d + j, unsafe { *reads.add(t * row as usize + b) });
        let n = unsafe { *x.add(at) * root * (*norm.add(b * d + j) as f32 + 1.0) };
        sum += sigmoid(unsafe { *gates.add(at) }) * n;
    }
    unsafe { *y.add(t * d + j) = sum / B as f32 };
}
