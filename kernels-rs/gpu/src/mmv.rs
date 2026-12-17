// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! ggml's `mul_mat_vec_f` (mmvf.cu), the decode product of a small F16 or F32 weight at most `abi::mmv::MAX_COLS`
//! columns, bit for bit. Block (row, channel) dots one weight row with each column; its threads stride over the row's
//! pairs by the block size ggml chose (from the row length alone, so a column's sums do not depend on how many columns
//! the launch has); an F16 weight multiplies the column rounded to half2 in one packed fma per pair and adds the two
//! halves in f32, an F32 weight takes two fmas; then ggml's reduction: each wave's butterfly, the wave sums through LDS
//! (zeros past the last wave), the butterfly again.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workitem_id_x};
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::intrinsics::simd::simd_fma;
use core::mem::transmute;

use inspiral_kernel_abi::mmv::MAX_COLS;

use crate::gpu::{dispatch, sync_threads, warp_reduce_sum};

#[repr(simd)]
#[derive(Clone, Copy)]
struct H2([f16; 2]);

/// The pointers and strides of one launch (elements; x's in its own type).
pub struct Mmv {
    pub y: *const f32,
    pub dst: *mut f32,
    pub k: u32,
    pub ncols: u32,
    pub stride_row: u32,
    pub stride_col_y: u32,
    pub stride_col_dst: u32,
    pub stride_ch_x: u32,
    pub stride_ch_y: u32,
    pub stride_ch_dst: u32,
}

/// The per-thread sums over the row's pairs, column by column: the f16 weight's (half2 accumulators, their halves added).
#[inline(always)]
unsafe fn sums_f16(x: *const f16, a: &Mmv, tid: usize, block: usize) -> [f32; MAX_COLS as usize] {
    let mut acc = [H2([0.0 as f16; 2]); MAX_COLS as usize];
    let pairs = a.k as usize / 2;
    let mut p = tid;
    while p < pairs {
        let w = unsafe { *x.add(2 * p).cast::<H2>() };
        for j in 0..MAX_COLS as usize {
            if j < a.ncols as usize {
                let yp = unsafe { a.y.add(j * a.stride_col_y as usize + 2 * p) };
                let v = H2(unsafe { [*yp as f16, *yp.add(1) as f16] });
                acc[j] = unsafe { simd_fma(w, v, acc[j]) };
            }
        }
        p += block;
    }
    core::array::from_fn(|j| {
        let h = unsafe { transmute::<H2, [f16; 2]>(acc[j]) };
        h[0] as f32 + h[1] as f32
    })
}

/// The same for an f32 weight: two fmas a pair, the low element first.
#[inline(always)]
unsafe fn sums_f32(x: *const f32, a: &Mmv, tid: usize, block: usize) -> [f32; MAX_COLS as usize] {
    let mut acc = [0f32; MAX_COLS as usize];
    let pairs = a.k as usize / 2;
    let mut p = tid;
    while p < pairs {
        let (w0, w1) = unsafe { (*x.add(2 * p), *x.add(2 * p + 1)) };
        for j in 0..MAX_COLS as usize {
            if j < a.ncols as usize {
                let yp = unsafe { a.y.add(j * a.stride_col_y as usize + 2 * p) };
                acc[j] = fmaf32(w0, unsafe { *yp }, acc[j]);
                acc[j] = fmaf32(w1, unsafe { *yp.add(1) }, acc[j]);
            }
        }
        p += block;
    }
    acc
}

/// The body; see `abi::mmv`. `F16`: x is the f16 weight, else the f32 one.
#[inline(always)]
pub unsafe fn mmv<const F16: bool>(x: *const u8, a: &Mmv) {
    let (row, ch, tid) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x() as usize);
    let block = dispatch().workgroup_size_x as usize;
    let waves = block / 32;
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    let y = unsafe { a.y.add(ch * a.stride_ch_y as usize) };
    let a = Mmv { y, ..*a };
    let dst = unsafe { a.dst.add(ch * a.stride_ch_dst as usize) };
    let off = ch * a.stride_ch_x as usize + row * a.stride_row as usize;
    // ggml zeroes its LDS once, so the second butterfly reads zeros past the last wave
    if waves > 1 {
        if tid < 32 { unsafe { *lds.add(tid) = 0.0 }; }
        sync_threads();
    }
    let mut s = if F16 { unsafe { sums_f16(x.cast::<f16>().add(off), &a, tid, block) } } else { unsafe { sums_f32(x.cast::<f32>().add(off), &a, tid, block) } };
    for j in 0..MAX_COLS as usize {
        if j < a.ncols as usize {
            s[j] = warp_reduce_sum(s[j]);
            if waves > 1 {
                unsafe { *lds.add(tid / 32) = s[j] };
                sync_threads();
                if tid < 32 { s[j] = warp_reduce_sum(unsafe { *lds.add(tid) }); }
                sync_threads();
            }
        }
    }
    // thread j writes column j (a compare per slot: a runtime index into the sums would spill them)
    if tid < a.ncols as usize {
        let mut v = 0f32;
        for j in 0..MAX_COLS as usize { if j == tid { v = s[j]; } }
        unsafe { *dst.add(tid * a.stride_col_dst as usize + row) = v };
    }
}
