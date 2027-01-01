// Portions derived from ggml and Kyojin (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The lightning indexer's score core: ggml's LIGHTNING_INDEXER (ggml/src/ggml-cuda/lightning-indexer.cu,
//! the vec kernel) bit for bit, including the order of fused operations. For one pool
//! key k and one query, over heads h in order:
//!
//! ```text
//! lane l:  dot_l = fma(q.w, k.w, fma(q.z, k.z, fma(q.y, k.y, fma(q.x, k.x, +0))))   dims 4l..4l+3
//! sum      = the RDNA3 butterfly over the 32 lanes (gpu::warp_reduce_sum)
//! score    = fma(relu(sum), w_h, score)       relu = sum > 0 ? sum : 0, score from +0
//! out      = score + (f32) mask               after head 31
//! ```
//!
//! The mapping is ggml's: a wave holds 8 pool keys in registers, 4 dims of each per lane; 8 waves a
//! block, 64 pools. ggml stages Q in four groups of 8 heads only to save LDS; the heads are summed
//! in order either way, so this stages all 32 at once. rustc never contracts `a*b + c`, so every
//! fused site is written as `fmaf32`; the per-operation tests' controls unfuse them, or reverse the tree.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workitem_id_x};
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::mem::transmute;

use crate::gpu::{swap16, warp_reduce_sum, xmask};
use crate::wmma::{wmma_f32_16x16x16_f16, F16x16, F32x8};

/// The arithmetic a tile computes: ggml's (0), or a control the per-operation tests must catch.
pub const EXACT: u32 = 0;
/// the per-lane dot as multiply then add
pub const DOT_UNFUSED: u32 = 1;
/// `score += relu * w` as multiply then add
pub const SCORE_UNFUSED: u32 = 2;
/// the butterfly in the other order (xor 1, 2, 4, 8, then 16)
pub const TREE_REVERSED: u32 = 3;

#[inline(always)]
fn mad<const V: u32>(acc: f32, a: f32, b: f32) -> f32 {
    if V == DOT_UNFUSED { acc + a * b } else { fmaf32(a, b, acc) }
}

#[inline(always)]
fn reduce<const V: u32>(mut x: f32) -> f32 {
    if V == TREE_REVERSED {
        x += xmask::<0x161>(x);
        x += xmask::<0x162>(x);
        x += xmask::<0x164>(x);
        x += xmask::<0x168>(x);
        x += swap16(x);
        x
    } else {
        warp_reduce_sum(x)
    }
}

/// One wave's 8 keys against one query's 32 heads: the scores on lane 0 (the other lanes' values
/// are not used). `kr` holds lane l's dims 4l..4l+3 of each key; `qh(h)` lane l's dims of head h.
#[inline(always)]
pub fn scores8<const V: u32>(kr: &[[f32; 4]; 8], qh: impl Fn(usize) -> [f32; 4], wh: impl Fn(usize) -> f32, lane0: bool) -> [f32; 8] {
    let mut score = [0f32; 8];
    for h in 0..32 {
        let (q, w) = (qh(h), wh(h));
        for kk in 0..8 {
            let k = &kr[kk];
            let mut acc = 0f32;
            acc = mad::<V>(acc, q[0], k[0]);
            acc = mad::<V>(acc, q[1], k[1]);
            acc = mad::<V>(acc, q[2], k[2]);
            acc = mad::<V>(acc, q[3], k[3]);
            let sum = reduce::<V>(acc);
            if lane0 {
                let r = if sum > 0.0 { sum } else { 0.0 };
                score[kk] = if V == SCORE_UNFUSED { score[kk] + r * w } else { fmaf32(r, w, score[kk]) };
            }
        }
    }
    score
}

// ---- the tensor-core score plane (the inexact arm) -------------------------------------------------------------
//
// Keys on M, queries on N (Kyojin's `_dsa_indexer_kernel`, dsa_triton.py, with its operands swapped): a wave holds
// its 16 pool keys × 128 dims as 8 A fragments for all 32 heads; per head, each 16-query N tile takes 8 v_wmma for its
// logits, then score = fma(relu(logit), w, score) in f32 inside the accumulator, heads in order.


/// The body of `lid_wmma` for N_TILES 16-query tiles a block (4: prefill's NQ, 1: decode's single query); see
/// `abi::lid_wmma`. And that of `block_scores`, whose HEADS are fewer and have no weights: it reads no `w`.
#[inline(always)]
pub unsafe fn wmma_plane<const N_TILES: usize, const HEADS: usize>(q: *const f32, cache: *const u16, w: *const f32,
                                                                   pos: *const f32, out: *mut f32, p: u32, t: u32,
                                                                   pbase: *const u32, nq: u32) {
    use inspiral_kernel_abi::lid_wmma::{self, BLOCK, HEAD_DIM, ROW, TILE, W_OFF};
    const {
        assert!(HEADS == lid_wmma::HEADS || HEADS == inspiral_kernel_abi::block_scores::HEADS);
        assert!(align_of::<F16x16>() == inspiral_kernel_abi::block_scores::KEY_ALIGN);
    }
    let (tid, tile, g) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (p_, t_, nq_) = (p as usize, t as usize, nq as usize);
    let q0 = g * nq_;
    let nqv = nq_.min(t_ - q0);
    let first = tile * TILE as usize;
    // the furthest any of the group's queries sees; a tile past it is −inf for all of them, unscored
    let mut seen = 0usize;
    for j in 0..nqv { seen = seen.max(crate::visible(unsafe { *pos.add(q0 + j) }, p) as usize); }
    if first >= seen {
        let mut i = tid;
        while i < nqv * TILE as usize {
            let (j, k) = (i / TILE as usize, first + i % TILE as usize);
            if k < p_ { unsafe { *out.add((q0 + j) * p_ + k) = f32::NEG_INFINITY }; }
            i += BLOCK as usize;
        }
        return;
    }
    let lds = gpu_launch_sized_workgroup_mem::<F16x16>().cast::<u8>();
    let (qb, wb) = (lds.cast::<f16>(), unsafe { lds.add(W_OFF) }.cast::<f32>());
    let (wave, lane) = (tid / 32, tid % 32);
    // this wave's 16 keys (rows pbase + first + 16·wave ..), lane l's row l%16, as 8 fragments of 16 dims
    let cache = unsafe { cache.add(*pbase.add(q0) as usize * HEAD_DIM) };
    let key = first + 16 * wave + lane % 16;
    let a: [F16x16; 8] = core::array::from_fn(|ks| if key < p_ { unsafe { *cache.add(key * HEAD_DIM + ks * 16).cast::<F16x16>() } } else { F16x16([0.0; 16]) });
    // head h's queries into buffer h%2: fp16 rows of ROW, weights
    let stage = |h: usize| {
        let (qd, wd) = unsafe { (qb.add((h % 2) * nq_ * ROW), wb.add((h % 2) * nq_)) };
        let mut i = tid;
        while i < nq_ * HEAD_DIM {
            let (j, d) = (i / HEAD_DIM, i % HEAD_DIM);
            unsafe { *qd.add(j * ROW + d) = if j < nqv { *q.add((q0 + j) * HEADS * HEAD_DIM + h * HEAD_DIM + d) as f16 } else { 0.0 } };
            i += BLOCK as usize;
        }
        if HEADS == lid_wmma::HEADS && tid < nq_ {
            unsafe { *wd.add(tid) = if tid < nqv { *w.add((q0 + tid) * HEADS + h) } else { 0.0 } }
        };
    };
    stage(0);
    crate::gpu::sync_threads();
    let mut score = [[0f32; 8]; N_TILES];
    // the compiler would unroll a loop of few heads, and then spill: it does not see the bound of one. Given as a local
    // or a parameter of this function, the bound changes lid_wmma's code
    for h in 0..(if HEADS == lid_wmma::HEADS { HEADS } else { crate::gpu::unknown(HEADS as u32) as usize }) {
        if h + 1 < HEADS { stage(h + 1); }
        let (qd, wd) = unsafe { (qb.add((h % 2) * nq_ * ROW), wb.add((h % 2) * nq_)) };
        for n in 0..N_TILES {
            let col = 16 * n + lane % 16;
            let mut logit = F32x8([0.0; 8]);
            for ks in 0..8 {
                let b = unsafe { *qd.add(col * ROW + ks * 16).cast::<F16x16>() };
                logit = unsafe { wmma_f32_16x16x16_f16(a[ks], b, logit) };
            }
            let l = unsafe { transmute::<F32x8, [f32; 8]>(logit) };
            let wq = if HEADS == lid_wmma::HEADS { unsafe { *wd.add(col) } } else { 1.0 };
            for v in 0..8 {
                let r = if l[v] > 0.0 { l[v] } else { 0.0 };
                score[n][v] = unsafe { fmaf32(r, wq, score[n][v]) };
            }
        }
        crate::gpu::sync_threads();
    }
    // element v of lane l is C[2v + l/16][l%16]: pool first + 16·wave + 2v + l/16, query 16n + l%16
    for n in 0..N_TILES {
        let j = 16 * n + lane % 16;
        if j >= nqv { continue; }
        let n_vis = crate::visible(unsafe { *pos.add(q0 + j) }, p) as usize;
        for v in 0..8 {
            let k = first + 16 * wave + 2 * v + lane / 16;
            if k < p_ { unsafe { *out.add((q0 + j) * p_ + k) = if k < n_vis { score[n][v] + 0.0 } else { f32::NEG_INFINITY } }; }
        }
    }
}
