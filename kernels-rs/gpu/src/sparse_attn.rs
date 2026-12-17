//! The fused gathered sparse attention of GLM-5.3-Flash's DSA layers, in Rust: a port of this
//! project's own HIP op in its ggml fork (`ggml/src/ggml-cuda/sparse-attn.cu`) that must reproduce it bit for bit on
//! every class of a frozen table of its outputs (the op built with ROCm 10).
//!
//! Absorbed MLA is MQA and the indexer selects per TOKEN, so one tile of cells in LDS serves every
//! head's score AND value product of a token. One block per token, 512 threads = one latent
//! element each, all 64 heads (`abi::sparse_attn`). What differs from the HIP source, and why:
//!   * LDS is the launch-sized region, laid out by `abi` (Rust has no static `__shared__`); the
//!     guard traps unless the launch gave exactly `LDS_BYTES`;
//!   * the four products hipcc contracts into FMAs (read from the op's ISA) are
//!     `mad` — the score dot, `part * scale + mask`, `run_sum * r + t`, the value accumulation —
//!     since rustc never contracts `a * b + c`; `--cfg sa_nofma` builds the negative control;
//!   * the gather issues eight cells' loads before any LDS store (rustc otherwise serialises
//!     it: 5-25% slower, measured on gfx1151); the data moved is the same;
//!   * the warp reductions are the RDNA3 DPP butterfly of this project's ggml fork (after Piotr Wilkin),
//!     spelled with the same intrinsics.

use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use inspiral_kernel_abi::sparse_attn::*;
use inspiral_kernel_abi::{In, Out};

use crate::gpu::{expf_fast, fmaxf, guard, sync_threads, warp_reduce_max, warp_reduce_sum};

const N_WAVES: usize = BLOCK as usize / WAVE as usize;
const QREG: usize = LATENT / WAVE as usize;

/// Only its alignment matters: 16 bytes, what HIP's static arrays get.
#[repr(C, align(16))]
struct Lds16([u32; 4]);

/// `a * b + c` as hipcc compiles it at fusion site SITE: one FMA. The negative controls
/// build the plain expression instead — at every site with `--cfg sa_nofma`, at one with
/// `--cfg sa_unfuse="SITE"` — and the frozen table must then catch them. Sites: 1 the score dot,
/// 2 `part * scale + mask`, 3 `run_sum * r + t`, 4 the value accumulation.
#[inline(always)]
fn mad<const SITE: u8>(a: f32, b: f32, c: f32) -> f32 {
    let unfused = cfg!(sa_nofma)
        || (SITE == 1 && cfg!(sa_unfuse = "1")) || (SITE == 2 && cfg!(sa_unfuse = "2"))
        || (SITE == 3 && cfg!(sa_unfuse = "3")) || (SITE == 4 && cfg!(sa_unfuse = "4"));
    if unfused { a * b + c } else { fmaf32(a, b, c) }
}

#[inline(always)]
fn h2f(bits: u16) -> f32 {
    f16::from_bits(bits) as f32
}

sparse_attn! {
    (Args {
        out: Out(out),           // [LATENT, n_head, n_tok]
        q: In(q),                // [LATENT, n_head, n_tok], already through W_k
        kv: In(kv),              // [LATENT, n_ctx] f16 cache, one row per cell
        cells: In::<i32>(cells), // [n_sel, n_tok]
        mask: In(mask),          // [n_sel, n_tok]: 0 where real, -inf where padding
        n_sel,
        n_head,
        n_tok,
        scale,
    }) => {
    guard(BLOCK, LDS_BYTES);
    let tok = workgroup_id_x() as i32;
    if tok >= n_tok {
        return;
    }
    let tid = workitem_id_x() as usize;
    let (wave, lane) = (tid / WAVE as usize, tid % WAVE as usize);

    let lds = gpu_launch_sized_workgroup_mem::<Lds16>().cast::<u8>();
    let tile = unsafe { lds.add(TILE_OFF) }.cast::<u16>();
    let sc = unsafe { lds.add(SC_OFF) }.cast::<f32>();
    let run_max = unsafe { lds.add(RUN_MAX_OFF) }.cast::<f32>();
    let run_sum = unsafe { lds.add(RUN_SUM_OFF) }.cast::<f32>();
    let rescale = unsafe { lds.add(RESCALE_OFF) }.cast::<f32>();

    // one accumulator per head for this thread's latent element: 64 independent FMA chains
    let mut acc = [0.0f32; HEADS];
    if tid < HEADS {
        unsafe {
            *run_max.add(tid) = f32::NEG_INFINITY;
            *run_sum.add(tid) = 0.0;
        }
    }
    sync_threads();

    let my_cells = unsafe { cells.add(tok as usize * n_sel as usize) };
    let my_mask = unsafe { mask.add(tok as usize * n_sel as usize) };
    let q_tok = unsafe { q.add(tok as usize * n_head as usize * LATENT) };

    let mut base = 0i32;
    while base < n_sel {
        let n_this = (n_sel - base).min(TILE as i32);

        // A tile of pure padding changes nothing the kernel keeps, so it is skipped -- its gather, its
        // scores, its bookkeeping, its value product. What the full tile would do: every score is part * scale - inf =
        // -inf, so m = max(-inf, run_max) = run_max and r = exp(run_max - m) = exp2(+0) = 1 exactly, every p = exp2(-inf)
        // = +0 and t = +0, so run_sum = run_sum * 1 + 0 and run_max keep their bits (with no real tile yet, r = 0 and
        // run_sum = 0 * 0 + 0 = +0 as before); each accumulator is multiplied by 1 and gains +0 * v for every cell. That
        // last is the one change a skip could make: an accumulator at exactly -0 would become +0 wherever a cell's v is
        // not negative. So the skip is voted: it happens only when no accumulator of the block is -0.
        let mut pad = true;
        for c in 0..n_this as usize {
            pad &= unsafe { *my_mask.add(base as usize + c) } == f32::NEG_INFINITY;
        }
        if pad {
            // `rescale` is free here: the last tile's value product read it before the loop's closing barrier
            let vote = rescale.cast::<u32>();
            if tid == 0 { unsafe { *vote = 0 } }
            sync_threads();
            if acc.iter().any(|a| a.to_bits() == 0x8000_0000) { unsafe { *vote = 1 } }
            sync_threads();
            let neg_zero = unsafe { *vote } != 0;
            sync_threads();
            if !neg_zero {
                base += TILE as i32;
                continue;
            }
        }

        // the tile: thread `tid` moves latent element `tid` of each cell, eight cells' loads in flight
        let mut c = 0i32;
        while c + 8 <= n_this {
            let cs = unsafe { my_cells.add((base + c) as usize) };
            let mut v = [0u16; 8];
            for k in 0..8 {
                let cell = unsafe { *cs.add(k) };
                v[k] = unsafe { *kv.add(cell as usize * LATENT + tid) };
            }
            for k in 0..8 {
                unsafe { *tile.add((c as usize + k) * LATENT + tid) = v[k] };
            }
            c += 8;
        }
        while c < n_this {
            let cell = unsafe { *my_cells.add((base + c) as usize) };
            unsafe { *tile.add(c as usize * LATENT + tid) = *kv.add(cell as usize * LATENT + tid) };
            c += 1;
        }
        sync_threads();

        // scores: a whole head per wavefront, its query slice held in registers
        let mut h = wave;
        while h < HEADS {
            let qh = unsafe { q_tok.add(h * LATENT) };
            let mut qreg = [0.0f32; QREG];
            for k in 0..QREG {
                qreg[k] = unsafe { *qh.add(lane + k * WAVE as usize) };
            }
            for c in 0..n_this as usize {
                let row = unsafe { tile.add(c * LATENT + lane) };
                let mut part = 0.0f32;
                for k in 0..QREG {
                    part = mad::<1>(qreg[k], h2f(unsafe { *row.add(k * WAVE as usize) }), part);
                }
                let part = warp_reduce_sum(part);
                if lane == 0 {
                    let mk = unsafe { *my_mask.add(base as usize + c) };
                    unsafe { *sc.add(h * TILE + c) = mad::<2>(part, scale, mk) };
                }
            }
            h += N_WAVES;
        }
        sync_threads();

        // the online-softmax bookkeeping, one wavefront per head
        let mut h = wave;
        while h < HEADS {
            let sch = unsafe { sc.add(h * TILE) };
            let mut m = f32::NEG_INFINITY;
            let mut c = lane;
            while c < n_this as usize {
                m = fmaxf(m, unsafe { *sch.add(c) });
                c += WAVE as usize;
            }
            // the butterfly leaves the max in every lane: ggml's __shfl(m, 0) reads the same bits
            let rm = unsafe { *run_max.add(h) };
            let m = fmaxf(warp_reduce_max(m), rm);
            let r = if rm == f32::NEG_INFINITY || m == f32::NEG_INFINITY { 0.0 } else { expf_fast(rm - m) };
            let mut t = 0.0f32;
            // a tile of pure padding has m = -inf, and exp(-inf - -inf) is NaN
            let mut c = lane;
            if m == f32::NEG_INFINITY {
                while c < n_this as usize {
                    unsafe { *sch.add(c) = 0.0 };
                    c += WAVE as usize;
                }
            } else {
                while c < n_this as usize {
                    let p = expf_fast(unsafe { *sch.add(c) } - m);
                    unsafe { *sch.add(c) = p };
                    t += p;
                    c += WAVE as usize;
                }
            }
            let t = warp_reduce_sum(t);
            if lane == 0 {
                unsafe {
                    *rescale.add(h) = r;
                    *run_sum.add(h) = mad::<3>(*run_sum.add(h), r, t);
                    *run_max.add(h) = m;
                }
            }
            h += N_WAVES;
        }
        sync_threads();

        // the value product: cells outside, heads inside
        for h in 0..HEADS {
            acc[h] *= unsafe { *rescale.add(h) };
        }
        for c in 0..n_this as usize {
            let v = h2f(unsafe { *tile.add(c * LATENT + tid) });
            for h in 0..HEADS {
                acc[h] = mad::<4>(unsafe { *sc.add(h * TILE + c) }, v, acc[h]);
            }
        }
        sync_threads();
        base += TILE as i32;
    }

    for h in 0..HEADS {
        // a query whose whole selection was padding has no mass; it reads as zero
        let rs = unsafe { *run_sum.add(h) };
        let inv = if rs > 0.0 { 1.0 / rs } else { 0.0 };
        unsafe { *out.add((tok as usize * n_head as usize + h) * LATENT + tid) = acc[h] * inv };
    }
} }
