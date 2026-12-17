// Follows the design of Kyojin's mHC kernel (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! An mHC site's input side in one kernel (`abi::hc_mix`): the mix as a tensor-core GEMM over the streams, the
//! RMS of the flattened streams, pre and post, the comb's softmax and Sinkhorn, and the collapse, into ggml's packed row
//! `[collapsed (d) | post (hc) | comb (hc·hc)]` (the layout `dsv4_hc_mix` writes, so the graph's views and `hc_post` are
//! unchanged). The library's version quantizes each token's streams to q8_1 once per fn row (24 times) against a Q8_0 fn,
//! and runs the Sinkhorn on one thread; here the streams go to fp16 on load and fn is stored fp16 (the pack's F32
//! rounded at load, as the load's conversion here once did), with f32 sums.

use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::intrinsics::simd::{simd_cast, simd_mul, simd_reduce_add_unordered};
use core::mem::transmute;

use inspiral_kernel_abi::hc_mix::{BLOCK, HC, MIX, SLICES, TOKENS};

use crate::wmma::{wmma_f32_16x16x16_f16, F16x16, F32x8};

/// 16 consecutive f32, one 64-byte load (the operands' rows start 64-byte aligned)
#[repr(simd)]
#[derive(Clone, Copy)]
struct F32x16([f32; 16]);

/// 16 consecutive fp16 at `p`, one 32-byte load (fn's rows start 32-byte aligned).
#[inline(always)]
unsafe fn frag16h(p: *const f16) -> F16x16 {
    unsafe { *p.cast::<F16x16>() }
}

/// 16 consecutive f32 at `p` as an fp16 fragment, and their sum of squares.
#[inline(always)]
unsafe fn frag16(p: *const f32) -> (F16x16, f32) {
    let v = unsafe { *p.cast::<F32x16>() };
    unsafe { (simd_cast::<F32x16, F16x16>(v), simd_reduce_add_unordered(simd_mul(v, v))) }
}

/// The body; see `abi::hc_mix`. Block b owns tokens TOKENS·b..; wave w the inputs 2048w..2048w + 2048 of each.
#[inline(always)]
pub unsafe fn mix(x: *const f32, fnw: *const f16, scale: *const f32, base: *const f32, dst: *mut f32, nt: u32, d: u32, rms_eps: f32,
                  eps: f32, iters: u32) {
    let (tid, b) = (workitem_id_x() as usize, workgroup_id_x() as usize);
    let (nt, d) = (nt as usize, d as usize);
    let (hc, nmix, tk) = (HC as usize, MIX as usize, TOKENS as usize);
    let kdim = hc * d; // the flattened streams
    let waves = BLOCK as usize / 32;
    let (wave, lane) = (tid / 32, tid % 32);
    let t0 = b * tk;
    let stride = d + hc + hc * hc;
    // LDS: the waves' partial products [wave][token][32] and sums of squares [wave][token], then the token's mix,
    // pre and comb
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    let red = lds;
    let ssr = unsafe { red.add(waves * tk * 32) };
    let mixs = unsafe { ssr.add(waves * tk) };
    let pres = unsafe { mixs.add(tk * nmix) };
    let combs = unsafe { pres.add(tk * hc) };

    // the mix: a [tokens × kdim] · [kdim × 32] product, fn's 24 rows as the B columns (24..31 zero); TOKENS / 16 M tiles
    // share each B fragment, so fn is read once per TOKENS tokens
    const MT: usize = TOKENS as usize / 16;
    let rows: [*const f32; MT] = core::array::from_fn(|i| unsafe { x.add((t0 + 16 * i + lane % 16).min(nt - 1) * kdim) });
    let per = kdim / waves;
    let (k0, k1) = (wave * per, (wave + 1) * per);
    let mut acc = [[F32x8([0.0; 8]); 2]; MT];
    let mut ss = [0f32; MT];
    let zero = F16x16([0 as f16; 16]);
    let n1 = 16 + lane % 16;
    let mut k = k0;
    while k < k1 {
        let fb0 = unsafe { frag16h(fnw.add((lane % 16) * kdim + k)) };
        let fb1 = if n1 < nmix { unsafe { frag16h(fnw.add(n1 * kdim + k)) } } else { zero };
        for i in 0..MT {
            let (fa, sq) = unsafe { frag16(rows[i].add(k)) };
            ss[i] += sq;
            acc[i][0] = unsafe { wmma_f32_16x16x16_f16(fa, fb0, acc[i][0]) };
            acc[i][1] = unsafe { wmma_f32_16x16x16_f16(fa, fb1, acc[i][1]) };
        }
        k += 16;
    }
    // element v of lane l is C[2v + l/16][l%16] of tile j: token 2v + l/16, column 16j + l%16
    for i in 0..MT {
        for j in 0..2 {
            let vals = unsafe { transmute::<F32x8, [f32; 8]>(acc[i][j]) };
            for v in 0..8 {
                let t = 16 * i + 2 * v + lane / 16;
                unsafe { *red.add((wave * tk + t) * 32 + 16 * j + lane % 16) = vals[v] };
            }
        }
        // lanes 16..31 load the same rows as 0..15
        if lane < 16 { unsafe { *ssr.add(wave * tk + 16 * i + lane) = ss[i] }; }
    }
    crate::gpu::sync_threads();
    // the waves' sums in wave order, × rsqrt(mean square + eps) of the token's flattened streams
    let mut q = tid;
    while q < tk * nmix {
        let (t, n) = (q / nmix, q % nmix);
        let (mut a, mut s) = (0f32, 0f32);
        for w in 0..waves {
            a += unsafe { *red.add((w * tk + t) * 32 + n) };
            s += unsafe { *ssr.add(w * tk + t) };
        }
        let inv = 1.0 / unsafe { core::intrinsics::sqrtf32(s / kdim as f32 + rms_eps) };
        unsafe { *mixs.add(t * nmix + n) = a * inv };
        q += BLOCK as usize;
    }
    crate::gpu::sync_threads();

    // pre, post and the comb: 16 lanes a token, lane e the comb's element e = dst + hc·src (and pre/post for e < 8)
    for g in 0..MT {
        let (t, e) = (16 * g + tid / 16, tid % 16);
        unsafe {
            finish(mixs.add(t * nmix), scale, base, pres.add(t * hc), combs.add(t * hc * hc), dst.add((t0 + t).min(nt - 1) * stride),
                   e, t0 + t < nt, d, eps, iters)
        };
    }

    // the collapse: Σ_h pre_h · x_h, h in order
    let mut q = tid;
    while q < tk * d {
        let (t, i) = (q / d, q % d);
        if t0 + t < nt {
            let xt = unsafe { x.add((t0 + t) * kdim) };
            let p = unsafe { pres.add(t * hc) };
            let mut s = unsafe { *xt.add(i) * *p };
            for h in 1..hc { s = unsafe { core::intrinsics::fmaf32(*xt.add(h * d + i), *p.add(h), s) }; }
            unsafe { *dst.add((t0 + t) * stride + i) = s };
        }
        q += BLOCK as usize;
    }
}

/// One token's pre, post and comb from its mix m: 16 lanes, lane e the comb's element e = dst + hc·src (and pre/post for
/// e < 8), the comb in c (HC·HC of LDS), pre into pre; `live` writes post and the comb into the token's packed row out.
/// Every thread of the block calls it, since it synchronizes the block.
#[inline(always)]
unsafe fn finish(m: *const f32, scale: *const f32, base: *const f32, pre: *mut f32, c: *mut f32, out: *mut f32, e: usize, live: bool,
                 d: usize, eps: f32, iters: u32) {
    let hc = HC as usize;
    let sig = |v: f32| 1.0 / (1.0 + crate::gpu::expf(-v));
    if e < hc {
        unsafe { *pre.add(e) = sig(*m.add(e) * *scale + *base.add(e)) + eps };
    } else if e < 2 * hc && live {
        let h = e - hc;
        unsafe { *out.add(d + h) = 2.0 * sig(*m.add(hc + h) * *scale.add(1) + *base.add(hc + h)) };
    }
    // the comb in ggml's order (`dsv4_hc_comb_f32`, kept by hc_mix_finish in this project's ggml fork): each lane reads
    // its row's or column's four in index order
    let (dst_i, src_i) = (e % hc, e / hc);
    let v = unsafe { *m.add(2 * hc + e) * *scale.add(2) + *base.add(2 * hc + e) };
    unsafe { *c.add(e) = v };
    crate::gpu::sync_threads();
    let mut mx = f32::NEG_INFINITY;
    for i in 0..hc { mx = mx.max(unsafe { *c.add(i + hc * src_i) }); }
    let ex = crate::gpu::expf(v - mx);
    crate::gpu::sync_threads();
    unsafe { *c.add(e) = ex };
    crate::gpu::sync_threads();
    let mut sum = 0f32;
    for i in 0..hc { sum += unsafe { *c.add(i + hc * src_i) }; }
    let mut cv = ex * (1.0 / sum) + eps;
    crate::gpu::sync_threads();
    unsafe { *c.add(e) = cv };
    crate::gpu::sync_threads();
    // columns, then iters - 1 rounds of rows and columns; every sum starts from eps
    let norm = |cv: f32, cols: bool| -> f32 {
        let mut s = eps;
        for i in 0..hc { s += unsafe { *c.add(if cols { dst_i + hc * i } else { i + hc * src_i }) }; }
        cv * (1.0 / s)
    };
    for it in 0..2 * iters as usize - 1 {
        // it 0: columns; then rows (odd) and columns (even)
        cv = norm(cv, it % 2 == 0);
        crate::gpu::sync_threads();
        unsafe { *c.add(e) = cv };
        crate::gpu::sync_threads();
    }
    if live { unsafe { *out.add(d + hc + e) = cv }; }
}

/// The decode variant's split-K pass (`abi::hc_mix::NAME_PART`, nt ≤ DEC_ROWS): block s owns the inputs
/// (HC·d / SLICES)·s.. of every token, wave w its (BLOCK / 32)-th part, as mix's tensor-core product on one M tile; the
/// waves' sums in wave order into part[s][t] (the mix's MIX partials, then the sum of squares). A token's partials depend
/// on its own streams only, so a row computes the same bits at any row count.
#[inline(always)]
pub unsafe fn mix_part(x: *const f32, fnw: *const f16, part: *mut f32, nt: u32, d: u32) {
    let (tid, s) = (workitem_id_x() as usize, workgroup_id_x() as usize);
    let (nt, d) = (nt as usize, d as usize);
    let nmix = MIX as usize;
    let kdim = HC as usize * d;
    let waves = BLOCK as usize / 32;
    let (wave, lane) = (tid / 32, tid % 32);
    let per = kdim / SLICES as usize / waves;
    let k0 = (s * waves + wave) * per;
    // LDS: the waves' partial products [wave][16 tokens][32] and sums of squares [wave][16]
    let red = gpu_launch_sized_workgroup_mem::<f32>();
    let ssr = unsafe { red.add(waves * 16 * 32) };
    // rows past nt repeat the last one, as mix's do; lanes 16..31 load the same rows as 0..15
    let row = unsafe { x.add((lane % 16).min(nt - 1) * kdim) };
    let mut acc = [F32x8([0.0; 8]); 2];
    let mut ss = 0f32;
    let zero = F16x16([0 as f16; 16]);
    let n1 = 16 + lane % 16;
    let mut k = k0;
    while k < k0 + per {
        let fb0 = unsafe { frag16h(fnw.add((lane % 16) * kdim + k)) };
        let fb1 = if n1 < nmix { unsafe { frag16h(fnw.add(n1 * kdim + k)) } } else { zero };
        let (fa, sq) = unsafe { frag16(row.add(k)) };
        ss += sq;
        acc[0] = unsafe { wmma_f32_16x16x16_f16(fa, fb0, acc[0]) };
        acc[1] = unsafe { wmma_f32_16x16x16_f16(fa, fb1, acc[1]) };
        k += 16;
    }
    // element v of lane l is C[2v + l/16][l%16] of tile j: token 2v + l/16, column 16j + l%16
    for j in 0..2 {
        let vals = unsafe { transmute::<F32x8, [f32; 8]>(acc[j]) };
        for v in 0..8 {
            unsafe { *red.add((wave * 16 + 2 * v + lane / 16) * 32 + 16 * j + lane % 16) = vals[v] };
        }
    }
    if lane < 16 { unsafe { *ssr.add(wave * 16 + lane) = ss }; }
    crate::gpu::sync_threads();
    let mut q = tid;
    while q < nt * (nmix + 1) {
        let (t, n) = (q / (nmix + 1), q % (nmix + 1));
        let mut a = 0f32;
        for w in 0..waves { a += unsafe { if n < nmix { *red.add((w * 16 + t) * 32 + n) } else { *ssr.add(w * 16 + t) } }; }
        unsafe { *part.add((s * nt + t) * (nmix + 1) + n) = a };
        q += BLOCK as usize;
    }
}

/// The decode variant's finish (`abi::hc_mix::NAME_FIN`): block t owns token t; the slices' partials summed in slice
/// order, × rsqrt(mean square + eps) as mix does, then pre, post and the comb (every 16-lane group computes the token
/// into its own LDS, the same bits; group 0 writes) and the collapse.
#[inline(always)]
pub unsafe fn mix_fin(x: *const f32, part: *const f32, scale: *const f32, base: *const f32, dst: *mut f32, nt: u32, d: u32,
                      rms_eps: f32, eps: f32, iters: u32) {
    let (tid, t) = (workitem_id_x() as usize, workgroup_id_x() as usize);
    let (nt, d) = (nt as usize, d as usize);
    let (hc, nmix) = (HC as usize, MIX as usize);
    let kdim = hc * d;
    let stride = d + hc + hc * hc;
    // LDS: the summed partials (MIX + 1), the mix, then per 16-lane group its pre and comb
    let sum = gpu_launch_sized_workgroup_mem::<f32>();
    let mixs = unsafe { sum.add(nmix + 1) };
    let pres = unsafe { mixs.add(nmix) };
    let combs = unsafe { pres.add(BLOCK as usize / 16 * hc) };
    if tid <= nmix {
        let mut a = 0f32;
        for s in 0..SLICES as usize { a += unsafe { *part.add((s * nt + t) * (nmix + 1) + tid) }; }
        unsafe { *sum.add(tid) = a };
    }
    crate::gpu::sync_threads();
    if tid < nmix {
        let inv = 1.0 / unsafe { core::intrinsics::sqrtf32(*sum.add(nmix) / kdim as f32 + rms_eps) };
        unsafe { *mixs.add(tid) = *sum.add(tid) * inv };
    }
    crate::gpu::sync_threads();
    let (g, e) = (tid / 16, tid % 16);
    let out = unsafe { dst.add(t * stride) };
    unsafe { finish(mixs, scale, base, pres.add(g * hc), combs.add(g * hc * hc), out, e, g == 0, d, eps, iters) };
    crate::gpu::sync_threads();
    // the collapse: Σ_h pre_h · x_h, h in order
    let xt = unsafe { x.add(t * kdim) };
    let mut i = tid;
    while i < d {
        let mut s = unsafe { *xt.add(i) * *pres };
        for h in 1..hc { s = unsafe { core::intrinsics::fmaf32(*xt.add(h * d + i), *pres.add(h), s) }; }
        unsafe { *out.add(i) = s };
        i += BLOCK as usize;
    }
}
