// Portions derived from ggml and Piotr Wilkin's fork of it (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! Device helpers the HIP headers provide for free, written out in Rust.

use core::arch::amdgpu::{permlanex16_u32, s_barrier, update_dpp, workitem_id_x};
use core::arch::asm;
use core::intrinsics::gpu::amdgpu_dispatch_ptr;
use core::sync::atomic::{compiler_fence, Ordering};

/// `hsa_kernel_dispatch_packet_t` (hsa.h), up to the fields read here.
#[repr(C)]
pub struct DispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
}

/// The packet the hardware is running this launch from.
#[inline(always)]
pub fn dispatch() -> &'static DispatchPacket {
    unsafe { &*amdgpu_dispatch_ptr().cast::<DispatchPacket>() }
}

/// The launch this kernel was written for, or a trap. A Rust kernel's code object
/// records no LDS — its region is launch-sized — so a launch with too little would compute wrong,
/// finite numbers, silently. `!=` rather than `<`: LDS comes in 512-byte granules,
/// so a short launch can round up to enough. The trap is `llvm.trap`: the GPU raises an exception
/// and the process dies at the next sync — loudly, and never with garbage it computed.
#[inline(always)]
pub fn guard(block: u32, lds_bytes: u32) {
    let p = dispatch();
    if p.workgroup_size_x as u32 != block || p.group_segment_size != lds_bytes {
        core::intrinsics::abort();
    }
}

/// `__syncthreads()`: HIP emits a workgroup-scope release fence, s_barrier, then an acquire fence;
/// Rust cannot name a workgroup-scope fence, so this waits for outstanding LDS/SMEM operations by
/// hand and keeps the compiler from moving memory operations across the barrier.
#[inline(always)]
pub fn sync_threads() {
    compiler_fence(Ordering::SeqCst);
    unsafe { asm!("s_waitcnt lgkmcnt(0)", options(nostack)) };
    s_barrier();
    compiler_fence(Ordering::SeqCst);
}

unsafe extern "llvm-intrinsic" {
    /// Raw `v_exp_f32`: what `__builtin_amdgcn_exp2f` emits.
    #[link_name = "llvm.amdgcn.exp2.f32"]
    fn amdgcn_exp2(x: f32) -> f32;
    /// HIP's `fmaxf` (`__builtin_fmaxf`); `f32::max` is `llvm.maximumnum` on this nightly — another IR.
    #[link_name = "llvm.maxnum.f32"]
    fn llvm_maxnum(x: f32, y: f32) -> f32;
    /// `v_ldexp_f32`.
    #[link_name = "llvm.ldexp.f32.i32"]
    fn llvm_ldexp(x: f32, e: i32) -> f32;
    /// `v_rndne_f32`: round to nearest, ties to even.
    #[link_name = "llvm.roundeven.f32"]
    fn llvm_roundeven(x: f32) -> f32;
    /// Raw `v_rsq_f32`.
    #[link_name = "llvm.amdgcn.rsq.f32"]
    fn amdgcn_rsq(x: f32) -> f32;
}

/// HIP's `rsqrtf` as ROCm compiles it (ggml's rms_norm, ROCm 10's ISA): `v_rsq_f32`, an input below the smallest
/// normal scaled by 2^24 first and the result by 2^12 after (the compare as the device has it: NaN is not scaled).
#[inline(always)]
pub fn rsqrtf(x: f32) -> f32 {
    let tiny = f32::MIN_POSITIVE > x;
    let r = unsafe { amdgcn_rsq(if tiny { x * 16_777_216.0 } else { x }) };
    if tiny { r * 4096.0 } else { r }
}

/// `fmaxf(x, y)`.
#[inline(always)]
pub fn fmaxf(x: f32, y: f32) -> f32 {
    unsafe { llvm_maxnum(x, y) }
}

/// `__expf(x)` from clang's __clang_hip_math.h: `__builtin_amdgcn_exp2f(0x1.715476p+0f * x)`.
#[inline(always)]
pub fn expf_fast(x: f32) -> f32 {
    const LOG2_E: f32 = f32::from_bits(0x3fb8_aa3b);
    unsafe { amdgcn_exp2(LOG2_E * x) }
}

/// `expf(x)` as hipcc compiles it for this target in ggml's kernels (the gated delta-net's inline exp and the unary
/// EXP op are the same twelve instructions on ROCm 7.2 and 10): the hardware's exp2 on `x * log2(e)` reduced in two
/// terms, then `ldexp`, with exact cuts. Every step is an IEEE-exact operation or the one `v_exp_f32`, so writing the
/// same steps gives the same bits whatever order the compiler schedules them in.
///   t = x * c;  e = fma(x, c, -t);  e = fma(x, c_lo, e);  r = rndne(t);  y = ldexp(exp2((t - r) + e), i32(r))
///   x < -103.28 (0xc2ce8ed0): 0;   x > 88.72 (0x42b17218): +inf;   NaN passes through.
#[inline(always)]
pub fn expf(x: f32) -> f32 {
    use core::intrinsics::fmaf32;
    const LOG2_E: f32 = f32::from_bits(0x3fb8_aa3b);
    const LOG2_E_LO: f32 = f32::from_bits(0x32a5_705f);
    const UNDER: f32 = f32::from_bits(0xc2ce_8ed0);
    const OVER: f32 = f32::from_bits(0x42b1_7218);
    let t = LOG2_E * x;
    let e = fmaf32(x, LOG2_E_LO, fmaf32(LOG2_E, x, -t));
    let r = unsafe { llvm_roundeven(t) };
    // `as i32` saturates and takes NaN to 0, as v_cvt_i32_f32 does; out of the cuts the result is replaced anyway
    let y = unsafe { llvm_ldexp(amdgcn_exp2((t - r) + e), r as i32) };
    // the compares as the device has them: not(UNDER > x) keeps y (so NaN keeps its NaN), not(OVER < x) likewise
    let y = if !(UNDER > x) { y } else { 0.0 };
    if !(OVER < x) { y } else { f32::INFINITY }
}

/// `x` as a finished f32 the compiler cannot see through. An f32 → f16 conversion of a product has to round the product
/// to f32 first, as ggml's separate cast does; left alone, LLVM fuses the multiply and the conversion into
/// `v_fma_mixlo_f16`, which rounds once (the f16 swiglu did, and differed from ggml's bits).
#[inline(always)]
pub fn opaque(x: f32) -> f32 {
    let mut x = x;
    unsafe { asm!("; {0}", inout(vgpr32) x, options(pure, nomem, nostack)) };
    x
}

/// `n` as a number that the compiler does not know, the same in every lane.
#[inline(always)]
pub fn unknown(n: u32) -> u32 {
    let mut n = n;
    unsafe { asm!("; {0}", inout(sgpr32) n, options(pure, nomem, nostack)) };
    n
}

/// ggml's `op_sigmoid` (unary.cu): `1 / (1 + expf(-x))`, the device's precise exp and a correctly rounded division.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// `ln(1 + e^x)`, as `max(x, 0) + ln(1 + e)` with `e = expf(-|x|)`, so that nothing overflows. For e in [0, 1]
/// `ln(1 + e) = 2 · atanh(s)` with `s = e / (2 + e)`, at most 1/3, and the series of atanh stops after s¹³: what is
/// left out is less than 2e-8 of the value. Where e is small the result keeps its relative precision, which a logarithm
/// of the rounded sum `1 + e` would lose.
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    use core::intrinsics::fmaf32;
    let e = expf(-x.abs());
    let s = e / (2.0 + e);
    let q = s * s;
    let mut p = 1.0 / 13.0;
    p = fmaf32(p, q, 1.0 / 11.0);
    p = fmaf32(p, q, 1.0 / 9.0);
    p = fmaf32(p, q, 1.0 / 7.0);
    p = fmaf32(p, q, 1.0 / 5.0);
    p = fmaf32(p, q, 1.0 / 3.0);
    let twice = s + s;
    fmaxf(x, 0.0) + fmaf32(twice, q * p, twice)
}

/// The sine and the cosine of x, each to 2e-7, for |x| up to 2^20. The nearest multiple k of π/2 is taken off in two
/// steps: π/2 in f32 has its last bit at 2^-23, as has x from 1 on, so that the first step is exact, and the second
/// takes off what that f32 leaves of π/2. k itself may be one off where x · 2/π is near a half, as its product rounds;
/// so the two series are good up to 0.9 and not just to π/4.
#[inline(always)]
pub fn sincosf(x: f32) -> (f32, f32) {
    use core::f32::consts::{FRAC_2_PI, FRAC_PI_2};
    use core::intrinsics::fmaf32;
    const REST: f32 = f32::from_bits(0xb33b_bd2e); // π/2 less its f32
    let k = unsafe { llvm_roundeven(x * FRAC_2_PI) };
    let r = fmaf32(-k, REST, fmaf32(-k, FRAC_PI_2, x));
    let z = r * r;
    let sin = fmaf32(r * z, fmaf32(fmaf32(-1.938_857_2e-4, z, 8.331_005e-3), z, -0.166_666_3), r);
    let last = fmaf32(fmaf32(2.432_579_6e-5, z, -1.388_627_3e-3), z, 4.166_662_3e-2);
    let cos = fmaf32(z * z, last, fmaf32(-0.5, z, 1.0));
    let quarter = k as i32;
    let (s, c) = if quarter & 1 == 0 { (sin, cos) } else { (cos, sin) };
    (if quarter & 2 == 0 { s } else { -s }, if (quarter + 1) & 2 == 0 { c } else { -c })
}

/// Piotr Wilkin's `gdn_permlanex16_swap` (`ggml_cuda_dpp_permlanex16_swap` in this project's ggml fork): lane i
/// reads lane i xor 16, across the two rows.
#[inline(always)]
pub(crate) fn swap16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(unsafe { permlanex16_u32::<true, false>(b, b, 0x7654_3210, 0xfedc_ba98) })
}

/// Piotr Wilkin's `gdn_dpp_row_xmask` (`ggml_cuda_dpp_row_xmask<M>` in this project's ggml fork): lane i reads
/// lane i xor M within its row of 16.
#[inline(always)]
pub(crate) fn xmask<const CTRL: u32>(x: f32) -> f32 {
    f32::from_bits(unsafe { update_dpp::<CTRL, 0xf, 0xf, true>(0, x.to_bits()) })
}

/// ggml's `warp_reduce_sum<32>` (common.cuh) as this project's ggml fork computes it on RDNA3, after Piotr Wilkin: the
/// xor butterfly 16, 8, 4, 2, 1 as one permlanex16 and four DPP row ops (upstream's `__shfl_xor` loop pairs the same
/// lanes). Partners add the same two values, so every lane ends with the same bits.
#[inline(always)]
pub fn warp_reduce_sum(mut x: f32) -> f32 {
    x += swap16(x);
    x += xmask::<0x168>(x);
    x += xmask::<0x164>(x);
    x += xmask::<0x162>(x);
    x += xmask::<0x161>(x);
    x
}

/// ggml's `block_reduce<SUM, B>` (common.cuh) over a block of B threads: each wave's butterfly, the wave sums through
/// `lds` (B/32 floats), then the butterfly again over them, zeros past the last wave. Every thread gets the same bits.
#[inline(always)]
pub unsafe fn block_reduce_sum<const B: usize>(x: f32, lds: *mut f32) -> f32 {
    let x = warp_reduce_sum(x);
    if B <= 32 { return x; }
    let tid = workitem_id_x() as usize;
    if tid % 32 == 0 { unsafe { *lds.add(tid / 32) = x }; }
    sync_threads();
    warp_reduce_sum(if tid % 32 < B / 32 { unsafe { *lds.add(tid % 32) } } else { 0.0 })
}

/// ggml's `warp_reduce_max<32>`, as the fork computes it on RDNA3: the same butterfly with fmaxf.
#[inline(always)]
pub fn warp_reduce_max(mut x: f32) -> f32 {
    x = fmaxf(x, swap16(x));
    x = fmaxf(x, xmask::<0x168>(x));
    x = fmaxf(x, xmask::<0x164>(x));
    x = fmaxf(x, xmask::<0x162>(x));
    x = fmaxf(x, xmask::<0x161>(x));
    x
}
