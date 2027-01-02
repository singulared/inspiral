// Portions derived from ExLlamaV3 and Kyojin (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! EXL3 trellis decode on the device. The same function, bit for bit, as this project's CPU decode of the format
//! (`crates/exl3`): the window, the `mul1` codebook in two exact f32 steps and one rounding to f16, the
//! fragment-order place.

const MUL1: u32 = 0x83DC_D12D;
const K_INV: f32 = 0.006_767_272_949_218_75;
const K_BIAS: f32 = -10.382_812_5;

/// Codebook `mul1`: a 16-bit state to its weight. Kyojin's `hfma` in fp16 rounds once; here the product and the sum are
/// exact in f32 and the cast is that one rounding (round to nearest even, HIP's mode: build.rs checks it).
#[inline(always)]
pub fn mul1(state: u32) -> f16 {
    let x = state.wrapping_mul(MUL1);
    let h = 1024 + (x & 0xff) + (x >> 8 & 0xff) + (x >> 16 & 0xff) + (x >> 24);
    (h as f32 * K_INV + K_BIAS) as f16
}

/// Ring position `p`'s 16-bit state in a tile of `k` bits per weight: stream bits [(p+1)k − 16, (p+1)k) mod 256k, MSB
/// first in little-endian u32 words. The window starts at most 31 bits into a word, so two words hold it.
#[inline(always)]
pub unsafe fn state(tile: *const u32, k: u32, p: u32) -> u32 {
    let nbits = 256 * k;
    let b0 = ((p + 1) * k + nbits - 16) % nbits;
    let w0 = b0 / 32;
    let pair = unsafe { (*tile.add(w0 as usize) as u64) << 32 | *tile.add(((w0 + 1) % (nbits / 32)) as usize) as u64 };
    (pair >> (48 - b0 % 32)) as u32 & 0xffff
}

/// Where ring position `p = 8t + j` sits in its 16×16 tile, as (row, column): the quantizer's WMMA fragment order.
#[inline(always)]
pub fn place(p: u32) -> (u32, u32) {
    let (t, j) = (p / 8, p % 8);
    let r = 2 * (t % 4) + (j & 1) + if j & 2 != 0 { 8 } else { 0 };
    (r, t / 4 + if j >= 4 { 8 } else { 0 })
}

/// The ring position of tile element (row `r`, column `c`): `place` inverted.
#[inline(always)]
pub fn position(r: u32, c: u32) -> u32 {
    let t = 4 * (c & 7) + ((r & 7) >> 1);
    8 * t + (r & 1) + if r >= 8 { 2 } else { 0 } + if c >= 8 { 4 } else { 0 }
}

/// The transposed dequant's body (`abi::exl3_dequant_t`): a block owns TILES tiles down one tile column. A thread decodes
/// four consecutive rows of one column of one tile — two ring-position pairs, (p, p + 1) adjacent in the ring — and
/// stores them as one 8-byte word; a wave's 32 threads write one column's 16·TILES halves as a single run. K is a
/// constant, so the windows' word and shift arithmetic folds.
#[inline(always)]
pub unsafe fn dequant_t<const K: u32>(trellis: *const u16, w: *mut f16, kts: u32, nts: u32) {
    use inspiral_kernel_abi::exl3_dequant_t::{BLOCK, TILES};
    // tile groups along x: blocks launched one after another fill one column set's runs end to end
    let (kt0, nt, e) = (workgroup_id_x() as usize * TILES as usize, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let (kts, nts, tid) = (kts as usize, nts as usize, workitem_id_x() as usize);
    let per_col = 4 * TILES as usize; // four-row groups per column of the block
    for it in 0..(per_col * 16 / BLOCK as usize) {
        let q = it * BLOCK as usize + tid;
        let (c, g) = (q / per_col, q % per_col);
        let (kt, r) = (kt0 + g / 4, 4 * (g % 4) as u32);
        let tile = unsafe { trellis.add(((e * kts + kt) * nts + nt) * 16 * K as usize) } as *const u32;
        let (p0, p1) = (position(r, c as u32), position(r + 2, c as u32));
        let h = |p: u32| mul1(unsafe { state(tile, K, p) }).to_bits() as u64;
        let v = h(p0) | h(p0 + 1) << 16 | h(p1) << 32 | h(p1 + 1) << 48;
        unsafe { *(w.add((e * nts * 16 + nt * 16 + c) * kts * 16 + kt * 16 + r as usize) as *mut u64) = v };
    }
}

/// A 4-point Hadamard in registers: index bits 0 and 1 of a 128-point transform.
#[inline(always)]
fn h4(a: [f32; 4]) -> [f32; 4] {
    let (s0, d0, s1, d1) = (a[0] + a[1], a[0] - a[1], a[2] + a[3], a[2] - a[3]);
    [s0 + s1, d0 + d1, s0 - s1, d0 - d1]
}

/// Index bits 2..6 of a 128-point Hadamard, lane l holding the indices 4l..4l+3: five butterflies across lanes, the
/// stage of bit m pairing lanes l and l ^ m. The lower lane keeps v + partner, the upper partner − v: one FMA with the
/// lane's sign.
#[inline(always)]
fn h32(mut v: f32, lane: u32) -> f32 {
    let mut m = 1;
    while m < 32 {
        let p = f32::from_bits(unsafe { ds_bpermute(((lane ^ m) * 4) as i32, v.to_bits() as i32) } as u32);
        v = core::intrinsics::fmaf32(v, if lane & m == 0 { 1.0 } else { -1.0 }, p);
        m *= 2;
    }
    v
}

/// Four fp16 in one 8-byte word to f32, the lowest first.
#[inline(always)]
fn unpack4(v: u64) -> [f32; 4] {
    core::array::from_fn(|c| f16::from_bits((v >> (16 * c)) as u16) as f32)
}

#[inline(always)]
fn pack4(a: [f32; 4]) -> u64 {
    (a[0] as f16).to_bits() as u64 | ((a[1] as f16).to_bits() as u64) << 16 | ((a[2] as f16).to_bits() as u64) << 32
        | ((a[3] as f16).to_bits() as u64) << 48
}

/// The fold's body (`abi::exl3_fold`), after Kyojin's reconstruct_had_tile, 256 threads, the grid inputs first:
/// block (ib, ob), so blocks running together fill the same 128 output rows end to end, 256 bytes each (outputs
/// first, they wrote 256 bytes of rows hundreds of MB apart: 9 G weights/s on 4096 -> 24576 against 33 on small shapes). The block lives in LDS in fp16 by output row, U[o][i], each row 32 chunks of four inputs; chunk q of row o
/// sits at q ^ ((o >> 2) mod 32), which keeps both Hadamard phases free of bank conflicts.
/// 1. Decode: a task is four consecutive inputs of one output (rows r..r+3 of one tile column, as `dequant_t`), one
///    8-byte LDS store; a wave's 32 tasks are the 32 chunks of one row.
/// 2. H128 along the outputs: wave w takes chunks 4w..4w+3; lane l holds outputs 4l..4l+3 of a chunk's four inputs, two
///    stages in registers and five across lanes, in f32, back to LDS in fp16 (the one rounding between the axes).
/// 3. H128 along the inputs, a row at a time (wave w rows 16w..), lane l inputs 4l..4l+3: the same stages, then su·sv/128
///    in f32, one rounding to fp16, and the row's 256 bytes stored by the wave as one run.
///
/// `T` (`abi::exl3_fold_t`): the weight stored transposed, [in][out] with the outputs contiguous, for an NN GEMM
/// (Kyojin's layout). Phase 3's rows go back to their LDS slots instead, and 4. mirrors phase 2: wave w
/// chunks 4w..4w+3, lane l rows 4l..4l+3 of a chunk, the 4 × 4 block transposed in registers, each input's four outputs
/// one 8-byte store, so an input's 128 outputs are the wave's 256 bytes in one run. The values pass through LDS as they
/// are: the same weights as fold2's, bit for bit. Launched outputs first, (ob, ib), so blocks running together fill the
/// same 128 input rows end to end.
#[inline(always)]
pub unsafe fn fold2<const K: u32, const T: bool>(trellis: *const u16, suh: *const f32, svh: *const f32, w: *mut f16, kts: u32, nts: u32) {
    use inspiral_kernel_abi::exl3_fold::BLOCK;
    let (gx, gy, tid) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x() as usize);
    let (ib, ob) = if T { (gy, gx) } else { (gx, gy) };
    let (kts, nts) = (kts as usize, nts as usize);
    let (wave, lane) = (tid / 32, (tid % 32) as u32);
    let lds = gpu_launch_sized_workgroup_mem::<u64>();
    let at = |o: usize, q: usize| o * 32 + (q ^ ((o >> 2) & 31));
    for it in 0..(128 * 32 / BLOCK as usize) {
        let t = it * BLOCK as usize + tid;
        let (o, q) = (t / 32, t % 32);
        let (r, c) = (4 * (q % 4) as u32, (o % 16) as u32);
        let tile = unsafe { trellis.add(((8 * ib + q / 4) * nts + 8 * ob + o / 16) * 16 * K as usize) } as *const u32;
        let (p0, p1) = (position(r, c), position(r + 2, c));
        let h = |p: u32| mul1(unsafe { state(tile, K, p) }).to_bits() as u64;
        unsafe { *lds.add(at(o, q)) = h(p0) | h(p0 + 1) << 16 | h(p1) << 32 | h(p1 + 1) << 48 };
    }
    crate::gpu::sync_threads();
    let l = lane as usize;
    for qq in 0..4 {
        let q = 4 * wave + qq;
        // a[j][c]: output 4l + j, input 4q + c
        let mut a: [[f32; 4]; 4] = core::array::from_fn(|j| unpack4(unsafe { *lds.add(at(4 * l + j, q)) }));
        for c in 0..4 {
            let col = h4([a[0][c], a[1][c], a[2][c], a[3][c]]);
            for j in 0..4 { a[j][c] = h32(col[j], lane); }
        }
        for j in 0..4 { unsafe { *lds.add(at(4 * l + j, q)) = pack4(a[j]) }; }
    }
    crate::gpu::sync_threads();
    let su: [f32; 4] = core::array::from_fn(|c| unsafe { *suh.add(128 * ib + 4 * l + c) } * (1.0 / 128.0));
    for rr in 0..16 {
        let o = 16 * wave + rr;
        let x = h4(unpack4(unsafe { *lds.add(at(o, l)) }));
        let sv = unsafe { *svh.add(128 * ob + o) };
        let y: [f32; 4] = core::array::from_fn(|c| h32(x[c], lane) * su[c] * sv);
        if T {
            unsafe { *lds.add(at(o, l)) = pack4(y) };
        } else {
            unsafe { *(w.add((128 * ob + o) * 16 * kts + 128 * ib + 4 * l) as *mut u64) = pack4(y) };
        }
    }
    if T {
        crate::gpu::sync_threads();
        let n = 16 * nts;
        for qq in 0..4 {
            let q = 4 * wave + qq;
            // a[j]: output 4l + j, inputs 4q..4q+3, as fp16 bits
            let a: [u64; 4] = core::array::from_fn(|j| unsafe { *lds.add(at(4 * l + j, q)) });
            for c in 0..4 {
                let col = (0..4).fold(0u64, |v, j| v | ((a[j] >> (16 * c)) & 0xffff) << (16 * j));
                unsafe { *(w.add((128 * ib + 4 * q + c) * n + 128 * ob + 4 * l) as *mut u64) = col };
            }
        }
    }
}

// ---- the decode GEMV spike ---------------------------------------------------------------------------------------
//
// Kyojin's design (exl3_dec.cu) from Rust: a lane decodes one whole 16×16 tile, the bit windows and accumulator slots
// fixed at compile time by a full unroll, the codebook in packed fp16 (one v_pk_fma for two weights), and the products
// in `v_dot2_f32_f16`. Ring positions 8t+j and 8t+j+1 (j even) are rows r and r+1 of one column, so every pair of
// decoded weights meets a pair of activations as one dot2. Neighbouring lanes take neighbouring tiles of a tile row,
// which sit next to each other in memory, so a wave's trellis loads are one contiguous run. The spike stops at
// per-split partial sums; the question it answers is whether rustc keeps all of this in registers, and how fast it is.

use core::arch::amdgpu::{s_barrier, workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::arch::asm;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::intrinsics::simd::simd_shuffle;
use core::mem::transmute;

#[repr(simd)]
#[derive(Clone, Copy)]
pub struct H2(pub [f16; 2]);

/// 16 bytes in one register quad (a plain [u32; 4] carried across a loop stayed on the stack)
#[repr(simd)]
#[derive(Clone, Copy)]
pub struct U32x4(pub [u32; 4]);

/// two quads joined (by `simd_shuffle`: through an array they went to the stack)
#[repr(simd)]
#[derive(Clone, Copy)]
pub struct U32x8(pub [u32; 8]);

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.fdot2"]
    fn fdot2(a: H2, b: H2, c: f32, clamp: bool) -> f32;
    #[link_name = "llvm.amdgcn.sad.u8"]
    fn sad_u8(a: u32, b: u32, c: u32) -> u32;
    #[link_name = "llvm.fma.v2f16"]
    fn fma_h2(a: H2, b: H2, c: H2) -> H2;
    /// mask 0: no instruction is scheduled across it
    #[link_name = "llvm.amdgcn.sched.barrier"]
    fn sched_barrier(mask: i32);
    /// orders this wave's memory operations at the compiler level (a wave's LDS operations run in order)
    #[link_name = "llvm.amdgcn.wave.barrier"]
    fn wave_barrier();
    /// `v_mov_b32_dpp8`: lane i of each group of 8 takes lane sel[i]'s value (sel: eight 3-bit lane indices)
    #[link_name = "llvm.amdgcn.mov.dpp8.i32"]
    fn mov_dpp8(src: u32, sel: u32) -> u32;
    /// `ds_bpermute_b32`: this lane takes the value of the lane at byte address `addr` (lane · 4), through LDS's
    /// crossbar without touching LDS memory
    #[link_name = "llvm.amdgcn.ds.bpermute"]
    fn ds_bpermute(addr: i32, src: i32) -> i32;
}

/// The state of ring position `p` from the tile's words in registers in the low 16 bits, the high 16 bits garbage (`p`
/// and `K` constants after the unroll, so this is one `v_bfe` or `v_alignbit`; the product reads only the low half).
#[inline(always)]
fn window<const K: u32>(w: &[u32; 64], p: u32) -> u32 {
    let nbits = 256 * K;
    let b0 = ((p + 1) * K + nbits - 16) % nbits;
    let w0 = (b0 / 32) as usize;
    let pair = (w[w0] as u64) << 32 | w[(w0 + 1) % (nbits / 32) as usize] as u64;
    (pair >> (48 - b0 % 32)) as u32
}

/// Two states (low 16 bits of `a` and `b`) to their codebook values before the affine map, packed as fp16 bits:
/// {0x6400 + bytesum(a·C), 0x6400 + bytesum(b·C)} mod 2³², C = 0x83DCD12D. Kyojin's product (exl3_dec.cu,
/// EXL3_DEC_PROD 2): `v_pk_mul_lo_u16` puts s·0x83DC into the high half and `v_mad_u32_u16` adds s·0xD12D, two full-rate
/// ops reading only s's low 16 bits, where `v_mul_lo_u32` is one quarter-rate op with a 32-bit literal and needs the
/// window masked; `v_sad_u8` then `v_sad_hi_u8` build the pair already packed. One asm block, so LLVM cannot fold the
/// product back into a multiply. `--cfg exl3_mullo` builds the previous spelling, the timing control.
#[cfg(not(any(exl3_mullo, exl3_nodecode)))]
#[inline(always)]
fn codes(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        asm!("v_pk_mul_lo_u16 {h0}, {a}, {chi} op_sel_hi:[0,1]",
             "v_pk_mul_lo_u16 {h1}, {b}, {chi} op_sel_hi:[0,1]",
             "v_mad_u32_u16 {h0}, {a}, {clo}, {h0}",
             "v_mad_u32_u16 {h1}, {b}, {clo}, {h1}",
             "v_sad_u8 {h0}, {h0}, 0, {acc}",
             "v_sad_hi_u8 {r}, {h1}, 0, {h0}",
             a = in(vgpr32) a, b = in(vgpr32) b, chi = in(sgpr32) 0x83DC_0000u32, clo = in(sgpr32) 0xD12Du32, acc = in(sgpr32) 0x6400_6400u32,
             h0 = out(vgpr32) _, h1 = out(vgpr32) _, r = lateout(vgpr32) r, options(pure, nomem, nostack));
    }
    r
}

#[cfg(exl3_mullo)]
#[inline(always)]
fn codes(a: u32, b: u32) -> u32 {
    unsafe { sad_u8((a & 0xffff).wrapping_mul(MUL1), 0, 0x6400) | sad_u8((b & 0xffff).wrapping_mul(MUL1), 0, 0x6400) << 16 }
}

/// `--cfg exl3_nodecode`, an ablation (timing only, wrong results): the windows go to the dot products without the
/// codebook, so the time left is the loads, the windows and the rest of the kernel.
#[cfg(exl3_nodecode)]
#[inline(always)]
fn codes(a: u32, b: u32) -> u32 {
    a ^ b << 16
}

/// Weights `p` and `p + 1` as a half2: the codebook values, then one packed fp16 FMA for both — the same single
/// rounding as `mul1`.
#[inline(always)]
fn pair<const K: u32>(w: &[u32; 64], p: u32) -> H2 {
    let h = codes(window::<K>(w, p), window::<K>(w, p + 1));
    unsafe { fma_h2(transmute::<u32, H2>(h), H2([K_INV as f16; 2]), H2([K_BIAS as f16; 2])) }
}

/// Ring positions 8T..8T+8 into the tile's columns T/4 and T/4 + 8, against the activation pairs of rows 2(T%4) (+1)
/// and 8 + 2(T%4) (+1).
#[inline(always)]
fn step<const K: u32, const T: u32>(w: &[u32; 64], xp: &[H2; 8], acc: &mut [f32; 16]) {
    let (p, m, c) = (8 * T, (T % 4) as usize, (T / 4) as usize);
    unsafe {
        acc[c] = fdot2(pair::<K>(w, p), xp[m], acc[c], false);
        acc[c] = fdot2(pair::<K>(w, p + 2), xp[4 + m], acc[c], false);
        acc[c + 8] = fdot2(pair::<K>(w, p + 4), xp[m], acc[c + 8], false);
        acc[c + 8] = fdot2(pair::<K>(w, p + 6), xp[4 + m], acc[c + 8], false);
    }
}

macro_rules! steps {
    ($k:ident, $w:expr, $xp:expr, $acc:expr; $($t:literal)*) => { $( step::<$k, $t>($w, $xp, $acc); )* };
}

/// One tile against its 16 activations, into the lane's 16 column sums.
#[inline(always)]
fn tile<const K: u32>(w: &[u32; 64], xp: &[H2; 8], acc: &mut [f32; 16]) {
    steps!(K, w, xp, acc; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
}

/// The spike's kernel body: see `abi::exl3_gemv_spike`. trellis [n][kts, nts, 16K], x f16 [n][16·kts] (already scaled and
/// Hadamard-transformed), part f32 [ksplit][n][16·nts].
#[inline(always)]
pub unsafe fn gemv_spike<const K: u32>(trellis: *const u16, x: *const f16, part: *mut f32, kts: u32, nts: u32) {
    use inspiral_kernel_abi::exl3_gemv_spike::{BLOCK, LDS_BYTES, WAVES};
    crate::gpu::guard(BLOCK, LDS_BYTES);
    let (tid, ks, z) = (workitem_id_x() as usize, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let (lane, wave) = (tid % 32, tid / 32);
    let (kts, nts) = (kts as usize, nts as usize);
    let nt = workgroup_id_x() as usize * 32 + lane;
    let ksplit = crate::gpu::dispatch().grid_size_y as usize;
    let per = kts / ksplit;
    let tw = 16 * K as usize;
    let mut acc = [0f32; 16];
    if nt < nts {
        let mut kt = ks * per + wave;
        while kt < (ks + 1) * per {
            let t = unsafe { trellis.add(((z * kts + kt) * nts + nt) * tw) } as *const u32;
            let mut w = [0u32; 64];
            for i in 0..(8 * K) as usize { w[i] = unsafe { *t.add(i) }; }
            let xv = unsafe { x.add((z * kts + kt) * 16) } as *const H2;
            let mut xp = [H2([0.0; 2]); 8];
            for m in 0..8 { xp[m] = unsafe { *xv.add(m) }; }
            tile::<K>(&w, &xp, &mut acc);
            kt += WAVES as usize;
        }
    }
    // the waves' sums meet in LDS; wave 0 adds them in wave order and writes the split's partial
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    for c in 0..16 { unsafe { *lds.add((wave * 16 + c) * 32 + lane) = acc[c] }; }
    crate::gpu::sync_threads();
    if wave == 0 && nt < nts {
        for c in 0..16 {
            let mut s = 0f32;
            for v in 0..WAVES as usize { s += unsafe { *lds.add((v * 16 + c) * 32 + lane) }; }
            unsafe { *part.add((ks * crate::gpu::dispatch().grid_size_z as usize + z) * nts * 16 + nt * 16 + c) = s };
        }
    }
}

// ---- `exl3_linear`, the decode GEMV -----------------------------------------------------------------------------
//
// y = H(H(x ⊙ suh)/√128 · W_hat)/√128 ⊙ svh for R = 1..4 rows of x, one launch (see `abi::exl3_linear`):
//   * prologue: a block's slice of x, scaled by suh, through the 128-point Hadamard in LDS (f32), rounded to fp16;
//   * main: the spike's lane-per-tile decode; a decoded pair of weights meets every row's activations;
//   * split-k: each block writes its partial sums, and the last of a column group's blocks to arrive (a counter that
//     block resets) adds them in split order — the same order every launch — and finishes: output Hadamard, ⊙ svh.

use core::sync::atomic::{compiler_fence, fence, AtomicU32, Ordering};

use inspiral_kernel_abi::exl3_share::PER;

use crate::wmma::{wmma_f32_16x16x16_f16, F16x16, F32x8};

const RS2: f32 = 0.088_388_347_648_318_44; // 1/√128

/// The 128-point Hadamard (Sylvester order) of every 128-block of `v[..n]` in LDS, in place, f32: a block's threads
/// share the butterflies of each stage.
#[inline(always)]
unsafe fn hadamard_lds(v: *mut f32, n: usize, tid: usize, threads: usize) {
    let mut h = 1;
    while h < 128 {
        let mut q = tid;
        while q < n / 2 {
            // the q-th butterfly of this stage: within each 2h-group, element i pairs with i + h
            let (g, o) = (q / h, q % h);
            let i = g * 2 * h + o;
            let (a, b) = unsafe { (*v.add(i), *v.add(i + h)) };
            unsafe { *v.add(i) = a + b; *v.add(i + h) = a - b; }
            q += threads;
        }
        crate::gpu::sync_threads();
        h *= 2;
    }
}

/// The step of `step` with R rows: each decoded pair meets every row's activation pair.
#[inline(always)]
fn step_r<const K: u32, const T: u32, const R: usize>(w: &[u32; 64], xp: &[[H2; 8]; R], acc: &mut [[f32; 16]; R]) {
    let (p, m, c) = (8 * T, (T % 4) as usize, (T / 4) as usize);
    let (a, b, d, e) = (pair::<K>(w, p), pair::<K>(w, p + 2), pair::<K>(w, p + 4), pair::<K>(w, p + 6));
    for r in 0..R {
        unsafe {
            acc[r][c] = fdot2(a, xp[r][m], acc[r][c], false);
            acc[r][c] = fdot2(b, xp[r][4 + m], acc[r][c], false);
            acc[r][c + 8] = fdot2(d, xp[r][m], acc[r][c + 8], false);
            acc[r][c + 8] = fdot2(e, xp[r][4 + m], acc[r][c + 8], false);
        }
    }
}

macro_rules! steps_r {
    ($k:ident, $r:ident, $w:expr, $xp:expr, $acc:expr; $($t:literal)*) => { $( step_r::<$k, $t, $r>($w, $xp, $acc); )* };
}

#[inline(always)]
fn tile_r<const K: u32, const R: usize>(w: &[u32; 64], xp: &[[H2; 8]; R], acc: &mut [[f32; 16]; R]) {
    steps_r!(K, R, w, xp, acc; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
}

/// The kernel body; see `abi::exl3_linear`. `rows` (1..=8) in chunks of R: block x = column group · chunks + chunk, so a
/// weight block's chunks dispatch side by side and share its reads.
#[inline(always)]
pub unsafe fn linear<const K: u32, const R: usize>(x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32,
                                                    part: *mut f32, counters: *mut u32, kts: u32, nts: u32, rows: u32) {
    use inspiral_kernel_abi::exl3_linear::{BLOCK, COLS, WAVES};
    let (tid, wx, ks) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (lane, wave) = (tid % 32, tid / 32);
    let (kts, nts) = (kts as usize, nts as usize);
    let (inf, outf) = (16 * kts, 16 * nts);
    let ksplit = crate::gpu::dispatch().grid_size_y as usize;
    // this block's chunk: rows ch·R .. ch·R + nr; a short last chunk computes its last row in the padding slots
    // and stores only its own rows
    let chunks = (rows as usize).div_ceil(R);
    let (cg, ch) = (wx / chunks, wx % chunks);
    let nr = (rows as usize - ch * R).min(R);
    let groups = nts.div_ceil(COLS as usize);
    let (x, y) = unsafe { (x.add(ch * R * inf), y.add(ch * R * outf)) };
    let (part, counters) = unsafe { (part.add(ch * groups * ksplit * R * COLS as usize * 16), counters.add(ch * groups)) };
    let per = kts / ksplit; // tile rows of this split, a multiple of 8 (whole 128-blocks)
    let len = per * 16; // its activations per row
    let i0 = ks * len;
    // LDS: an f32 work area (the prologue's Hadamard, the waves' sums, the epilogue), then the fp16 activations
    let work = gpu_launch_sized_workgroup_mem::<f32>();
    let wlen = inspiral_kernel_abi::exl3_linear::work_floats(per as u32, R as u32) as usize;
    let xh = unsafe { work.add(wlen) } as *mut f16;

    // prologue: x ⊙ suh, Hadamard, ÷√128, to fp16
    for r in 0..R {
        let rx = r.min(nr - 1);
        let mut i = tid;
        while i < len { unsafe { *work.add(r * len + i) = *x.add(rx * inf + i0 + i) * *suh.add(i0 + i) }; i += BLOCK as usize; }
    }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(work, R * len, tid, BLOCK as usize) };
    let mut i = tid;
    while i < R * len { unsafe { *xh.add(i) = (*work.add(i) * RS2) as f16 }; i += BLOCK as usize; }
    crate::gpu::sync_threads();

    // main: lane = tile column of the group, wave = every WAVES-th tile row of the split
    let nt = cg * COLS as usize + lane;
    let mut acc = [[0f32; 16]; R];
    if nt < nts {
        let tw = 16 * K as usize;
        let mut kt = wave;
        while kt < per {
            // `--cfg exl3_nodram`, an ablation (timing only, wrong results): the tile rows cycle through the split's first 8,
            // which stay in cache, so the time left is the decode and the rest of the kernel
            #[cfg(exl3_nodram)]
            let t = unsafe { trellis.add(((ks * per + kt % 8) * nts + nt) * tw) } as *const u32;
            #[cfg(not(exl3_nodram))]
            let t = unsafe { trellis.add(((ks * per + kt) * nts + nt) * tw) } as *const u32;
            let mut w = [0u32; 64];
            for i in 0..(8 * K) as usize { w[i] = unsafe { *t.add(i) }; }
            let mut xp = [[H2([0.0; 2]); 8]; R];
            for r in 0..R {
                let xv = unsafe { xh.add(r * len + kt * 16) } as *const H2;
                for m in 0..8 { xp[r][m] = unsafe { *xv.add(m) }; }
            }
            tile_r::<K, R>(&w, &xp, &mut acc);
            kt += WAVES as usize;
        }
    }
    // the waves' sums meet in LDS (the work area is free again); wave 0 adds them in wave order: the split's partial
    for r in 0..R { for c in 0..16 { unsafe { *work.add(((wave * R + r) * 16 + c) * 32 + lane) = acc[r][c] }; } }
    crate::gpu::sync_threads();
    let cols = COLS as usize * 16; // outputs per group
    let pbase = (cg * ksplit + ks) * R * cols;
    if wave == 0 && nt < nts {
        for r in 0..R {
            for c in 0..16 {
                let mut s = 0f32;
                for v in 0..WAVES as usize { s += unsafe { *work.add(((v * R + r) * 16 + c) * 32 + lane) }; }
                unsafe { *part.add(pbase + r * cols + lane * 16 + c) = s };
            }
        }
    }
    // arrival: the partial is out before the count goes up; the last block sees every other block's partial
    fence(Ordering::Release);
    crate::gpu::sync_threads();
    let flag = unsafe { work.add(wlen - 1) } as *mut u32;
    if tid == 0 {
        let n = unsafe { AtomicU32::from_ptr(counters.add(cg)) }.fetch_add(1, Ordering::AcqRel);
        unsafe { *flag = (n as usize == ksplit - 1) as u32 };
    }
    crate::gpu::sync_threads();
    if unsafe { *flag } == 0 { return; }
    fence(Ordering::Acquire);

    // epilogue (the last block of the group): the splits in order, then the output Hadamard and svh
    let valid = (nts - cg * COLS as usize).min(COLS as usize) * 16; // a multiple of 128: nts is a multiple of 8
    let mut q = tid;
    while q < R * valid {
        let (r, o) = (q / valid, q % valid);
        let mut s = 0f32;
        for k in 0..ksplit { s += unsafe { *part.add((cg * ksplit + k) * R * cols + r * cols + o) }; }
        unsafe { *work.add(r * valid + o) = s };
        q += BLOCK as usize;
    }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(work, R * valid, tid, BLOCK as usize) };
    let o0 = cg * cols;
    let mut q = tid;
    while q < nr * valid {
        let (r, o) = (q / valid, q % valid);
        unsafe { *y.add(r * outf + o0 + o) = *work.add(q) * RS2 * *svh.add(o0 + o) };
        q += BLOCK as usize;
    }
    if tid == 0 { unsafe { AtomicU32::from_ptr(counters.add(cg)) }.store(0, Ordering::Relaxed); }
}

/// The body of `exl3_share`; see `abi::exl3_share`. A slot's rank is the number of slots before it that name its
/// expert; each PER-th rank opens a place.
#[inline(always)]
pub unsafe fn share(ids: *const i32, table: *mut i32, slots: u32) {
    use inspiral_kernel_abi::exl3_share::{BLOCK, MAX_SLOTS, PLACE};
    let (tid, slots, per) = (workitem_id_x() as usize, slots as usize, PER as usize);
    let (place, step) = (PLACE as usize, BLOCK as usize);
    let expert = gpu_launch_sized_workgroup_mem::<i32>();
    let rank = unsafe { expert.add(MAX_SLOTS as usize) }.cast::<u32>();
    let at = unsafe { rank.add(MAX_SLOTS as usize) };
    let mut s = tid;
    while s < slots { unsafe { *expert.add(s) = *ids.add(s) }; s += step; }
    crate::gpu::sync_threads();
    // the slots from `from` to `to` that name slot s's expert
    let named = |s: usize, from: usize, to: usize| {
        (from..to).fold(0u32, |n, o| unsafe { n + (*expert.add(o) == *expert.add(s)) as u32 })
    };
    let mut s = tid;
    while s < slots { unsafe { *rank.add(s) = named(s, 0, s) }; s += step; }
    crate::gpu::sync_threads();
    let opens = |s: usize| unsafe { *rank.add(s) as usize % per == 0 };
    let places = |to: usize| (0..to).fold(0usize, |n, s| n + opens(s) as usize);
    let used = places(slots);
    let mut s = tid;
    while s < slots {
        if opens(s) {
            let (p, n) = (places(s), (named(s, s, slots) as usize).min(per));
            unsafe {
                *at.add(s) = p as u32;
                let to = table.add(p * place);
                *to = *expert.add(s);
                *to.add(1) = n as i32;
                for m in n..per { *to.add(2 + m) = -1; }
            }
        }
        if s >= used {
            unsafe {
                let to = table.add(s * place);
                *to = -1;
                *to.add(1) = 0;
                for m in 0..per { *to.add(2 + m) = -1; }
            }
        }
        s += step;
    }
    crate::gpu::sync_threads();
    let mut s = tid;
    while s < slots {
        let r = unsafe { *rank.add(s) } as usize;
        // the slot that opened the place of this one
        let first = (0..=s).fold(s, |first, o| {
            let it = unsafe { *expert.add(o) == *expert.add(s) && *rank.add(o) as usize == r - r % per };
            if it { o } else { first }
        });
        unsafe { *table.add(*at.add(first) as usize * place + 2 + r % per) = s as i32 };
        s += step;
    }
}

/// What a block of `linear_shared` is: its split of `per` tile rows out of `nts` columns, its group's first column, and
/// its thread's wave and lane.
struct Shared {
    nts: usize,
    per: usize,
    first: usize,
    wave: usize,
    lane: usize,
}

/// The partial sums of N slots: the tiles of each lane's column, `tiles` the first of them, decoded once and multiplied
/// with each slot's activations in `xh`, then the waves' sums through `work`, which may be the bytes of `xh`, to the
/// slot's place in `to`. Code of its own for each N, so that an expert with one slot pays for no other.
#[inline(always)]
unsafe fn products<const K: u32, const N: usize>(b: &Shared, tiles: *const u16, xh: *const f16, work: *mut f32,
                                                 to: [*mut f32; N]) {
    use inspiral_kernel_abi::exl3_linear::WAVES;
    let mut acc = [[0f32; 16]; N];
    let nt = b.first + b.lane;
    if nt < b.nts {
        let mut kt = b.wave;
        while kt < b.per {
            let t = unsafe { tiles.add((kt * b.nts + nt) * 16 * K as usize) } as *const u32;
            let mut w = [0u32; 64];
            for i in 0..(8 * K) as usize { w[i] = unsafe { *t.add(i) }; }
            let mut xp = [[H2([0.0; 2]); 8]; N];
            for r in 0..N {
                let xv = unsafe { xh.add((r * b.per + kt) * 16) } as *const H2;
                for m in 0..8 { xp[r][m] = unsafe { *xv.add(m) }; }
            }
            tile_r::<K, N>(&w, &xp, &mut acc);
            kt += WAVES as usize;
        }
    }
    // the activations are done with: their bytes take the waves' sums
    crate::gpu::sync_threads();
    for r in 0..N {
        for c in 0..16 { unsafe { *work.add((b.wave * 16 + c) * 32 + b.lane) = acc[r][c] }; }
        crate::gpu::sync_threads();
        if b.wave == 0 && nt < b.nts {
            for c in 0..16 {
                let mut s = 0f32;
                for v in 0..WAVES as usize { s += unsafe { *work.add((v * 16 + c) * 32 + b.lane) }; }
                unsafe { *to[r].add(b.lane * 16 + c) = s };
            }
        }
        if r + 1 < N { crate::gpu::sync_threads(); }
    }
}

/// The body of `exl3_linear_shared`; see `abi::exl3_linear_shared`. `linear`'s at one row for each of the `n` slots of
/// the place, and the tiles decoded once for all of them: the same operations on a slot's numbers in the same order.
/// The slots' Hadamards and sums go one after the other through one work area of the LDS.
#[inline(always)]
pub unsafe fn linear_shared<const K: u32>(x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32,
                                          y: *mut f32, part: *mut f32, counters: *mut u32,
                                          slots: [usize; PER as usize], n: usize,
                                          kts: u32, nts: u32, x_div: usize) {
    use inspiral_kernel_abi::exl3_linear::{BLOCK, COLS, WAVES};
    let (tid, cg, ks) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (lane, wave) = (tid % 32, tid / 32);
    let (kts, nts) = (kts as usize, nts as usize);
    let (inf, outf, cols, step) = (16 * kts, 16 * nts, COLS as usize * 16, BLOCK as usize);
    let ksplit = crate::gpu::dispatch().grid_size_y as usize;
    let groups = nts.div_ceil(COLS as usize);
    let per = kts / ksplit;
    let len = per * 16;
    let i0 = ks * len;
    let work = gpu_launch_sized_workgroup_mem::<f32>();
    let xh = unsafe { work.add(len) } as *mut f16;

    // prologue: x ⊙ suh, Hadamard, ÷√128, to fp16
    for r in 0..slots.len() {
        if r < n {
            let from = slots[r] / x_div * inf + i0;
            let mut i = tid;
            while i < len { unsafe { *work.add(i) = *x.add(from + i) * *suh.add(i0 + i) }; i += step; }
            crate::gpu::sync_threads();
            unsafe { hadamard_lds(work, len, tid, step) };
            let mut i = tid;
            while i < len { unsafe { *xh.add(r * len + i) = (*work.add(i) * RS2) as f16 }; i += step; }
        }
    }
    crate::gpu::sync_threads();

    // main: lane = tile column of the group, wave = every WAVES-th tile row of the split
    let block = Shared { nts, per, first: cg * COLS as usize, wave, lane };
    let tiles = unsafe { trellis.add(ks * per * nts * 16 * K as usize) };
    let to = |r: usize| unsafe { part.add(((slots[r] * groups + cg) * ksplit + ks) * cols) };
    unsafe {
        match n {
            1 => products::<K, 1>(&block, tiles, xh, work, [to(0)]),
            2 => products::<K, 2>(&block, tiles, xh, work, [to(0), to(1)]),
            _ => core::intrinsics::abort(),
        }
    }
    // arrival: the partials are out before the count goes up; the last block sees every other block's partials
    fence(Ordering::Release);
    crate::gpu::sync_threads();
    let flag = work as *mut u32;
    if tid == 0 {
        let arrived = unsafe { AtomicU32::from_ptr(counters.add(cg)) }.fetch_add(1, Ordering::AcqRel);
        unsafe { *flag = (arrived as usize == ksplit - 1) as u32 };
    }
    crate::gpu::sync_threads();
    if unsafe { *flag } == 0 { return; }
    fence(Ordering::Acquire);
    // every thread has read the flag before its bytes are written
    crate::gpu::sync_threads();

    // epilogue (the last block of the group): the splits in order, then the output Hadamard and svh
    let valid = (nts - cg * COLS as usize).min(COLS as usize) * 16;
    let o0 = cg * cols;
    for r in 0..slots.len() {
        if r < n {
            let from = unsafe { part.add((slots[r] * groups + cg) * ksplit * cols) };
            let mut o = tid;
            while o < valid {
                let mut s = 0f32;
                for k in 0..ksplit { s += unsafe { *from.add(k * cols + o) }; }
                unsafe { *work.add(o) = s };
                o += step;
            }
            crate::gpu::sync_threads();
            unsafe { hadamard_lds(work, valid, tid, step) };
            let mut o = tid;
            while o < valid {
                unsafe { *y.add(slots[r] * outf + o0 + o) = *work.add(o) * RS2 * *svh.add(o0 + o) };
                o += step;
            }
        }
    }
    if tid == 0 { unsafe { AtomicU32::from_ptr(counters.add(cg)) }.store(0, Ordering::Relaxed); }
}

// ---- the grouped expert GEMM for prefill ------------------------------------------------------------------------
//
// After Kyojin's mpw (`mpw_gemm_kernel`, exl3_moe_prefill.cu), with tile sizes of its own: the slots sorted by expert,
// one block per (expert, 64-row tile, 128 output columns), the trellis tiles of each 64-input step (4 tile rows)
// decoded once into LDS in v_wmma B-fragment order and shared by the block's 8 waves, the products in
// v_wmma_f32_16x16x16_f16. The decoded weights are `mul1`'s, bit for bit the reference arm's dequant; only the order of
// the sums differs.


/// Every outstanding memory operation, then the workgroup barrier: the route kernel's LDS atomics may go out as flat
/// operations, which count on vmcnt too.
#[inline(always)]
fn barrier_all() {
    compiler_fence(Ordering::SeqCst);
    unsafe { asm!("s_waitcnt vmcnt(0) lgkmcnt(0)", "s_waitcnt_vscnt null, 0", options(nostack)) };
    s_barrier();
    compiler_fence(Ordering::SeqCst);
}

/// The route kernel's body; see `abi::exl3_moe_gemm`.
#[inline(always)]
pub unsafe fn moe_route(ids: *const i32, slots: u32, experts: u32, meta: *mut i32, mt: u32) {
    use inspiral_kernel_abi::exl3_moe_gemm::{MAX_EXPERTS, ROUTE_BLOCK};
    let tid = workitem_id_x() as usize;
    let (slots, experts, step) = (slots as usize, experts as usize, ROUTE_BLOCK as usize);
    let cnt = gpu_launch_sized_workgroup_mem::<u32>();
    let fill = unsafe { cnt.add(MAX_EXPERTS as usize) };
    let expert = |s: usize| (unsafe { *ids.add(s) }.max(0) as usize).min(experts - 1);
    let mut e = tid;
    while e < experts { unsafe { *cnt.add(e) = 0 }; e += step; }
    barrier_all();
    let mut s = tid;
    while s < slots { unsafe { AtomicU32::from_ptr(cnt.add(expert(s))) }.fetch_add(1, Ordering::Relaxed); s += step; }
    barrier_all();
    let (order, ntiles) = unsafe { (meta.add(experts + 1), meta.add(experts + 1 + slots)) };
    if tid == 0 {
        let (mut off, mut nt) = (0u32, 0usize);
        for e in 0..experts {
            let c = unsafe { *cnt.add(e) };
            unsafe { *meta.add(e) = off as i32; *fill.add(e) = off };
            for m in 0..c.div_ceil(mt) { unsafe { *ntiles.add(1 + nt) = (e << 16 | m as usize) as i32 }; nt += 1; }
            off += c;
        }
        unsafe { *meta.add(experts) = off as i32; *ntiles = nt as i32 };
    }
    barrier_all();
    let mut s = tid;
    while s < slots {
        let pos = unsafe { AtomicU32::from_ptr(fill.add(expert(s))) }.fetch_add(1, Ordering::Relaxed);
        unsafe { *order.add(pos as usize) = s as i32 };
        s += step;
    }
}

/// Column c of a trellis tile as its 16 rows in fp16, packed in pairs in row order (rows 2i, 2i+1 at i; rows 2i+8, 2i+9 at
/// 4+i). `s` holds the tile's words (c%8)·K − 1 .. (c%8)·K + K (mod 8K): column c's ring positions 32(c%8) + 8i + 4H + j
/// (H = c/8, i, j < 4) start word-aligned, so with H a constant every window is at a compile-time offset of `s`, as in
/// the decode kernels, and the weights are theirs: `codes`, then one fp16 FMA a pair. Stored as two 16-byte rows at `dst`.
#[inline(always)]
fn column<const K: u32, const H: u32>(s: &[u32; 7], dst: *mut [u32; 4]) {
    let win = |i: u32, j: u32| {
        let b = (8 * i + 4 * H + j + 1) * K + 16; // the window's end, in bits from the start of s[0], less 16
        let m = (b / 32) as usize;
        (((s[m] as u64) << 32 | s[m + 1] as u64) >> (48 - b % 32)) as u32
    };
    let mut out = [0u32; 8];
    for i in 0..4u32 {
        for jp in 0..2u32 {
            let h = codes(win(i, 2 * jp), win(i, 2 * jp + 1));
            let v = unsafe { fma_h2(transmute::<u32, H2>(h), H2([K_INV as f16; 2]), H2([K_BIAS as f16; 2])) };
            out[(4 * jp + i) as usize] = unsafe { transmute::<H2, u32>(v) };
        }
    }
    unsafe { *dst = [out[0], out[1], out[2], out[3]]; *dst.add(1) = [out[4], out[5], out[6], out[7]] };
}

/// `exl3_rot`'s body; see `abi::exl3_rot`: this block's CHUNK of row y.
#[inline(always)]
pub unsafe fn rot(x: *const f32, pre: *const f32, post: *const f32, y: *mut f32, y16: *mut f16, d: u32) {
    use inspiral_kernel_abi::exl3_rot::{BLOCK, CHUNK};
    let (tid, ch, r) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (d, step) = (d as usize, BLOCK as usize);
    let c0 = ch * CHUNK as usize;
    let n = (d - c0).min(CHUNK as usize); // a multiple of 128
    let work = gpu_launch_sized_workgroup_mem::<f32>();
    let src = unsafe { x.add(r * d + c0) };
    let mut c = tid;
    while c < n {
        unsafe { *work.add(c) = if pre.is_null() { *src.add(c) } else { *src.add(c) * *pre.add(c0 + c) } };
        c += step;
    }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(work, n, tid, step) };
    let mut c = tid;
    while c < n {
        let v = unsafe { *work.add(c) } * RS2;
        let v = if post.is_null() { v } else { v * unsafe { *post.add(c0 + c) } };
        // y16 set: the output in fp16 (the dense GEMM's input), else f32 into y
        if y16.is_null() { unsafe { *y.add(r * d + c0 + c) = v } } else { unsafe { *y16.add(r * d + c0 + c) = v as f16 } }
        c += step;
    }
}

/// The gather's body; see `abi::exl3_moe_gemm`: block i writes slot order[i]'s input, rotated by its expert's suh and
/// H128, to a's row i in fp16.
#[inline(always)]
pub unsafe fn moe_gather(x: *const f32, ids: *const i32, meta: *const i32, suh: *const f32, a: *mut f16, experts: u32, inf: u32, x_div: u32) {
    use inspiral_kernel_abi::exl3_moe_gemm::GATHER_BLOCK;
    let (tid, i, step) = (workitem_id_x() as usize, workgroup_id_x() as usize, GATHER_BLOCK as usize);
    let inf = inf as usize;
    let s = unsafe { *meta.add(experts as usize + 1 + i) } as usize;
    let e = (unsafe { *ids.add(s) }.max(0) as usize).min(experts as usize - 1);
    let work = gpu_launch_sized_workgroup_mem::<f32>();
    let (src, sc, dst) = unsafe { (x.add(s / x_div as usize * inf), suh.add(e * inf), a.add(i * inf)) };
    let mut c = tid;
    while c < inf { unsafe { *work.add(c) = *src.add(c) * *sc.add(c) }; c += step; }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(work, inf, tid, step) };
    let mut c = tid;
    while c < inf { unsafe { *dst.add(c) = (*work.add(c) * RS2) as f16 }; c += step; }
}

/// The act's body: row i of `gu` (gate, rows 0..slots, then up, both f32 in expert order) through ggml's clamped SwiGLU
/// (`min(g, L)` and `clamp(u, -L, L)`, `g / (1 + expf(-g)) * u`, the device's expf), then down's input transform as the
/// gather does it (⊙ suh of row i's expert, H128, ÷√128, fp16) into row i of `a`: the down GEMM's A, in the same order.
#[inline(always)]
pub unsafe fn moe_act(gu: *const f32, ids: *const i32, meta: *const i32, suh: *const f32, a: *mut f16, experts: u32, inter: u32, slots: u32,
                      limit: f32) {
    use inspiral_kernel_abi::exl3_moe_gemm::GATHER_BLOCK;
    let (tid, i, step) = (workitem_id_x() as usize, workgroup_id_x() as usize, GATHER_BLOCK as usize);
    let (inter, slots) = (inter as usize, slots as usize);
    let s = unsafe { *meta.add(experts as usize + 1 + i) } as usize;
    let e = (unsafe { *ids.add(s) }.max(0) as usize).min(experts as usize - 1);
    let work = gpu_launch_sized_workgroup_mem::<f32>();
    let (g, u, sc, dst) = unsafe { (gu.add(i * inter), gu.add((slots + i) * inter), suh.add(e * inter), a.add(i * inter)) };
    let mut c = tid;
    while c < inter {
        let (gv, uv) = unsafe { ((*g.add(c)).min(limit), (*u.add(c)).min(limit).max(-limit)) };
        let act = gv / (1.0 + crate::gpu::expf(-gv)) * uv;
        unsafe { *work.add(c) = act * *sc.add(c) };
        c += step;
    }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(work, inter, tid, step) };
    let mut c = tid;
    while c < inter { unsafe { *dst.add(c) = (*work.add(c) * RS2) as f16 }; c += step; }
}

/// The grouped GEMM's body at K bits; see `abi::exl3_moe_gemm`. `a` is the gather's fp16 rows in expert order, so a tile's
/// rows are contiguous. The next step's A and trellis words load into registers while this step multiplies.
#[inline(always)]
pub unsafe fn moe_gemm<const K: u32>(a: *const f16, trellis: *const u16, meta: *const i32, svh: *const f32, y: *mut f32, slots: u32,
                                     experts: u32, kts: u32, nts: u32) {
    use inspiral_kernel_abi::exl3_moe_gemm::{KS, MT, NT, ROW};
    // block x = the column group (fastest: a row tile's groups run side by side and share its rows of A in the cache)
    let (tid, by, bx) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (slots, experts, kts, nts) = (slots as usize, experts as usize, kts as usize, nts as usize);
    let (mt_, nt_, row, ks_) = (MT as usize, NT as usize, ROW as usize, KS as usize);
    let order = unsafe { meta.add(experts + 1) };
    if bx >= unsafe { *meta.add(experts + 1 + slots) } as usize { return; }
    let tile = unsafe { *meta.add(experts + 2 + slots + bx) } as usize;
    let (e, m) = (tile >> 16, tile & 0xffff);
    let r0 = unsafe { *meta.add(e) } as usize + m * mt_;
    let nr = (unsafe { *meta.add(e + 1) } as usize - r0).min(mt_);
    let (inf, outf) = (16 * kts, 16 * nts);
    // LDS: A [MT rows][ROW] fp16, B [NT columns][ROW] fp16 (a column's inputs contiguous, as a B fragment reads them)
    let lds = gpu_launch_sized_workgroup_mem::<F16x16>();
    let a_lds = lds.cast::<f16>();
    let b_lds = unsafe { a_lds.add(mt_ * row) };
    let (wave, lane) = (tid / 32, tid % 32);
    let (rg, cq) = (wave % 2, wave / 2); // this wave's 32 rows and 32 columns of the product
    // A: this thread's row and 16 inputs (two 16-byte chunks) of a step; rows past the tile read row 0 and store zeros
    let (arow, akq) = (tid / 4, (tid % 4) * 16);
    let a_live = arow < nr;
    let a_src = unsafe { a.add((r0 + if a_live { arow } else { 0 }) * inf + akq) }.cast::<U32x4>();
    let nt0 = by * nt_ / 16; // the block's first tile column
    let nw = 8 * K as usize; // words a tile
    // decode: this wave's columns c = 8·hh + lane%8 (hh uniform in the wave), of tiles g·4 + lane/8 (+ 16u)
    let (hh, g) = (wave % 2, wave / 2);
    let cc = lane % 8;
    // the two tiles this lane decodes a step: (kk, nn) = (u·2 + (g·4 + lane/8) / 8, (g·4 + lane/8) % 8), u = 0, 1
    let tq = g * 4 + lane / 8;
    let (kk0, kk1, nn) = (tq / 8, 2 + tq / 8, tq % 8);
    let words = |kt: usize, kk: usize| -> [u32; 7] {
        let t = unsafe { trellis.add(((e * kts + kt + kk) * nts + nt0 + nn) * 16 * K as usize) }.cast::<u32>();
        let mut s = [0u32; 7];
        for mi in 0..K as usize + 2 { s[mi] = unsafe { *t.add((cc * K as usize + nw - 1 + mi) % nw) }; }
        s
    };
    let a_load = |kt: usize| -> (U32x4, U32x4) { let src = unsafe { a_src.add(kt * 2) }; unsafe { (*src, *src.add(1)) } };
    let (mut sa0, mut sa1) = a_load(0);
    let zero = U32x4([0; 4]);
    let (mut sw0, mut sw1) = (words(0, kk0), words(0, kk1));
    let mut acc = [[F32x8([0.0; 8]); 2]; 2];
    let mut kt = 0;
    while kt < kts {
        let dst = unsafe { a_lds.add(arow * row + akq) }.cast::<U32x4>();
        unsafe { *dst = if a_live { sa0 } else { zero }; *dst.add(1) = if a_live { sa1 } else { zero } };
        let d0 = unsafe { b_lds.add((nn * 16 + hh * 8 + cc) * row + kk0 * 16) }.cast::<[u32; 4]>();
        let d1 = unsafe { b_lds.add((nn * 16 + hh * 8 + cc) * row + kk1 * 16) }.cast::<[u32; 4]>();
        if hh == 0 { column::<K, 0>(&sw0, d0); column::<K, 0>(&sw1, d1); } else { column::<K, 1>(&sw0, d0); column::<K, 1>(&sw1, d1); }
        if kt + ks_ < kts {
            (sa0, sa1) = a_load(kt + ks_);
            (sw0, sw1) = (words(kt + ks_, kk0), words(kt + ks_, kk1));
        }
        crate::gpu::sync_threads();
        for ks in 0..ks_ {
            let fa = [0, 1].map(|i| unsafe { *a_lds.add((32 * rg + 16 * i + lane % 16) * row + ks * 16).cast::<F16x16>() });
            let fb = [0, 1].map(|j| unsafe { *b_lds.add((32 * cq + 16 * j + lane % 16) * row + ks * 16).cast::<F16x16>() });
            for i in 0..2 { for j in 0..2 { acc[i][j] = unsafe { wmma_f32_16x16x16_f16(fa[i], fb[j], acc[i][j]) }; } }
            // one slice's fragments live at a time: hoisted, the four slices' took 128 VGPRs
            unsafe { sched_barrier(0) };
        }
        crate::gpu::sync_threads();
        kt += ks_;
    }
    // epilogue: the MT × NT product into LDS (the loop's last barrier freed A and B), result element v of lane l being
    // C[2v + l/16][l%16] of its 16×16 tile; then each row's 128 columns through H128, ÷√128, ⊙ svh of the expert
    let cl = lds.cast::<f32>();
    for i in 0..2 {
        for j in 0..2 {
            let vals = unsafe { transmute::<F32x8, [f32; 8]>(acc[i][j]) };
            for v in 0..8 {
                let r = 32 * rg + 16 * i + 2 * v + lane / 16;
                unsafe { *cl.add(r * nt_ + 32 * cq + 16 * j + lane % 16) = vals[v] };
            }
        }
    }
    crate::gpu::sync_threads();
    unsafe { hadamard_lds(cl, mt_ * nt_, tid, 256) };
    let o0 = nt0 * 16;
    let sv = unsafe { svh.add(e * outf + o0) };
    let mut q = tid;
    while q < nr * nt_ {
        let (r, o) = (q / nt_, q % nt_);
        let s = unsafe { *order.add(r0 + r) } as usize;
        unsafe { *y.add(s * outf + o0 + o) = *cl.add(q) * RS2 * *sv.add(o) };
        q += 256;
    }
}

/// The grouped GEMM at K bits (2 or 3: the experts'), after Kyojin's mpw2; see `abi::exl3_moe_gemm`. A block owns
/// a tile of up to MT2 rows of one expert (the whole expert below 129 rows, so its weights decode once, not once per 64
/// rows) and NT2 columns; wave w owns the 32 columns of tile columns 2w, 2w + 1 for all the tile's rows, so an A fragment
/// read from LDS feeds two WMMAs. Each step it decodes its own B (2 × KS2 trellis tiles, a lane one tile's columns c and
/// c + 8 from the same window: its own K words, loaded contiguous, and a word from each neighbour lane by DPP8) into a
/// wave-private LDS stage, read back with no block barrier, and multiplies only the
/// live 16-row groups. A, the only shared operand, is double-buffered in LDS (one block barrier a step); the next step's
/// A and words load into registers while this one multiplies. LDS is Kyojin's layout, unpadded (32 KB: three blocks a
/// WGP where padded rows fit two, 1.4x): A's 16-byte chunks XOR-swizzled by row, B in fragment order. The sums run in
/// `moe_gemm`'s order: the output is its, bit for bit. The epilogue is `moe_gemm`'s, 32 rows a pass; with `expert_order`
/// row i of y is the gathered row i (gate and up for `moe_act`), else slot order[i]'s.
#[inline(always)]
pub unsafe fn moe_gemm2<const K: u32>(a: *const f16, trellis: *const u16, meta: *const i32, svh: *const f32, y: *mut f32, slots: u32,
                                      experts: u32, kts: u32, nts: u32, expert_order: bool) {
    use inspiral_kernel_abi::exl3_moe_gemm::{KS2, MT2, NT2};
    let (tid, by, bx) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (slots, experts, kts, nts) = (slots as usize, experts as usize, kts as usize, nts as usize);
    let (mt_, nt_, ks_) = (MT2 as usize, NT2 as usize, KS2 as usize);
    let row = 16 * ks_; // halves an LDS row of A
    let order = unsafe { meta.add(experts + 1) };
    if bx >= unsafe { *meta.add(experts + 1 + slots) } as usize { return; }
    let tile = unsafe { *meta.add(experts + 2 + slots + bx) } as usize;
    let (e, m) = (tile >> 16, tile & 0xffff);
    let r0 = unsafe { *meta.add(e) } as usize + m * mt_;
    let nr = (unsafe { *meta.add(e + 1) } as usize - r0).min(mt_);
    let rgs = nr.div_ceil(16); // live 16-row groups, uniform in the block
    let (inf, outf) = (16 * kts, 16 * nts);
    let lds = gpu_launch_sized_workgroup_mem::<F16x16>();
    let a_lds = lds.cast::<f16>(); // [2][MT2][row]
    let (wave, lane) = (tid / 32, tid % 32);
    let bw = unsafe { a_lds.add(2 * mt_ * row + wave * 2 * ks_ * 256) }; // this wave's B: [kk][j][column][16 inputs]
    // A's 8-half chunk c of row r at slot c ^ (r/2 % 4): 8 lanes reading a chunk of rows r..r+7 hit 8 distinct 16-byte
    // bank groups
    let a_off = |r: usize, c: usize| r * row + 8 * (c ^ ((r >> 1) & 3));
    // B's 16 halves (inputs 16kk..16kk+15) of column c of tile column 2·wave + j, in fragment order
    let b_off = |kk: usize, j: usize, c: usize| (2 * kk + j) * 256 + 16 * c;
    // A: this thread's row and 16 inputs (chunks 2h, 2h + 1) of a step; rows past the tile read its last row (their
    // products are never stored; a per-row condition cost a register at the cap)
    let (arow, h) = (tid / 2, tid % 2);
    let a_src = unsafe { a.add((r0 + arow.min(nr - 1)) * inf + 16 * h) }.cast::<U32x4>();
    let a_load = |kt: usize| -> (U32x4, U32x4) { let src = unsafe { a_src.add(kt * 2) }; unsafe { (*src, *src.add(1)) } };
    let a_store = |buf: usize, v: (U32x4, U32x4)| {
        let base = unsafe { a_lds.add(buf * mt_ * row) };
        unsafe {
            *base.add(a_off(arow, 2 * h)).cast::<U32x4>() = v.0;
            *base.add(a_off(arow, 2 * h + 1)).cast::<U32x4>() = v.1;
        }
    };
    let a_frag = |cur: *const f16, r: usize, ks: usize| -> F16x16 {
        let (lo, hi) = unsafe { (*cur.add(a_off(r, 2 * ks)).cast::<U32x4>(), *cur.add(a_off(r, 2 * ks + 1)).cast::<U32x4>()) };
        unsafe { transmute::<U32x8, F16x16>(simd_shuffle(lo, hi, const { U32x8([0, 1, 2, 3, 4, 5, 6, 7]) })) }
    };
    // decode: lane = tile kk of the step (lane / 16), tile column 2·wave + j (j = lane / 8 % 2), column pair c, c + 8
    let (kk, j, cc) = (lane / 16, lane / 8 % 2, lane % 8);
    let nn = by * nt_ / 16 + 2 * wave + j;
    // a lane loads its own K words of the tile, cc·K.., contiguous (the 8 lanes of a tile together load it whole); the
    // window's ends are the neighbours' words, by DPP8 within the 8 lanes (lane cc - 1's last, lane cc + 1's first: the
    // tile's ring wraps as the rotation does)
    let words = |kt: usize| -> [u32; 3] {
        let t = unsafe { trellis.add(((e * kts + kt + kk) * nts + nn) * 16 * K as usize).cast::<u32>().add(cc * K as usize) };
        let mut w = [0u32; 3];
        for i in 0..K as usize { w[i] = unsafe { *t.add(i) }; }
        w
    };
    // dpp8 selectors: lane i takes lane i - 1, lane i + 1 (mod 8)
    const PREV: u32 = 7 | 0 << 3 | 1 << 6 | 2 << 9 | 3 << 12 | 4 << 15 | 5 << 18 | 6 << 21;
    const NEXT: u32 = 1 | 2 << 3 | 3 << 6 | 4 << 9 | 5 << 12 | 6 << 15 | 7 << 18 | 0 << 21;
    let columns = |w: &[u32; 3]| {
        let mut s = [0u32; 7];
        s[0] = unsafe { mov_dpp8(w[K as usize - 1], PREV) };
        for i in 0..K as usize { s[1 + i] = w[i]; }
        s[K as usize + 1] = unsafe { mov_dpp8(w[0], NEXT) };
        column::<K, 0>(&s, unsafe { bw.add(b_off(kk, j, cc)) }.cast::<[u32; 4]>());
        column::<K, 1>(&s, unsafe { bw.add(b_off(kk, j, 8 + cc)) }.cast::<[u32; 4]>());
    };
    let steps = kts / ks_;
    a_store(0, a_load(0));
    columns(&words(0));
    // Keep the next step's A and words in registers while the current step multiplies.
    let (mut sa, mut sw) = if steps > 1 { (a_load(ks_), words(ks_)) } else { ((U32x4([0; 4]), U32x4([0; 4])), [0; 3]) };
    crate::gpu::sync_threads();
    let mut acc = [[F32x8([0.0; 8]); 2]; 8];
    let mut st = 0;
    while st < steps {
        let cur = unsafe { a_lds.add((st % 2) * mt_ * row) };
        for ks in 0..ks_ {
            let fb = [0, 1].map(|j| unsafe { *bw.add(b_off(ks, j, lane % 16)).cast::<F16x16>() });
            for rg in 0..8 {
                if rg < rgs {
                    let fa = a_frag(cur, 16 * rg + lane % 16, ks);
                    #[cfg(not(exl3_nowmma))]
                    for j in 0..2 { acc[rg][j] = unsafe { wmma_f32_16x16x16_f16(fa, fb[j], acc[rg][j]) }; }
                    // `--cfg exl3_nowmma`, an ablation (timing only, wrong results): every fragment still loads and every
                    // weight still decodes, one VALU op a WMMA keeps them live
                    #[cfg(exl3_nowmma)]
                    for j in 0..2 {
                        use core::intrinsics::simd::{simd_extract, simd_insert};
                        let (x, b) = unsafe { (transmute::<F16x16, U32x8>(fa), transmute::<F16x16, U32x8>(fb[j])) };
                        let v: f32 = unsafe { simd_extract(acc[rg][j], 0) };
                        let d = unsafe { f32::from_bits(simd_extract::<U32x8, u32>(x, 0) ^ simd_extract::<U32x8, u32>(b, 0)) };
                        acc[rg][j] = unsafe { simd_insert(acc[rg][j], 0, v + d) };
                    }
                }
            }
            unsafe { sched_barrier(0) };
        }
        if st + 1 < steps {
            a_store((st + 1) % 2, sa);
            // this wave's B reads above come before its writes below
            unsafe { wave_barrier() };
            columns(&sw);
            if st + 2 < steps { (sa, sw) = (a_load((st + 2) * ks_), words((st + 2) * ks_)); }
        }
        crate::gpu::sync_threads();
        st += 1;
    }
    // epilogue, 32 rows a pass: the product into LDS (result element v of lane l is C[2v + l/16][l%16] of its 16×16
    // tile), each row's two 128-column blocks through H128, ÷√128, ⊙ svh of the expert
    let cl = lds.cast::<f32>();
    let o0 = by * nt_;
    let sv = unsafe { svh.add(e * outf + o0) };
    for p in 0..4 {
        if 32 * p < nr {
            for i in 0..2 {
                if 2 * p + i < rgs {
                    for j in 0..2 {
                        let vals = unsafe { transmute::<F32x8, [f32; 8]>(acc[2 * p + i][j]) };
                        for v in 0..8 {
                            let r = 16 * i + 2 * v + lane / 16;
                            unsafe { *cl.add(r * nt_ + 32 * wave + 16 * j + lane % 16) = vals[v] };
                        }
                    }
                }
            }
            crate::gpu::sync_threads();
            unsafe { hadamard_lds(cl, 32 * nt_, tid, 256) };
            let n = (nr - 32 * p).min(32);
            let mut q = tid;
            while q < n * nt_ {
                let (r, o) = (q / nt_, q % nt_);
                let s = if expert_order { r0 + 32 * p + r } else { unsafe { *order.add(r0 + 32 * p + r) as usize } };
                unsafe { *y.add(s * outf + o0 + o) = *cl.add(q) * RS2 * *sv.add(o) };
                q += 256;
            }
            crate::gpu::sync_threads();
        }
    }
}
