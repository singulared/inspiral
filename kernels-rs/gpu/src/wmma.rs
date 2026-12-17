//! The WMMA spike: the gfx11 tensor-core instruction from Rust at the sparse attention's score shape, to learn its
//! registers, its spills and its rate before a kernel is built on it.
//!
//! `v_wmma_f32_16x16x16_f16`, wave32: lane l holds A row l%16 and B column l%16, K 0..15 in both half-waves; element i
//! of the result lane l holds is C[2i + l/16][l%16].

use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::mem::transmute;
use inspiral_kernel_abi::wmma_probe::*;
use inspiral_kernel_abi::{In, Out};

use crate::gpu::{guard, sync_threads, xmask};

#[repr(simd)]
#[derive(Clone, Copy)]
pub struct F16x16(pub [f16; 16]);

#[repr(simd)]
#[derive(Clone, Copy)]
pub struct F32x8(pub [f32; 8]);

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16"]
    pub(crate) fn wmma_f32_16x16x16_f16(a: F16x16, b: F16x16, c: F32x8) -> F32x8;
}

#[repr(C, align(16))]
struct Lds16([u32; 4]);

/// One token's attention scores S = Q K^T over its selection, Q [HEADS, LATENT] f16 and K the gathered cells
/// [n_sel, LATENT] f16: the work of the sparse attention's score half. Four waves, a wave 16 heads (the M tile); cells
/// in tiles of CELLS (four N tiles a wave, so each A fragment serves four instructions); the latent in chunks of
/// KCHUNK staged into LDS by the block. `out[tok][h]` is the sum of head h's scores over the token's real cells -- a
/// checksum, so the probe writes 64 floats a token and not the whole score plane, which no real kernel writes either.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn wmma_probe_qk(q16: *const u16, kv: *const u16, cells: *const i32, out: *mut f32, n_sel: i32) {
    guard(BLOCK, LDS_BYTES);
    let tok = workgroup_id_x() as usize;
    let tid = workitem_id_x() as usize;
    let (wave, lane) = (tid / 32, tid % 32);
    let lds = gpu_launch_sized_workgroup_mem::<Lds16>().cast::<u16>();
    let my_cells = unsafe { cells.add(tok * n_sel as usize) };
    let q_tok = unsafe { q16.add(tok * HEADS * LATENT) };
    let head = wave * 16 + lane % 16;
    let mut sums = [0.0f32; 8];
    let mut base = 0usize;
    while base < n_sel as usize {
        let mut acc = [F32x8([0.0; 8]); NT];
        let mut kc = 0usize;
        while kc < LATENT {
            // stage CELLS cells x KCHUNK latent: thread t moves STAGE halves of cell t / SPLIT
            let cell_in = tid / SPLIT;
            let part = tid % SPLIT;
            let c = base + cell_in;
            let cell = if c < n_sel as usize { unsafe { *my_cells.add(c) } } else { unsafe { *my_cells } };
            let src = unsafe { kv.add(cell as usize * LATENT + kc + part * STAGE).cast::<[u32; 4]>() };
            let dst = unsafe { lds.add(cell_in * ROW + part * STAGE).cast::<[u32; 4]>() };
            let mut staged = [[0u32; 4]; STAGE / 8];
            for u in 0..STAGE / 8 {
                staged[u] = unsafe { *src.add(u) };
            }
            // this wave's query fragments for the chunk, issued beside the gather so the two latencies overlap
            let mut a = [F16x16([0.0; 16]); KCHUNK / 16];
            for (j, f) in a.iter_mut().enumerate() {
                *f = unsafe { *q_tok.add(head * LATENT + kc + j * 16).cast::<F16x16>() };
            }
            for u in 0..STAGE / 8 {
                unsafe { *dst.add(u) = staged[u] };
            }
            sync_threads();
            for j in 0..KCHUNK / 16 {
                for nt in 0..NT {
                    let b = unsafe { *lds.add((nt * 16 + lane % 16) * ROW + j * 16).cast::<F16x16>() };
                    acc[nt] = unsafe { wmma_f32_16x16x16_f16(a[j], b, acc[nt]) };
                }
            }
            sync_threads();
            kc += KCHUNK;
        }
        // each lane's cell is column lane % 16 of every N tile: only the token's real cells count
        for nt in 0..NT {
            let c = base + nt * 16 + lane % 16;
            if c < n_sel as usize {
                let v: [f32; 8] = unsafe { transmute(acc[nt]) };
                for i in 0..8 {
                    sums[i] += v[i];
                }
            }
        }
        base += CELLS;
    }
    // row 2i + lane/16 of this wave's tile: summed over the 16 lanes of each half
    for i in 0..8 {
        let mut x = sums[i];
        x += xmask::<0x161>(x);
        x += xmask::<0x162>(x);
        x += xmask::<0x164>(x);
        x += xmask::<0x168>(x);
        if lane % 16 == 0 {
            unsafe { *out.add(tok * HEADS + wave * 16 + 2 * i + lane / 16) = x };
        }
    }
}

/// The value half's shape: O [HEADS, LATENT] += P [HEADS, cells] V [cells, LATENT], P in f16 (here one fixed fragment a
/// wave: the probe times the product, not the softmax), V the gathered cells. The contraction runs over cells, but the
/// cache keeps a cell's latent contiguous, so V is staged transposed, [latent][cell], for the B operand. Eight waves:
/// four head tiles times two latent halves, 16 accumulators a wave. `out[tok][h]` sums head h's output row.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn wmma_probe_pv(p16: *const u16, kv: *const u16, cells: *const i32, out: *mut f32, n_sel: i32) {
    use inspiral_kernel_abi::wmma_probe::pv::*;
    guard(BLOCK, LDS_BYTES);
    let tok = workgroup_id_x() as usize;
    let tid = workitem_id_x() as usize;
    let (wave, lane) = (tid / 32, tid % 32);
    let (htile, half) = (wave % 4, wave / 4);
    let lds = gpu_launch_sized_workgroup_mem::<Lds16>().cast::<u16>();
    let my_cells = unsafe { cells.add(tok * n_sel as usize) };
    // P: this wave's 16 heads' weights over a tile of 16 cells, the same for every tile (a probe of the product)
    let a = unsafe { *p16.add((htile * 16 + lane % 16) * 16).cast::<F16x16>() };
    let mut acc = [F32x8([0.0; 8]); NTILES];
    let mut base = 0usize;
    while base < n_sel as usize {
        // stage CELLS cells, transposed: thread t moves 8 latent values of cell t % CELLS into 8 rows of the tile
        let mut i = tid;
        while i < CELLS * (LATENT / 8) {
            let (c_in, l8) = (i % CELLS, i / CELLS);
            let c = base + c_in;
            let cell = if c < n_sel as usize { unsafe { *my_cells.add(c) } } else { unsafe { *my_cells } };
            let v: [u16; 8] = unsafe { *kv.add(cell as usize * LATENT + l8 * 8).cast::<[u16; 8]>() };
            for (k, x) in v.iter().enumerate() {
                unsafe { *lds.add((l8 * 8 + k) * ROW + c_in) = *x };
            }
            i += BLOCK as usize;
        }
        sync_threads();
        for ct in 0..CELLS / 16 {
            for nt in 0..NTILES {
                let col = half * (LATENT / 2) + nt * 16 + lane % 16;
                let b = unsafe { *lds.add(col * ROW + ct * 16).cast::<F16x16>() };
                acc[nt] = unsafe { wmma_f32_16x16x16_f16(a, b, acc[nt]) };
            }
        }
        sync_threads();
        base += CELLS;
    }
    // the probe's checksum: every output element of the wave's 16 heads, summed per head
    let mut sums = [0.0f32; 8];
    for nt in 0..NTILES {
        let v: [f32; 8] = unsafe { transmute(acc[nt]) };
        for i in 0..8 {
            sums[i] += v[i];
        }
    }
    for i in 0..8 {
        let mut x = sums[i];
        x += xmask::<0x161>(x);
        x += xmask::<0x162>(x);
        x += xmask::<0x164>(x);
        x += xmask::<0x168>(x);
        if lane % 16 == 0 {
            unsafe { *out.add((tok * HEADS + htile * 16 + 2 * i + lane / 16) * 2 + half) = x };
        }
    }
}

sparse_attn_wmma! {
    /// The sparse attention on the tensor cores (`INSPIRAL_SA=wmma1`): the op of `sparse_attn` with the query and the
    /// attention weights rounded to f16, scores and outputs accumulated in f32. Not bitwise -- judged by the quality of
    /// its output.
    ///
    /// One block per token, eight waves: wave w takes heads 16 (w % 4) .. +16 and latent half w / 4. Cells come in
    /// tiles of 16, gathered into LDS in two layouts: [cell][latent] for the scores and [latent][cell] for the values
    /// (the value product contracts over cells, the cache keeps a cell's latent together).
    ///   * scores as S^T = K Q^T: A is the cell tile (a lane a cell, 16 latent values), B the query read from the f16
    ///     copy (a lane a head). Each wave sums its latent half; the two halves meet through LDS, and as a + b == b + a
    ///     both waves hold the same bits. A lane then holds one head and 8 of the tile's 16 cells; the other 8 are in
    ///     lane ^ 16.
    ///   * the online softmax per head: each lane owns its head's running max and sum, the tile's max and sum taken
    ///     over its 8 cells and its partner's.
    ///   * the value product is O^T = V^T P^T: A is the [latent][cell] tile, B the weights (a lane a head, the 16 cells
    ///     in order, by one exchange with the partner). The accumulators' columns are heads, so each lane's rescale and
    ///     final sum are its own softmax state: no exchange.
    (Args {
        out: Out(out),           // [LATENT, HEADS, n_tok]
        q16: In::<u16>(q16),     // [LATENT, HEADS, n_tok] f16
        kv: In::<u16>(kv),       // [LATENT, n_ctx] f16
        cells: In::<i32>(cells), // [n_sel, n_tok]
        mask: In(mask),          // [n_sel, n_tok]
        n_sel,
        scale,
    }) => {
    use inspiral_kernel_abi::sparse_attn_wmma::*;
    use crate::gpu::{expf_fast, fmaxf, swap16};
    guard(BLOCK, LDS_BYTES);
    let tok = workgroup_id_x() as usize;
    let tid = workitem_id_x() as usize;
    let (wave, lane) = (tid / 32, tid % 32);
    let (htile, half) = (wave % 4, wave / 4);
    let n_sel = n_sel as usize;
    let lds = gpu_launch_sized_workgroup_mem::<Lds16>().cast::<u8>();
    let kt = lds.cast::<u16>();
    let vt = unsafe { lds.add(VT_OFF) }.cast::<u16>();
    let sx = unsafe { lds.add(SX_OFF) }.cast::<F32x8>();
    let my_cells = unsafe { cells.add(tok * n_sel) };
    let my_mask = unsafe { mask.add(tok * n_sel) };
    let head = htile * 16 + lane % 16;
    let q_head = unsafe { q16.add((tok * HEADS + head) * LATENT + half * (LATENT / 2)) };
    let hi = lane / 16;
    let (mut m_run, mut l_run) = (f32::NEG_INFINITY, 0.0f32);
    let mut acc = [F32x8([0.0; 8]); NTILES];
    let mut base = 0usize;
    while base < n_sel {
        // the tile, both layouts. A thread moves two cells (2 cp, 2 cp + 1) at two latent offsets: lane / 4 is the
        // pair, lane % 4 and the wave the offset, so a wave writes its [cell][latent] pieces into distinct banks and
        // its [latent][cell] values as dwords of two cells. A slot past the selection reads the first cell (its mask
        // is -inf).
        let cp = lane / 4;
        for jj in 0..2 {
            let l8 = lane % 4 + 4 * (wave + 8 * jj);
            let mut v = [[0u16; 8]; 2];
            for e in 0..2 {
                let c = base + 2 * cp + e;
                let cell = unsafe { *my_cells.add(if c < n_sel { c } else { 0 }) };
                v[e] = unsafe { *kv.add(cell as usize * LATENT + l8 * 8).cast::<[u16; 8]>() };
                unsafe { *kt.add((2 * cp + e) * KROW + l8 * 8).cast::<[u16; 8]>() = v[e] };
            }
            for k in 0..8 {
                let pair = v[0][k] as u32 | (v[1][k] as u32) << 16;
                unsafe { *vt.add((l8 * 8 + k) * VROW + 2 * cp).cast::<u32>() = pair };
            }
        }
        sync_threads();
        // S^T for this wave's 16 heads over the tile's 16 cells, this wave's latent half
        let mut st = F32x8([0.0; 8]);
        for ks in (0..LATENT / 2).step_by(16) {
            let a = unsafe { *kt.add((lane % 16) * KROW + half * (LATENT / 2) + ks).cast::<F16x16>() };
            let b = unsafe { *q_head.add(ks).cast::<F16x16>() };
            st = unsafe { wmma_f32_16x16x16_f16(a, b, st) };
        }
        unsafe { *sx.add(wave * 32 + lane) = st };
        sync_threads();
        let other = unsafe { sx.add((wave ^ 4) * 32 + lane) }.cast::<f32>();
        // this lane's head at cells 2i + hi: scaled, masked; the tile's max over these and the partner's
        let mut sv: [f32; 8] = unsafe { transmute(st) };
        let mut mx = f32::NEG_INFINITY;
        for i in 0..8 {
            let c = base + 2 * i + hi;
            let mk = if c < n_sel { unsafe { *my_mask.add(c) } } else { f32::NEG_INFINITY };
            sv[i] = (sv[i] + unsafe { *other.add(i) }) * scale + mk;
            mx = fmaxf(mx, sv[i]);
        }
        let m_new = fmaxf(fmaxf(mx, swap16(mx)), m_run);
        let r = if m_run == f32::NEG_INFINITY { 0.0 } else { expf_fast(m_run - m_new) };
        let mut p = [0.0f32; 8];
        let mut t = 0.0f32;
        if m_new != f32::NEG_INFINITY {
            for i in 0..8 {
                p[i] = expf_fast(sv[i] - m_new);
                t += p[i];
            }
        }
        l_run = l_run * r + (t + swap16(t));
        m_run = m_new;
        // the weights as a B operand (a lane a head, the 16 cells in order): cell c of this lane's head is p[c / 2] of
        // the lane whose half is c % 2
        let mut pb = [f16::from_bits(0); 16];
        for i in 0..8 {
            let theirs = swap16(p[i]);
            let (even, odd) = if hi == 0 { (p[i], theirs) } else { (theirs, p[i]) };
            pb[2 * i] = even as f16;
            pb[2 * i + 1] = odd as f16;
        }
        let pb = F16x16(pb);
        for nt in 0..NTILES {
            let mut v: [f32; 8] = unsafe { transmute(acc[nt]) };
            for x in v.iter_mut() {
                *x *= r;
            }
            let row = half * (LATENT / 2) + nt * 16 + lane % 16;
            let a = unsafe { *vt.add(row * VROW).cast::<F16x16>() };
            acc[nt] = unsafe { wmma_f32_16x16x16_f16(a, pb, transmute(v)) };
        }
        sync_threads();
        base += CELLS;
    }
    // the final sum is the lane's own: a query whose whole selection was padding reads as zero. Accumulator row 2i + hi
    // of tile nt is latent nt * 16 + 2i + hi of this wave's half.
    let inv = if l_run > 0.0 { 1.0 / l_run } else { 0.0 };
    let o = unsafe { out.add((tok * HEADS + head) * LATENT + half * (LATENT / 2) + hi) };
    for nt in 0..NTILES {
        let v: [f32; 8] = unsafe { transmute(acc[nt]) };
        for i in 0..8 {
            unsafe { *o.add(nt * 16 + 2 * i) = v[i] * inv };
        }
    }
} }
