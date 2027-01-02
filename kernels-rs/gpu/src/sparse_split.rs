// Follows the design of Kyojin's attention for a few tokens (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The sparse attention of a few tokens, each token's cells split over several blocks (`abi::sparse_attn_part`), and
//! the blocks' results put together (`abi::sparse_attn_fold`).
//!
//! The arithmetic is `sparse_attn_wmma`'s (wmma.rs): the scores and the values on the tensor cores, over tiles of 16
//! cells in two layouts, and a softmax that is rescaled as its maximum grows. What differs: a block has twice the
//! waves, so that each keeps its part of the query in registers, and it loads a tile's rows while it works on the tile
//! before.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workitem_id_x};
use core::array::from_fn;
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use core::mem::transmute;

use crate::gpu::{expf_fast, fmaxf, swap16, sync_threads, xmask};
use crate::wmma::{wmma_f32_16x16x16_f16, F16x16, F32x8};

#[repr(C, align(32))]
struct Lds32([u32; 8]);

/// exp(x − most), for an x that is not above `most`. 0 for an x of −inf, also where `most` is −inf too: a cell that
/// does not count, and a head that had no cell yet.
#[inline(always)]
pub(crate) fn share(x: f32, most: f32) -> f32 { if x == f32::NEG_INFINITY { 0.0 } else { expf_fast(x - most) } }

/// The body of `sparse_attn_part`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn part(q: *const f32, kv: *const f16, cells: *const i32, mask: *const f32, part: *mut f32, n_sel: u32,
                   pieces: u32, scale: f32) {
    use inspiral_kernel_abi::sparse_attn_part::*;
    const TILES: usize = WIDTH / 16;
    let (p, tok, tid) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x() as usize);
    let n_sel = n_sel as usize;
    let (wave, lane) = (tid / 32, tid % 32);
    let (htile, of) = (wave % (HEADS / 16), wave / (HEADS / 16));
    let hi = lane / 16;
    let lds = gpu_launch_sized_workgroup_mem::<Lds32>().cast::<u8>();
    let (kt, vt, sx, cell, bias) = unsafe {
        (lds.cast::<f16>(), lds.add(VT_OFF).cast::<f16>(), lds.add(SX_OFF).cast::<F32x8>(),
         lds.add(CELL_OFF).cast::<i32>(), lds.add(MASK_OFF).cast::<f32>())
    };

    // the block's cells, −1 for one that does not count
    let count = PIECE.min(n_sel - p * PIECE);
    let tiles = count.div_ceil(CELLS);
    if tid < tiles * CELLS {
        let at = tok * n_sel + p * PIECE + tid;
        let m = if tid < count { unsafe { *mask.add(at) } } else { f32::NEG_INFINITY };
        let c = if m == f32::NEG_INFINITY { -1 } else { unsafe { *cells.add(at) } };
        unsafe {
            *cell.add(tid) = c;
            *bias.add(tid) = m;
        }
    }
    // this wave's 16 heads over its part of the latent values, a head to a lane
    let head = htile * 16 + lane % 16;
    let q = unsafe { q.add((tok * HEADS + head) * LATENT + of * WIDTH) };
    let qs: [F16x16; TILES] = from_fn(|j| {
        let x: [f32; 16] = unsafe { *q.add(j * 16).cast() };
        F16x16(x.map(|x| x as f16))
    });
    sync_threads();

    // A thread moves 8 values of two cells: lane / 4 is the pair, lane % 4 and the wave the place of the values.
    let pair = lane / 4;
    let eight = (lane % 4 + 4 * wave) * 8;
    let column = unsafe { vt.add(pair / 4 * VHALF + eight / 8 * VEIGHT + pair % 4 * 2) };
    let load = |t: usize| -> ([i32; 2], [[u32; 4]; 2]) {
        let c: [i32; 2] = unsafe { *cell.add(t * CELLS + 2 * pair).cast() };
        // a cell that does not count gives the first row, which is always there
        let row = |c: i32| unsafe { *kv.add(c.max(0) as usize * LATENT + eight).cast::<[f16; 8]>() };
        (c, c.map(|c| unsafe { transmute(row(c)) }))
    };
    let row = unsafe { vt.add(of * (WIDTH / 8) * VEIGHT + lane % 16 / 8 * VEIGHT + lane % 8 * 8) };
    let mut next = load(0);

    let (mut most, mut mass) = (f32::NEG_INFINITY, 0.0f32);
    let mut acc = [F32x8([0.0; 8]); TILES];
    for t in 0..tiles {
        let (c, rows) = next;
        // zeros for a cell that does not count
        let v: [[u32; 4]; 2] = from_fn(|e| rows[e].map(|x| x & !(c[e] >> 31) as u32));
        for e in 0..2 { unsafe { *kt.add((2 * pair + e) * KROW + eight).cast::<[u32; 4]>() = v[e] }; }
        for k in 0..4 {
            let (a, b) = (v[0][k], v[1][k]);
            unsafe {
                *column.add(2 * k * 8).cast::<u32>() = a & 0xffff | b << 16;
                *column.add((2 * k + 1) * 8).cast::<u32>() = a >> 16 | b & 0xffff_0000;
            }
        }
        sync_threads();
        if t + 1 < tiles { next = load(t + 1); }

        // the scores of the tile's cells (rows) and this wave's heads (columns), over its part of the latent values
        let mut st = F32x8([0.0; 8]);
        for (j, &b) in qs.iter().enumerate() {
            let row = unsafe { kt.add((lane % 16) * KROW + of * WIDTH + j * 16) };
            let a: F16x16 = unsafe { transmute(*row.cast::<[[u32; 4]; 2]>()) };
            st = unsafe { wmma_f32_16x16x16_f16(a, b, st) };
        }
        unsafe { *sx.add(wave * 32 + lane) = st };
        sync_threads();
        // the parts in the same order in each wave, which so has the same bits; this lane's cells are 2i + hi
        let mut s = [0.0f32; 8];
        for o in 0..PARTS {
            let x: [f32; 8] = unsafe { *sx.add((htile + o * (HEADS / 16)) * 32 + lane).cast() };
            for i in 0..8 { s[i] += x[i]; }
        }
        let mut top = f32::NEG_INFINITY;
        for i in 0..8 {
            s[i] = s[i] * scale + unsafe { *bias.add(t * CELLS + 2 * i + hi) };
            top = fmaxf(top, s[i]);
        }
        let before = most;
        most = fmaxf(fmaxf(top, swap16(top)), before);
        let r = share(before, most);
        let w: [f32; 8] = s.map(|s| share(s, most));
        let mut sum = 0.0f32;
        for i in 0..8 { sum += w[i]; }
        mass = mass * r + (sum + swap16(sum));
        // the weights of the 16 cells in order, half of them the partner's
        let mut b = [0f16; 16];
        for i in 0..8 {
            let theirs = swap16(w[i]);
            let (even, odd) = if hi == 0 { (w[i], theirs) } else { (theirs, w[i]) };
            b[2 * i] = even as f16;
            b[2 * i + 1] = odd as f16;
        }
        let b = F16x16(b);
        for (j, acc) in acc.iter_mut().enumerate() {
            let so_far: [f32; 8] = unsafe { transmute(*acc) };
            let a: F16x16 = unsafe {
                let row = row.add(j * 2 * VEIGHT).cast::<[u32; 4]>();
                transmute([*row, *row.cast::<f16>().add(VHALF).cast()])
            };
            *acc = unsafe { wmma_f32_16x16x16_f16(a, b, transmute(so_far.map(|x| x * r))) };
        }
        sync_threads();
    }

    let part = unsafe { part.add((tok * pieces as usize + p) * PART) };
    for (j, acc) in acc.iter().enumerate() {
        unsafe { *part.add(head * LATENT + of * WIDTH + j * 16 + hi * 8).cast::<[f32; 8]>() = transmute(*acc) };
    }
    if of == 0 && hi == 0 { unsafe { *part.add(HEADS * LATENT + head * 2).cast::<[f32; 2]>() = [most, mass] }; }
}

/// The body of `sparse_attn_fold`.
#[inline(always)]
pub unsafe fn fold(part: *const f32, out: *mut f32, pieces: u32, n_tok: u32) {
    use inspiral_kernel_abi::sparse_attn_fold::STEP;
    use inspiral_kernel_abi::sparse_attn_part::{HEADS, LATENT, PART, PARTS, WIDTH};
    let (tid, tok) = (workitem_id_x() as usize, workgroup_id_y() as usize);
    let (wave, lane) = (workgroup_id_x() as usize * 8 + tid / 32, tid % 32);
    let (head, of) = (wave / PARTS, wave % PARTS);
    // four of the eight values that a lane of the part had: of the tile lane / 4, the even ones or the odd ones
    let (tile, upper, odd) = (lane / 4, lane / 2 % 2, lane % 2);
    let at = of * WIDTH + tile * 16 + odd * 8 + upper * 4;
    let pieces = pieces as usize;
    let part = unsafe { part.add(tok * pieces * PART) };

    let (mut most, mut mass, mut sums) = (f32::NEG_INFINITY, 0.0f32, [0.0f32; 4]);
    let mut p = 0;
    while p < pieces {
        let of_head: [[f32; 2]; STEP] = from_fn(|s| {
            if p + s < pieces { unsafe { *part.add((p + s) * PART + HEADS * LATENT + head * 2).cast() } }
            else { [f32::NEG_INFINITY, 0.0] }
        });
        let values: [[f32; 4]; STEP] = from_fn(|s| {
            if p + s < pieces { unsafe { *part.add((p + s) * PART + head * LATENT + at).cast() } } else { [0.0; 4] }
        });
        let before = most;
        for s in 0..STEP { most = fmaxf(most, of_head[s][0]); }
        let r = share(before, most);
        mass *= r;
        for i in 0..4 { sums[i] *= r; }
        for s in 0..STEP {
            let r = share(of_head[s][0], most);
            mass = fmaf32(of_head[s][1], r, mass);
            for i in 0..4 { sums[i] = fmaf32(values[s][i], r, sums[i]); }
        }
        p += STEP;
    }
    let inv = if mass > 0.0 { 1.0 / mass } else { 0.0 };
    let [a, b, c, d] = sums.map(|x| x * inv);
    // the even and the odd values of eight in their order: each of the two lanes takes four of them
    let (give, keep) = if odd == 0 { ((c, d), (a, b)) } else { ((a, b), (c, d)) };
    let (x, y) = (xmask::<0x161>(give.0), xmask::<0x161>(give.1));
    let four = if odd == 0 { [keep.0, x, keep.1, y] } else { [x, keep.0, y, keep.1] };
    let out = unsafe { out.add((head * n_tok as usize + tok) * LATENT + of * WIDTH + tile * 16 + upper * 8 + odd * 4) };
    unsafe { *out.cast::<[f32; 4]>() = four };
}
