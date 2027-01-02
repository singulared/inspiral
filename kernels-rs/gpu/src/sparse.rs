// `part` and `fold` follow the design of Kyojin's attention for a few tokens (MIT); see
// kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! Qwen4's sparse attention (`abi::sparse`'s kernels): the norm and the rotation of its queries and keys, the key of a
//! block of tokens, and the attention over the chosen cells. The scores of the blocks are lid.rs's `wmma_plane`.

use core::arch::amdgpu::{readlane_u32, workgroup_id_x, workgroup_id_y, workitem_id_x};
use core::array::from_fn;
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;

use inspiral_kernel_abi::sparse_attn_kv::{HEADS, HEAD_DIM, OF_KEY};

use crate::gpu::{expf_fast, fmaxf, rsqrtf, sigmoid, sincosf, sync_threads, warp_reduce_sum};
use crate::sparse_split::share;

/// One wave: a head's vector of a row, normed, times w, its first 2 · pairs values rotated at the row's position.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn rms_norm_rope(x: *const f32, w: *const f32, rates: *const f32, pos: *const f32, y: *mut f32, ncols: u32,
                            nheads: u32, pairs: u32, s_head: u32, s_row: u32, eps: f32) {
    let (head, row, lane) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x() as usize);
    let (n, pairs) = (ncols as usize, pairs as usize);
    let x = unsafe { x.add(row * s_row as usize + head * s_head as usize) };
    let y = unsafe { y.add((row * nheads as usize + head) * n) };
    let mut sum = 0f32;
    let mut c = lane;
    while c < n {
        let v = unsafe { *x.add(c) };
        sum = fmaf32(v, v, sum);
        c += 32;
    }
    let scale = rsqrtf(warp_reduce_sum(sum) / ncols as f32 + eps);
    let at = |c: usize| unsafe { scale * *x.add(c) * *w.add(c) };
    let pos = unsafe { *pos.add(row) };
    let mut c = lane;
    while c < pairs {
        let (sin, cos) = sincosf(pos * unsafe { *rates.add(c) });
        let (a, b) = (at(c), at(pairs + c));
        unsafe {
            *y.add(c) = fmaf32(a, cos, -(b * sin));
            *y.add(pairs + c) = fmaf32(b, cos, a * sin);
        }
        c += 32;
    }
    let mut c = 2 * pairs + lane;
    while c < n {
        unsafe { *y.add(c) = at(c) };
        c += 32;
    }
}

/// The mean of ROWS cached rows: one (column, pool) for each thread.
#[inline(always)]
pub unsafe fn rows_mean(x: *const f16, cells: *const i32, y: *mut f32, row: u32, ncols: u32, n: u32) {
    use inspiral_kernel_abi::rows_mean::{BLOCK, ROWS};
    let i = (workgroup_id_x() * BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (c, pool) = (i % ncols as usize, i / ncols as usize);
    let mut sum = 0f32;
    for j in 0..ROWS as usize {
        let cell = unsafe { *cells.add(pool * ROWS as usize + j) } as usize;
        sum += unsafe { *x.add(cell * row as usize + c) } as f32;
    }
    unsafe { *y.add(i) = sum / ROWS as f32 };
}

/// `x`, of which all lanes of the wave have the same bits, in a scalar register: as vectors the scores of a step alone
/// would take 16 registers of each lane.
#[inline(always)]
fn shared(x: f32) -> f32 { f32::from_bits(unsafe { readlane_u32(x.to_bits(), 0) }) }

/// The values that a lane has of a head's vector.
const V: usize = HEAD_DIM / 32;

/// A thread's place in the block.
#[derive(Clone, Copy)]
struct Place {
    wave: usize,
    key_head: usize,
    /// which of the PARTS of the key head's cells
    part: usize,
    lane: usize,
}

impl Place {
    /// The wave is the same in all its lanes, and read from one of them so that the compiler knows it: then the cells'
    /// addresses are scalars.
    #[inline(always)]
    fn own() -> Self {
        use inspiral_kernel_abi::sparse_attn_kv::PARTS;
        let tid = workitem_id_x() as usize;
        let wave = unsafe { readlane_u32((tid / 32) as u32, 0) } as usize;
        Self { wave, key_head: wave / PARTS, part: wave % PARTS, lane: tid % 32 }
    }
}

/// What a wave has of its key head's OF_KEY query heads after its cells: a lane's V values of each head's sum, the
/// largest score, and the sum of the weights, which are exp(score − largest).
struct Sums {
    values: [[f32; V]; OF_KEY],
    max: [f32; OF_KEY],
    mass: [f32; OF_KEY],
}

/// The wave's share of the `n_sel` cells of token `tok`, whose numbers and mask `cells` and `mask` have.
///
/// A lane has V values of each of its OF_KEY query heads, the same V of each key and value of a step, and the sums of
/// the heads' results there. So no cell goes through LDS, and a wave waits for no other until the last cell.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn scan(place: Place, q: *const f32, k: *const f16, v: *const f16, cells: *const i32, mask: *const f32,
               tok: usize, n_sel: usize) -> Sums {
    use inspiral_kernel_abi::sparse_attn_kv::{KEY_HEADS, PARTS, SCALE, STEP};
    const H: usize = OF_KEY;
    let Place { key_head, part, lane, .. } = place;
    let q = unsafe { q.add((tok * HEADS + key_head * H) * HEAD_DIM + lane * V) };
    let qs: [[f32; V]; H] = from_fn(|h| unsafe { *q.add(h * HEAD_DIM).cast() });

    let mut sums = [[0f32; V]; H];
    let (mut max, mut mass) = ([f32::NEG_INFINITY; H], [0f32; H]);
    let mut at = part * STEP;
    while at < n_sel {
        let ms: [f32; STEP] =
            from_fn(|c| if at + c < n_sel { unsafe { *mask.add(at + c) } } else { f32::NEG_INFINITY });
        let real: [bool; STEP] = from_fn(|c| ms[c] != f32::NEG_INFINITY);
        // a real cell of the step stands in for the others, whose weight is 0
        let mut some = STEP;
        for c in 0..STEP { if real[c] { some = c; } }
        if some == STEP {
            at += PARTS * STEP;
            continue;
        }
        let rows: [usize; STEP] = from_fn(|c| {
            let cell = unsafe { *cells.add(at + if real[c] { c } else { some }) } as usize;
            (cell * KEY_HEADS + key_head) * HEAD_DIM
        });
        let ks: [[f16; V]; STEP] = from_fn(|c| unsafe { *k.add(rows[c] + lane * V).cast() });
        let mut ps = [[0f32; H]; STEP];
        for c in 0..STEP {
            for h in 0..H {
                let mut sum = 0f32;
                for i in 0..V { sum = fmaf32(qs[h][i], ks[c][i] as f32, sum); }
                ps[c][h] = shared(warp_reduce_sum(sum)) * SCALE + ms[c];
            }
        }
        for h in 0..H {
            let before = max[h];
            for c in 0..STEP { max[h] = fmaxf(max[h], ps[c][h]); }
            if max[h] != before {
                let r = shared(expf_fast(before - max[h]));
                mass[h] *= r;
                for i in 0..V { sums[h][i] *= r; }
            }
            for c in 0..STEP {
                ps[c][h] = shared(expf_fast(ps[c][h] - max[h]));
                mass[h] += ps[c][h];
            }
        }
        let vs: [[f16; V]; STEP] = from_fn(|c| unsafe { *v.add(rows[c] + lane * V).cast() });
        for c in 0..STEP {
            for h in 0..H {
                for i in 0..V { sums[h][i] = fmaf32(ps[c][h], vs[c][i] as f32, sums[h][i]); }
            }
        }
        at += PARTS * STEP;
    }
    Sums { values: sums, max, mass }
}

/// The parts of a key head put together, which have softmaxes of their own, with their own maxima. Each thread calls
/// `of_head(h, max, most, all)` once for each query head h of the key head, to keep what it needs of it and to give the
/// factor of the wave's sums: `max` is the wave's own largest score, `most` that of all parts, and `all` the sum of the
/// weights exp(score − most), a NaN without any cell. Then `put(h, d, sum)` gets value d of the parts' sum, each in
/// another thread.
#[inline(always)]
unsafe fn combine(place: Place, sums: Sums, of_head: impl Fn(usize, f32, f32, f32) -> f32,
                  put: impl Fn(usize, usize, f32)) {
    use inspiral_kernel_abi::sparse_attn_kv::{MASS_OFF, MAX_OFF, PARTS, SUMS_OFF};
    const H: usize = OF_KEY;
    let Place { wave, key_head, part, lane } = place;
    let Sums { values: mut sums, max, mass } = sums;
    let lds = gpu_launch_sized_workgroup_mem::<f32>().cast::<u8>();
    let (results, maxima, masses) = unsafe {
        (lds.add(SUMS_OFF).cast::<f32>(), lds.add(MAX_OFF).cast::<f32>(), lds.add(MASS_OFF).cast::<f32>())
    };
    if lane == 0 {
        for h in 0..H {
            unsafe {
                *maxima.add(wave * H + h) = max[h];
                *masses.add(wave * H + h) = mass[h];
            }
        }
    }
    sync_threads();
    for h in 0..H {
        let of = |p: usize| (key_head * PARTS + p) * H + h;
        let mut most = f32::NEG_INFINITY;
        for p in 0..PARTS { most = fmaxf(most, unsafe { *maxima.add(of(p)) }); }
        let mut all = 0f32;
        for p in 0..PARTS {
            let (mass, max) = unsafe { (*masses.add(of(p)), *maxima.add(of(p))) };
            all = fmaf32(mass, expf_fast(max - most), all);
        }
        let factor = of_head(h, max[h], most, all);
        for i in 0..V { sums[h][i] *= factor; }
    }
    // the thread's place among its key head's: the first ones have a value of a head each
    let d = part * 32 + lane;
    for h in 0..H {
        for i in 0..V { unsafe { *results.add(wave * HEAD_DIM + lane * V + i) = sums[h][i] }; }
        sync_threads();
        if d < HEAD_DIM {
            let mut sum = 0f32;
            for p in 0..PARTS { sum += unsafe { *results.add((key_head * PARTS + p) * HEAD_DIM + d) }; }
            put(h, d, sum);
        }
        sync_threads();
    }
}

/// One token's attention, see `abi::sparse_attn_kv`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention(q: *const f32, gate: *const f32, k: *const f16, v: *const f16, cells: *const i32,
                        mask: *const f32, out: *mut f32, n_sel: u32, s_head: u32, s_row: u32) {
    let (place, tok, n_sel) = (Place::own(), workgroup_id_x() as usize, n_sel as usize);
    let sums = unsafe { scan(place, q, k, v, cells.add(tok * n_sel), mask.add(tok * n_sel), tok, n_sel) };
    let of_head = |_, max: f32, most, all| {
        // without any cell there is no maximum, and the sums are 0
        if most == f32::NEG_INFINITY { 0.0 } else { expf_fast(max - most) / all }
    };
    let put = |h, d, sum| {
        let head = place.key_head * OF_KEY + h;
        let g = unsafe { *gate.add(tok * s_row as usize + head * s_head as usize + d) };
        unsafe { *out.add((tok * HEADS + head) * HEAD_DIM + d) = sigmoid(g) * sum };
    };
    unsafe { combine(place, sums, of_head, put) };
}

/// A piece of a token's attention, see `abi::sparse_attn_kv_part`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn part(q: *const f32, k: *const f16, v: *const f16, cells: *const i32, mask: *const f32, out: *mut f32,
                   n_sel: u32, pieces: u32) {
    use inspiral_kernel_abi::sparse_attn_kv_part::{PART, PIECE};
    let (place, p, tok) = (Place::own(), workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (n_sel, pieces) = (n_sel as usize, pieces as usize);
    let (first, n) = (tok * n_sel + p * PIECE, PIECE.min(n_sel - p * PIECE));
    let sums = unsafe { scan(place, q, k, v, cells.add(first), mask.add(first), tok, n) };
    let out = unsafe { out.add((tok * pieces + p) * PART) };
    let of_head = |h, max: f32, most, all| {
        let all = if most == f32::NEG_INFINITY { 0.0 } else { all };
        if place.part == 0 && place.lane == 0 {
            let at = HEADS * HEAD_DIM + (place.key_head * OF_KEY + h) * 2;
            unsafe { *out.add(at).cast::<[f32; 2]>() = [most, all] };
        }
        share(max, most)
    };
    let put = |h, d, sum| unsafe { *out.add((place.key_head * OF_KEY + h) * HEAD_DIM + d) = sum };
    unsafe { combine(place, sums, of_head, put) };
}

/// The pieces of a head put together, see `abi::sparse_attn_kv_fold`.
#[inline(always)]
pub unsafe fn fold(part: *const f32, gate: *const f32, out: *mut f32, pieces: u32, s_head: u32, s_row: u32) {
    use inspiral_kernel_abi::sparse_attn_kv_fold::STEP;
    use inspiral_kernel_abi::sparse_attn_kv_part::PART;
    let (d, head, tok) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let pieces = pieces as usize;
    let part = unsafe { part.add(tok * pieces * PART) };
    let (mut most, mut mass, mut sum) = (f32::NEG_INFINITY, 0f32, 0f32);
    let mut p = 0;
    while p < pieces {
        // the largest score of a piece and its mass, and its value d
        let of_head: [[f32; 2]; STEP] = from_fn(|s| {
            if p + s < pieces { unsafe { *part.add((p + s) * PART + HEADS * HEAD_DIM + head * 2).cast() } }
            else { [f32::NEG_INFINITY, 0.0] }
        });
        let values: [f32; STEP] = from_fn(|s| {
            if p + s < pieces { unsafe { *part.add((p + s) * PART + head * HEAD_DIM + d) } } else { 0.0 }
        });
        let before = most;
        for s in 0..STEP { most = fmaxf(most, of_head[s][0]); }
        let r = share(before, most);
        (mass, sum) = (mass * r, sum * r);
        for s in 0..STEP {
            let r = share(of_head[s][0], most);
            mass = fmaf32(of_head[s][1], r, mass);
            sum = fmaf32(values[s], r, sum);
        }
        p += STEP;
    }
    // without any cell there is no maximum, and the sum is 0. It is a NaN if the scores of its cells were, which have
    // no maximum either
    let mean = if most == f32::NEG_INFINITY { sum } else { sum / mass };
    let g = unsafe { *gate.add(tok * s_row as usize + head * s_head as usize + d) };
    unsafe { *out.add((tok * HEADS + head) * HEAD_DIM + d) = sigmoid(g) * mean };
}
