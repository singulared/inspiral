// Portions derived from ggml and Piotr Wilkin's fork of it (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The gated delta-net scan of GLM's KDA layers, per lane: a port of ggml's scalar-column kernel
//! `gated_delta_net_cuda<128, KDA, keep_rs>` (ggml/src/ggml-cuda/gated_delta_net.cu:30-165).
//!
//! The arithmetic is that of ggml's code object as hipcc builds it, read from its ISA, one operation for one:
//!   es[r]  = s[r] * expf(g[i])                         a multiply; the exp is gpu::expf, the device's own
//!   kv     = fma(k[3], es[3], fma(k[2], es[2], fma(k[1], es[1], fma(k[0], es[0], +0))))   then the wave's butterfly sum
//!   delta  = beta * (v[col] - kv)
//!   s[r]   = fma(delta, k[r], es[r])
//!   attn   = fma(q[3], s[3], fma(q[2], s[2], fma(q[1], s[1], fma(q[0], s[0], +0))))       then the butterfly sum
//!   score  = scale * attn                              written by lane 0
//! with i = r * 32 + lane, r ascending. hipcc fused every `a * b + c` here except `expf(g) * s`, which it shares
//! between the two sums; the per-operation tests' controls unfuse one site each, or use the fast exp, or reverse the
//! butterfly.
//!
//! One wave owns one column of one head of one entry's lane: it reads the column's 128 state values into four
//! registers a lane, scans the entry's rows in order, writes the state after each row but the last to that row's
//! plane, and the last state back in place. No LDS, no barrier: a thread reads and writes only its own elements, so the
//! in-place state is safe, and a launch may carry up to ENTRIES independent lanes with different row counts.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workitem_id_x};
use core::intrinsics::fmaf32;
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;

use crate::gpu::{expf, expf_fast, sigmoid, softplus, swap16, sync_threads, warp_reduce_sum, xmask};
use inspiral_kernel_abi as abi;

/// The port.
pub const EXACT: u32 = 0;
/// `kv += k * es` as multiply then add
pub const KV_UNFUSED: u32 = 1;
/// `s = es + delta * k` as multiply then add
pub const STATE_UNFUSED: u32 = 2;
/// `attn += q * s` as multiply then add
pub const ATTN_UNFUSED: u32 = 3;
/// the one-multiply exp
pub const EXP_FAST: u32 = 4;
/// the butterfly in the other order (xor 1, 2, 4, 8, then 16)
pub const TREE_REVERSED: u32 = 5;

#[inline(always)]
fn mad<const V: u32, const SITE: u32>(acc: f32, a: f32, b: f32) -> f32 {
    if V == SITE { acc + a * b } else { fmaf32(a, b, acc) }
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

/// One wave's scan. `st` is the wave's column of the lane's state (128 values, row i at `st[i]`), `row` the first
/// row's (row, head) element index into q, k, g (times 128) and beta, `stride` the element step from one row to the
/// next for that head (`v_stride` for v, which the model hands over as a view into q|k|v), `plane` the column in the first plane (null with one row), `plane_stride` a plane's elements.
#[inline(always)]
pub unsafe fn scan<const V: u32>(lane: usize, col: usize, n: usize, st: *mut f32, q: *const f32, k: *const f32, v: *const f32,
                                 v_stride: usize, g: *const f32, beta: *const f32, scores: *mut f32, row_stride: usize, beta_stride: usize,
                                 plane: *mut f32, plane_stride: usize, scale: f32) {
    let at = |r: usize| r * 32 + lane;
    let mut s = unsafe { [*st.add(at(0)), *st.add(at(1)), *st.add(at(2)), *st.add(at(3))] };
    for t in 0..n {
        let (qt, kt, gt) = unsafe { (q.add(t * row_stride), k.add(t * row_stride), g.add(t * row_stride)) };
        let (kr, qr, gr) = unsafe {
            ([*kt.add(at(0)), *kt.add(at(1)), *kt.add(at(2)), *kt.add(at(3))],
             [*qt.add(at(0)), *qt.add(at(1)), *qt.add(at(2)), *qt.add(at(3))],
             [*gt.add(at(0)), *gt.add(at(1)), *gt.add(at(2)), *gt.add(at(3))])
        };
        let (vv, bt) = unsafe { (*v.add(t * v_stride + col), *beta.add(t * beta_stride)) };
        let ex = |x: f32| if V == EXP_FAST { expf_fast(x) } else { expf(x) };
        let es = [s[0] * ex(gr[0]), s[1] * ex(gr[1]), s[2] * ex(gr[2]), s[3] * ex(gr[3])];
        let mut kv = 0f32;
        kv = mad::<V, KV_UNFUSED>(kv, kr[0], es[0]);
        kv = mad::<V, KV_UNFUSED>(kv, kr[1], es[1]);
        kv = mad::<V, KV_UNFUSED>(kv, kr[2], es[2]);
        kv = mad::<V, KV_UNFUSED>(kv, kr[3], es[3]);
        let kv = reduce::<V>(kv);
        let delta = bt * (vv - kv);
        s = [mad::<V, STATE_UNFUSED>(es[0], delta, kr[0]), mad::<V, STATE_UNFUSED>(es[1], delta, kr[1]),
             mad::<V, STATE_UNFUSED>(es[2], delta, kr[2]), mad::<V, STATE_UNFUSED>(es[3], delta, kr[3])];
        let mut a = 0f32;
        a = mad::<V, ATTN_UNFUSED>(a, qr[0], s[0]);
        a = mad::<V, ATTN_UNFUSED>(a, qr[1], s[1]);
        a = mad::<V, ATTN_UNFUSED>(a, qr[2], s[2]);
        a = mad::<V, ATTN_UNFUSED>(a, qr[3], s[3]);
        let a = reduce::<V>(a);
        if lane == 0 {
            unsafe { *scores.add(t * row_stride + col) = scale * a };
        }
        // the state after this row, for a rollback to it: every row but the last, whose state goes back in place
        if t + 1 < n {
            let p = unsafe { plane.add(t * plane_stride) };
            unsafe { *p.add(at(0)) = s[0]; *p.add(at(1)) = s[1]; *p.add(at(2)) = s[2]; *p.add(at(3)) = s[3]; }
        }
    }
    unsafe { *st.add(at(0)) = s[0]; *st.add(at(1)) = s[1]; *st.add(at(2)) = s[2]; *st.add(at(3)) = s[3]; }
}

/// Gated DeltaNet's gates (`abi::gdn_gate`): the decay gate `a · softplus(x + dt_bias)` of a head, the same value for
/// each of its channels, then beta. The scans read a gate for each channel, as KDA has it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_gate(x: *const f32, dt_bias: *const f32, a: *const f32, b: *const f32, y: *mut f32, heads: u32,
                       rows: u32, head_dim: u32, x_stride: u32, b_stride: u32) {
    let i = workgroup_id_x() * abi::gdn_gate::BLOCK + workitem_id_x();
    let gates = heads * rows;
    let n = gates * head_dim;
    if i < n {
        let g = i / head_dim;
        let (r, h) = ((g / heads) as usize, (g % heads) as usize);
        let v = unsafe { *x.add(r * x_stride as usize + h) + *dt_bias.add(h) };
        unsafe { *y.add(i as usize) = *a.add(h) * softplus(v) };
    } else if i - n < gates {
        let g = i - n;
        let (r, h) = ((g / heads) as usize, (g % heads) as usize);
        unsafe { *y.add(i as usize) = sigmoid(*b.add(r * b_stride as usize + h)) };
    }
}

/// The prefill scan: the tiled kernel (`gated_delta_net_tiled_cuda<128, 8, 8, 16, KDA, keep>`, Piotr Wilkin's, with
/// this project's KDA variant) bit for bit. It shares the scalar kernel's arithmetic (the fork's port: "Bit-identical
/// to the scalar-column kernel by construction"), so each column's step is `scan`'s port above, term for term; what the
/// tiling changes is where the operands come from: a block (head, half of the columns) of 8 waves stages q, k, the gate
/// and beta of 16 rows, and its 64 columns of v, in LDS once, and each wave carries 8 columns (32 state values a lane).
/// Scores go to `out` [128 · heads, rows] (scaled); with `kslots` above 1 the state after each of the last `kslots`
/// rows goes to slot rows − 1 − t past them (128 · 128 · heads each), else the final state to slot 0: ggml's packed
/// output.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn scan_tiled(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, s_in: *const f32, out: *mut f32,
                         heads: u32, rows: u32, sq1: u32, sq2: u32, sv1: u32, sv2: u32, sb1: u32, sb2: u32, scale: f32, kslots: u32) {
    use abi::gdn_scan::{COLS, TT, WARPS};
    const S: usize = 128;
    const BC: usize = WARPS * COLS;
    let (h, cb, tid) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x() as usize);
    let (warp, lane) = (tid / 32, tid % 32);
    let (heads, rows) = (heads as usize, rows as usize);
    let (sq1, sq2, sv1, sv2, sb1, sb2) = (sq1 as usize, sq2 as usize, sv1 as usize, sv2 as usize, sb1 as usize, sb2 as usize);
    let (col0, colw) = (cb * BC, warp * COLS);
    let lds = gpu_launch_sized_workgroup_mem::<f32>();
    let (qs, ks, gs) = unsafe { (lds, lds.add(TT * S), lds.add(2 * TT * S)) };
    let (vs, bs) = unsafe { (lds.add(3 * TT * S), lds.add(3 * TT * S + TT * BC)) };
    let at = |r: usize| r * 32 + lane;

    let st_in = unsafe { s_in.add(h * S * S + (col0 + colw) * S) };
    let mut s = [[0f32; 4]; COLS];
    for (c, sc) in s.iter_mut().enumerate() {
        for (r, x) in sc.iter_mut().enumerate() { *x = unsafe { *st_in.add(c * S + at(r)) }; }
    }
    let scores = unsafe { out.add(h * S + col0 + colw) };
    // ggml's `state += (sequence * H + h) * S * S`: this head's state within each slot
    let states = unsafe { out.add(S * heads * rows + h * S * S) };
    let slot_stride = S * S * heads;

    let mut t0 = 0;
    while t0 < rows {
        let tile = if rows - t0 < TT { rows - t0 } else { TT };
        let mut idx = tid;
        while idx < tile * S {
            let (tt, i) = (idx / S, idx % S);
            let t = t0 + tt;
            unsafe {
                *qs.add(tt * S + i) = *q.add(t * sq2 + h * sq1 + i);
                *ks.add(tt * S + i) = *k.add(t * sq2 + h * sq1 + i);
                *gs.add(tt * S + i) = *g.add((t * sb2 + h * sb1) * S + i);
            }
            idx += WARPS * 32;
        }
        let mut idx = tid;
        while idx < tile * BC {
            let (tt, c) = (idx / BC, idx % BC);
            unsafe { *vs.add(tt * BC + c) = *v.add((t0 + tt) * sv2 + h * sv1 + col0 + c) };
            idx += WARPS * 32;
        }
        if tid < tile { unsafe { *bs.add(tid) = *beta.add((t0 + tid) * sb2 + h * sb1) }; }
        sync_threads();

        for tt in 0..tile {
            let t = t0 + tt;
            let (kr, qr, gr) = unsafe {
                ([*ks.add(tt * S + at(0)), *ks.add(tt * S + at(1)), *ks.add(tt * S + at(2)), *ks.add(tt * S + at(3))],
                 [*qs.add(tt * S + at(0)), *qs.add(tt * S + at(1)), *qs.add(tt * S + at(2)), *qs.add(tt * S + at(3))],
                 [expf(*gs.add(tt * S + at(0))), expf(*gs.add(tt * S + at(1))), expf(*gs.add(tt * S + at(2))), expf(*gs.add(tt * S + at(3)))])
            };
            let bt = unsafe { *bs.add(tt) };
            let mut attn = [0f32; COLS];
            for (c, sc) in s.iter_mut().enumerate() {
                let es = [sc[0] * gr[0], sc[1] * gr[1], sc[2] * gr[2], sc[3] * gr[3]];
                let mut kv = 0f32;
                for r in 0..4 { kv = fmaf32(kr[r], es[r], kv); }
                let kv = warp_reduce_sum(kv);
                let delta = bt * (unsafe { *vs.add(tt * BC + colw + c) } - kv);
                for r in 0..4 { sc[r] = fmaf32(delta, kr[r], es[r]); }
                let mut a = 0f32;
                for r in 0..4 { a = fmaf32(qr[r], sc[r], a); }
                attn[c] = warp_reduce_sum(a);
            }
            if lane < COLS {
                // a select per column, not attn[lane]: a runtime index sends the array to LDS
                let mut a = attn[0];
                for (c, &x) in attn.iter().enumerate().skip(1) { if lane == c { a = x; } }
                unsafe { *scores.add(t * S * heads + lane) = scale * a };
            }
            if kslots > 1 && t + kslots as usize >= rows {
                let snap = unsafe { states.add((rows - 1 - t) * slot_stride + (col0 + colw) * S) };
                for (c, sc) in s.iter().enumerate() {
                    for (r, &x) in sc.iter().enumerate() { unsafe { *snap.add(c * S + at(r)) = x }; }
                }
            }
        }
        sync_threads();
        t0 += TT;
    }
    if kslots <= 1 {
        let st = unsafe { states.add((col0 + colw) * S) };
        for (c, sc) in s.iter().enumerate() {
            for (r, &x) in sc.iter().enumerate() { unsafe { *st.add(c * S + at(r)) = x }; }
        }
    }
}
