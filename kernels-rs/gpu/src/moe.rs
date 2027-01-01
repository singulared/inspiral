// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The MoE router and the expert combine, bit for bit with ggml's kernels: the router as topk-moe.cu's
//! `topk_moe_cuda<n_experts, has_bias>` with sigmoid gating and normalization (ggml fuses the graph's sigmoid, bias,
//! argsort, get_rows, sum_rows, clamp, div and scale into it), the combine as its mul by the weights, the fused add
//! chain over the experts and the add of the shared expert. And Qwen4's: `route_softmax`, with the router's rounds over
//! keys that order every float, and `combine_gated`.

use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};
use core::array::from_fn;

use crate::gpu::{expf, fmaxf, sigmoid, swap16, warp_reduce_sum, xmask};
use inspiral_kernel_abi as abi;

/// Lane i's value from lane i xor M (M = 16, 8, 4, 2, 1), as raw bits.
#[inline(always)]
fn xor_bits<const M: u32>(b: u32) -> u32 {
    let x = f32::from_bits(b);
    match M {
        16 => swap16(x),
        8 => xmask::<0x168>(x),
        4 => xmask::<0x164>(x),
        2 => xmask::<0x162>(x),
        _ => xmask::<0x161>(x),
    }
    .to_bits()
}

/// One butterfly step of the selection: the partner's (weight, selection score, expert) wins on a higher score, or an
/// equal score and a lower expert.
#[inline(always)]
fn take<const M: u32>(best: &mut (f32, f32, u32)) {
    let (v, s, e) = (f32::from_bits(xor_bits::<M>(best.0.to_bits())), f32::from_bits(xor_bits::<M>(best.1.to_bits())),
                     xor_bits::<M>(best.2));
    if s > best.1 || (s == best.1 && e < best.2) { *best = (v, s, e); }
}

/// One token's routing in a wave of 32 lanes, lane l holding experts l + 32 i (EPT of them): the gate as sigmoid (a NaN
/// becomes −FLT_MAX), the selection score with the bias, n_used rounds of each lane's best (the first wins a tie) then
/// the butterfly, the owner of each chosen expert adding its weight to its partial sum in the order chosen; then the
/// warp's sum, max with `clamp`, its reciprocal, and weight · (1 / sum) · scale. IDS writes the experts, else the weights.
#[inline(always)]
pub unsafe fn route<const EPT: usize, const IDS: bool>(logits: *const f32, bias: *const f32, out: *mut u32, n_used: u32, clamp: f32,
                                                       scale: f32) {
    let (row, lane) = (workgroup_id_x() as usize, workitem_id_x() as usize);
    let logits = unsafe { logits.add(row * EPT * 32) };
    let (mut wt, mut sel) = ([0f32; EPT], [0f32; EPT]);
    for i in 0..EPT {
        let v = sigmoid(unsafe { *logits.add(lane + 32 * i) });
        wt[i] = if v.is_nan() { -f32::MAX } else { v };
        sel[i] = wt[i] + unsafe { *bias.add(lane + 32 * i) };
    }
    let (mut sum, mut mine) = (0f32, (0f32, 0u32));
    for k in 0..n_used as usize {
        let mut best = (wt[0], sel[0], lane as u32);
        for i in 1..EPT {
            if sel[i] > best.1 { best = (wt[i], sel[i], (lane + 32 * i) as u32); }
        }
        take::<16>(&mut best);
        take::<8>(&mut best);
        take::<4>(&mut best);
        take::<2>(&mut best);
        take::<1>(&mut best);
        let (v, _, e) = best;
        if (e & 31) as usize == lane {
            // a compare per slot, not sel[e / 32]: a runtime index sends the arrays to LDS
            for (i, s) in sel.iter_mut().enumerate() {
                if i as u32 == e / 32 { *s = f32::NEG_INFINITY; }
            }
            sum += v;
        }
        if k == lane { mine = (v, e); }
    }
    let inv = 1.0 / fmaxf(warp_reduce_sum(sum), clamp);
    if lane < n_used as usize {
        let at = row * n_used as usize + lane;
        unsafe { *out.add(at) = if IDS { mine.1 } else { (mine.0 * inv * scale).to_bits() } };
    }
}

/// The bits of a float as a number that orders like `f32::total_cmp`, and never 0: the one NaN that would be 0 has the
/// place of the next.
#[inline(always)]
fn total_key(x: f32) -> u32 {
    let b = x.to_bits();
    (if b >> 31 != 0 { !b } else { b | 1 << 31 }).max(1)
}

/// The float of a key.
#[inline(always)]
fn of_key(key: u32) -> f32 {
    f32::from_bits(if key >> 31 != 0 { key & !(1 << 31) } else { !key })
}

/// One butterfly step over (key, !expert), two words of one number: the partner's wins on a larger key, or an equal one
/// and a lower expert.
#[inline(always)]
fn take_key<const M: u32>(best: (u32, u32)) -> (u32, u32) {
    let of = |(key, e): (u32, u32)| (key as u64) << 32 | e as u64;
    let other = (xor_bits::<M>(best.0), xor_bits::<M>(best.1));
    let wins = of(other) > of(best);
    (if wins { other.0 } else { best.0 }, if wins { other.1 } else { best.1 })
}

/// One token's choice in a wave of 32 lanes, lane l holding experts l + 32 i: n_used rounds, in each the best of each
/// lane and then of the wave, which its lane gives the key 0, below every logit's: with n_used at most 32 and EPT at
/// least 2 a round always has another. Every lane sees every winner, so each makes the softmax's sum itself, in the
/// order of the rounds, and lane k writes the winner of round k.
#[inline(always)]
pub unsafe fn route_softmax<const EPT: usize>(logits: *const f32, ids: *mut i32, w: *mut f32, s_row: u32, n_used: u32) {
    let (row, lane, n_used) = (workgroup_id_x() as usize, workitem_id_x() as usize, n_used as usize);
    let logits = unsafe { logits.add(row * s_row as usize + lane) };
    let mut keys: [u32; EPT] = from_fn(|i| total_key(unsafe { *logits.add(32 * i) }));
    let (mut first, mut sum, mut mine) = (0f32, 0f32, (0f32, 0u32));
    for k in 0..n_used {
        let mut best = (keys[0], lane as u32);
        for i in 1..EPT {
            if keys[i] > best.0 { best = (keys[i], (lane + 32 * i) as u32); }
        }
        let best = take_key::<8>(take_key::<16>((best.0, !best.1)));
        let (key, e) = take_key::<1>(take_key::<2>(take_key::<4>(best)));
        let e = !e;
        // a compare per slot, not keys[e / 32]: a runtime index sends the array to LDS
        for (i, key) in keys.iter_mut().enumerate() {
            if (lane + 32 * i) as u32 == e { *key = 0; }
        }
        let v = of_key(key);
        if k == 0 { first = v; }
        let p = expf(v - first);
        sum += p;
        if k == lane { mine = (p, e); }
    }
    if lane < n_used {
        let at = row * n_used + lane;
        unsafe {
            *ids.add(at) = mine.1 as i32;
            *w.add(at) = mine.0 / sum;
        }
    }
}

/// y[c, t] = (((d[c, 0, t] · w[0, t] + d[c, 1, t] · w[1, t]) + ...) + s[c, t]: ggml's mul of the experts' outputs by their
/// weights, its add chain over them in order, then the shared expert's add (s null: none). One element per thread.
#[inline(always)]
pub unsafe fn combine(d: *const f32, w: *const f32, s: *const f32, y: *mut f32, n_embd: u32, n_used: u32, n: u32) {
    let i = (workgroup_id_x() * abi::moe_combine::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (e, u) = (n_embd as usize, n_used as usize);
    let (t, c) = (i / e, i % e);
    let (d, w) = unsafe { (d.add(t * u * e + c), w.add(t * u)) };
    let mut acc = unsafe { *d * *w };
    for k in 1..u {
        acc = acc + unsafe { *d.add(k * e) * *w.add(k) };
    }
    if !s.is_null() { acc = acc + unsafe { *s.add(i) }; }
    unsafe { *y.add(i) = acc };
}

/// y[c, t] = the experts' sum as `combine` makes it, then + s[c, t] · sigmoid(gate[t]). One element per thread.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn combine_gated(d: *const f32, w: *const f32, s: *const f32, gate: *const f32, y: *mut f32, n_embd: u32,
                            n_used: u32, n: u32, s_row: u32) {
    let i = (workgroup_id_x() * abi::moe_combine_gated::BLOCK + workitem_id_x()) as usize;
    if i >= n as usize { return; }
    let (e, u) = (n_embd as usize, n_used as usize);
    let (t, c) = (i / e, i % e);
    let (d, w) = unsafe { (d.add(t * u * e + c), w.add(t * u)) };
    let mut acc = unsafe { *d * *w };
    for k in 1..u {
        acc += unsafe { *d.add(k * e) * *w.add(k) };
    }
    unsafe { *y.add(i) = acc + *s.add(i) * sigmoid(*gate.add(t * s_row as usize)) };
}
