// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! The MoE router and the expert combine, bit for bit with ggml's kernels: the router as topk-moe.cu's
//! `topk_moe_cuda<n_experts, has_bias>` with sigmoid gating and normalization (ggml fuses the graph's sigmoid, bias,
//! argsort, get_rows, sum_rows, clamp, div and scale into it), the combine as its mul by the weights, the fused add
//! chain over the experts and the add of the shared expert.

use core::arch::amdgpu::{workgroup_id_x, workitem_id_x};

use crate::gpu::{fmaxf, sigmoid, swap16, warp_reduce_sum, xmask};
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
