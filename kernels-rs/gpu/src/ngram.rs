//! Qwen4's n-gram embedding (`abi::ngram_embedding`): the gates of each token's value, and the convolution over the
//! tokens with what the layer adds to the stream.
//!
//! The convolution's input, `gate · value` normed, has a row of d for each branch, but the branches differ in a factor
//! alone. So a token is kept as its value and a scale for each branch, and the window of a lane is four times smaller
//! than the convolution's input.

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::intrinsics::{fmaf32, sqrtf32};

use inspiral_kernel_abi::ngram_embedding::{row, BRANCHES, CHUNK, CONV_BLOCK, STEP, TAPS, WINDOW};

use crate::gpu::{sigmoid, warp_reduce_sum};

const B: usize = BRANCHES as usize;
const C: usize = CHUNK as usize;

/// One branch of one token in a wave: the sums over it, each lane's first, then the gate and the scale.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gates(x: *const f32, key: *const f32, value: *const f32, query_norm: *const f32, key_norm: *const f32,
                    y: *mut f32, d: u32, s_key: u32, s_value: u32, eps: f32) {
    let (lane, b, t) = (workitem_id_x() as usize, workgroup_id_x() as usize, workgroup_id_y() as usize);
    let (row, d) = (row(d) as usize, d as usize);
    let (x, key) = unsafe { (x.add((t * B + b) * d), key.add(t * s_key as usize + b * d)) };
    let (query_norm, key_norm) = unsafe { (query_norm.add(b * d), key_norm.add(b * d)) };
    let (value, y) = unsafe { (value.add(t * s_value as usize), y.add(t * row)) };
    let (mut queries, mut keys, mut values, mut products) = (0f32, 0f32, 0f32, 0f32);
    let mut i = lane * C;
    while i < d {
        let [xs, ks, vs, qs, ns] =
            [x, key, value, query_norm, key_norm].map(|from| unsafe { *from.add(i).cast::<[f32; C]>() });
        for c in 0..C {
            queries = fmaf32(xs[c], xs[c], queries);
            keys = fmaf32(ks[c], ks[c], keys);
            values = fmaf32(vs[c], vs[c], values);
            products = fmaf32(xs[c] * (qs[c] + 1.0), ks[c] * (ns[c] + 1.0), products);
        }
        if b == 0 { unsafe { *y.add(i).cast::<[f32; C]>() = vs }; }
        i += 32 * C;
    }
    let [queries, keys, values, products] = [queries, keys, values, products].map(|sum| warp_reduce_sum(sum));
    let root = |squares: f32| 1.0 / sqrtf32(squares / d as f32 + eps);
    let p = root(queries) * root(keys) * products / sqrtf32(d as f32);
    let size = sqrtf32(if p < 0.0 { -p } else { p });
    let gate = sigmoid(if p < 0.0 { -size } else { size });
    if lane == 0 {
        unsafe {
            *y.add(d + b) = gate * root(gate * gate * values);
            *y.add(d + B + b) = gate;
        }
    }
}

/// A value of one branch of one token for each thread: the stream, and what the layer adds to it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn conv(x: *const f32, win: *const f32, conv: *const f16, norm: *const f32, y: *mut f32, d: u32,
                   s_position: u32, s_value: u32, s_token: u32) {
    const T: usize = TAPS as usize;
    let (i, d) = (workgroup_id_x() as usize * CONV_BLOCK as usize + workitem_id_x() as usize, d as usize);
    let (b, t) = (workgroup_id_y() as usize, workgroup_id_z() as usize);
    if i >= d { return; }
    let win = unsafe { win.add(t * s_token as usize) };
    let at = |p: usize, v: usize| unsafe { *win.add(v * s_value as usize + p * s_position as usize) };
    let own = WINDOW as usize - 1;
    let (conv, weight) = unsafe { (*conv.add((b * d + i) * T).cast::<[f16; T]>(), *norm.add(b * d + i) + 1.0) };
    let mut c = 0f32;
    for j in 0..T {
        let p = own - j * STEP as usize;
        c = fmaf32(conv[T - 1 - j] as f32, at(p, i) * at(p, d + b) * weight, c);
    }
    let at_y = (t * B + b) * d + i;
    unsafe { *y.add(at_y) = *x.add(at_y) + (at(own, d + B + b) * at(own, i) + c * sigmoid(c)) };
}
