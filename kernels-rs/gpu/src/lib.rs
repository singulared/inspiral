// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! inspiral's GPU kernels, in Rust.
//!
//! One code object for gfx1151, built by the runtime's build script (`crates/runtime/build.rs`) and
//! embedded in the binary. The host loads it into the process's HIP runtime. Launch geometry comes from
//! `inspiral-kernel-abi`, which the host compiles too. Rules every kernel here keeps:
//!   * no static LDS: a region is launch-sized, and its size lives in the abi crate;
//!   * no scratch and no spills (build.rs refuses the object otherwise);
//!   * `fma` written out where the kernel it replaces fuses — rustc never contracts a*b+c.
//!
//! A kernel a launch reaches is on the kernel list (`abi::for_each_kernel!`): the list generates its entry, and only
//! its body is written here (`entries!`). The others, `abi::LEGACY`'s probes, controls and test-only kernels, are
//! written out whole. A control is a kernel, variant or build with one deliberate change that a comparison with
//! a reference must catch. The original per-operation GPU tests are outside this repository.
#![no_std]
#![feature(abi_gpu_kernel, stdarch_amdgpu, core_intrinsics, gpu_intrinsics, gpu_launch_sized_workgroup_mem,
           asm_experimental_arch, link_llvm_intrinsics, f16, macro_metavar_expr, repr_simd, simd_ffi)]
#![allow(internal_features, improper_ctypes)]

use core::arch::amdgpu::{workgroup_id_x, workgroup_id_y, workgroup_id_z, workitem_id_x};
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem;
use inspiral_kernel_abi::{self as abi, In, InOut, Maybe, MaybeOut, Out, F16};

/// The kernel list's device side: `abi::for_each_kernel!` calls it with the list, and it
/// defines a macro per listed symbol that takes the kernel's docs, then `(Args { fields }) => { body }`: the head, a
/// pattern for each of the entry's fields (a pointer through its kind, `In(x)`, `Out(y)`, .., a value by its name), and
/// the body. Its expansion is the symbol's `#[no_mangle]` entry: the entry's fields in order as parameters, each the
/// primitive its `Field::Dev` names (the ABI build.rs checks the code object against), which builds the entry's `Args`,
/// takes it apart with the head and runs the body in place. The head cannot hold `..` (`@head`) and the body has only
/// what the head binds, so a field the list adds or the head leaves out (E0027), one the head names and the list lacks,
/// or a kind the list changes fails to compile. So does an element the list changes, where the body passes the pointer
/// on or uses what it reads; a pointer whose element the body does not fix that way, one it casts (an `F16` element's
/// to the device's `f16`) or reads only through `as`, names its element in the head, `In::<F16>(x)`, since a cast or an
/// `as` takes any. The head is in parentheses so that its tokens reach the `let` as one sequence with the body's spans:
/// as two fragments the pattern would be the macro's, and rustc would call a missing field inaccessible without naming
/// it. Keeping the body as a block preserves the generated instructions. An entry's fields reach `@gen`
/// as one `tt`, since a repetition over its symbols cannot also hold theirs.
///
/// `--cfg abi_control` builds the kernel list's negative control: kda_put's entry takes a `u32` before the
/// list's fields, which moves every argument, so build.rs must refuse the code object, naming kda_put. It is the list's
/// entry and body otherwise, so the control builds whenever the kernels do.
macro_rules! entries {
    ($( $entry:ident [$($sym:ident),+] $fields:tt )*) => { $( $( entries!(@one $entry $sym $fields); )+ )* };
    (@one kda_put $sym:ident $fields:tt) => {
        entries!(@gen kda_put $sym [#[cfg(abi_control)] _control: u32,] $fields);
    };
    (@one $entry:ident $sym:ident $fields:tt) => { entries!(@gen $entry $sym [] $fields); };
    (@gen $entry:ident $sym:ident [$($control:tt)*] { $($f:ident : $t:ty),* $(,)? }) => {
        macro_rules! $sym {
            (@head Args { $$($$n:ident $$(: $$p:pat)?),* $$(,)? }) => {};
            ($$(#[$$m:meta])* ($$($$head:tt)*) => { $$($$body:tt)* }) => {
                $sym!(@head $$($$head)*);
                $$(#[$$m])*
                #[unsafe(no_mangle)]
                #[allow(improper_gpu_kernel_arg)] // the lint does not normalize `<F as Field>::Dev`, a primitive
                pub unsafe extern "gpu-kernel" fn $sym($($control)* $($f: <$t as $crate::abi::Field>::Dev),*) {
                    let a = $crate::abi::k::$entry::Args { $($f: <$t as $crate::abi::Field>::from_dev($f)),* };
                    {
                        use $crate::abi::k::$entry::Args;
                        let $$($$head)* = a;
                        $$($$body)*
                    }
                }
            };
        }
    };
}
abi::for_each_kernel!(entries);

// below the list's macros, which sparse_attn.rs and wmma.rs use too
mod elem;
mod exl3;
mod gpu;
mod hc;
mod kda;
mod lid;
mod mmv;
mod moe;
mod ngram;
mod norm;
mod residual;
mod sparse;
mod sparse_attn;
mod sparse_split;
mod topk;
mod wmma;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::intrinsics::abort()
}

/// EXL3 dequant: a `.trellis` [kts, nts, 16k] to `W_hat` (16·kts × 16·nts, fp16, row-major), one block per
/// tile, one thread per weight; see `abi::exl3_dequant`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn exl3_dequant(trellis: *const u16, w: *mut f16, nts: u32, k: u32) {
    gpu::guard(abi::exl3_dequant::BLOCK, abi::exl3_dequant::LDS_BYTES);
    let (nt, kt, p) = (workgroup_id_x() as usize, workgroup_id_y() as usize, workitem_id_x());
    let tile = unsafe { trellis.add((kt * nts as usize + nt) * 16 * k as usize) } as *const u32;
    let v = exl3::mul1(unsafe { exl3::state(tile, k, p) });
    let (r, c) = exl3::place(p);
    unsafe { *w.add((kt * 16 + r as usize) * 16 * nts as usize + nt * 16 + c as usize) = v };
}

exl3_dequant_t! {
    /// EXL3 dequant, transposed (the reference arm): a `.trellis` [kts, nts, 16k] — or a stack of them, one
    /// per workgroup z — to `W_hat` with the input dimension fastest (ggml [16·kts, 16·nts(, z)], what `mul_mat` takes
    /// as its weight); see `abi::exl3_dequant_t`.
    (Args { trellis: In(trellis), w: Out::<F16>(w), kts, nts, k }) => {
    let w = w.cast::<f16>();
    gpu::guard(abi::exl3_dequant_t::BLOCK, abi::exl3_dequant_t::LDS_BYTES);
    match k {
        2 => unsafe { exl3::dequant_t::<2>(trellis, w, kts, nts) },
        3 => unsafe { exl3::dequant_t::<3>(trellis, w, kts, nts) },
        4 => unsafe { exl3::dequant_t::<4>(trellis, w, kts, nts) },
        _ => unsafe { exl3::dequant_t::<5>(trellis, w, kts, nts) },
    }
} }

/// The decode GEMV, `abi::exl3_linear`: one kernel per row count, K chosen at run time among 2..=5.
#[inline(always)]
fn exl3_linear_k<const R: usize>(x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32, part: *mut f32,
                                 counters: *mut u32, kts: u32, nts: u32, k: u32, rows: u32) {
    use abi::exl3_linear::{lds_bytes, BLOCK};
    let ksplit = gpu::dispatch().grid_size_y;
    gpu::guard(BLOCK, lds_bytes(kts / ksplit, R as u32));
    match k {
        2 => unsafe { exl3::linear::<2, R>(x, trellis, suh, svh, y, part, counters, kts, nts, rows) },
        3 => unsafe { exl3::linear::<3, R>(x, trellis, suh, svh, y, part, counters, kts, nts, rows) },
        4 => unsafe { exl3::linear::<4, R>(x, trellis, suh, svh, y, part, counters, kts, nts, rows) },
        _ => unsafe { exl3::linear::<5, R>(x, trellis, suh, svh, y, part, counters, kts, nts, rows) },
    }
}

exl3_linear_r1! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, k, rows }) => {
    exl3_linear_k::<1>(x, trellis, suh, svh, y, part, counters, kts, nts, k, rows)
} }

exl3_linear_r2! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, k, rows }) => {
    exl3_linear_k::<2>(x, trellis, suh, svh, y, part, counters, kts, nts, k, rows)
} }

exl3_linear_r3! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, k, rows }) => {
    exl3_linear_k::<3>(x, trellis, suh, svh, y, part, counters, kts, nts, k, rows)
} }

exl3_linear_r4! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, k, rows }) => {
    exl3_linear_k::<4>(x, trellis, suh, svh, y, part, counters, kts, nts, k, rows)
} }

exl3_rot! {
    /// The dense EXL3 linears' Hadamards at prefill, `abi::exl3_rot`.
    (Args { x: In(x), pre: Maybe(pre), post: Maybe(post), y: MaybeOut(y), y16: MaybeOut::<F16>(y16), d }) => {
    use abi::exl3_rot::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if d % 128 != 0 { core::intrinsics::abort(); }
    unsafe { exl3::rot(x, pre, post, y, y16.cast(), d) }
} }

hc_mix! {
    /// An mHC site's input side in one kernel, `abi::hc_mix`.
    (Args { x: In(x), fnw: In::<F16>(fnw), scale: In(scale), base: In(base), dst: Out(dst), nt, d, rms_eps, eps,
            iters }) => {
    use abi::hc_mix::{BLOCK, HC, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if nt == 0 || iters == 0 || (HC * d) % (16 * (BLOCK / 32)) != 0 { core::intrinsics::abort(); }
    unsafe { hc::mix(x, fnw.cast(), scale, base, dst, nt, d, rms_eps, eps, iters) }
} }

hc_mix_part! {
    /// `hc_mix`'s decode variant, the split-K pass, `abi::hc_mix::NAME_PART`.
    (Args { x: In(x), fnw: In::<F16>(fnw), part: Out(part), nt, d }) => {
    use abi::hc_mix::{BLOCK, DEC_ROWS, HC, LDS_PART, SLICES};
    gpu::guard(BLOCK, LDS_PART);
    if nt == 0 || nt > DEC_ROWS || (HC * d) % (SLICES * 16 * (BLOCK / 32)) != 0 { core::intrinsics::abort(); }
    unsafe { hc::mix_part(x, fnw.cast(), part, nt, d) }
} }

hc_mix_fin! {
    /// `hc_mix`'s decode variant, the finish, `abi::hc_mix::NAME_FIN`.
    (Args { x: In(x), part: In(part), scale: In(scale), base: In(base), dst: Out(dst), nt, d, rms_eps, eps,
            iters }) => {
    use abi::hc_mix::{BLOCK, DEC_ROWS, LDS_FIN};
    gpu::guard(BLOCK, LDS_FIN);
    if nt == 0 || nt > DEC_ROWS || iters == 0 { core::intrinsics::abort(); }
    unsafe { hc::mix_fin(x, part, scale, base, dst, nt, d, rms_eps, eps, iters) }
} }

exl3_fold2! {
    /// A dense EXL3 linear's weight with its rotations folded in, `abi::exl3_fold`.
    (Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out::<F16>(w), kts, nts, k }) => {
    let w = w.cast::<f16>();
    use abi::exl3_fold::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if kts % 8 != 0 || nts % 8 != 0 { core::intrinsics::abort(); }
    match k {
        2 => unsafe { exl3::fold2::<2, false>(trellis, suh, svh, w, kts, nts) },
        3 => unsafe { exl3::fold2::<3, false>(trellis, suh, svh, w, kts, nts) },
        4 => unsafe { exl3::fold2::<4, false>(trellis, suh, svh, w, kts, nts) },
        _ => unsafe { exl3::fold2::<5, false>(trellis, suh, svh, w, kts, nts) },
    }
} }

rms_norm_256! {
    /// ggml's rms_norm·w, `abi::rms_norm`, at ggml's block of 256 (fewer than 1024 columns).
    (Args { x: In(x), w: In(w), y: Out(y), ncols, stride, eps }) => {
    gpu::guard(256, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm::<256, false>(x, w, core::ptr::null(), y, ncols, stride, eps) }
} }

rms_norm_1024! {
    /// The same at ggml's block of 1024 (1024 columns or more).
    (Args { x: In(x), w: In(w), y: Out(y), ncols, stride, eps }) => {
    gpu::guard(1024, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm::<1024, false>(x, w, core::ptr::null(), y, ncols, stride, eps) }
} }

rms_norm_gate_256! {
    /// rms_norm·w with KDA's output gate, ⊙ sigmoid(g), `abi::rms_norm` (GATE_NAMES), at ggml's block of 256.
    (Args { x: In(x), w: In(w), g: In(g), y: Out(y), ncols, stride, eps }) => {
    gpu::guard(256, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm::<256, true>(x, w, g, y, ncols, stride, eps) }
} }

rms_norm_gate_1024! {
    /// The same at ggml's block of 1024.
    (Args { x: In(x), w: In(w), g: In(g), y: Out(y), ncols, stride, eps }) => {
    gpu::guard(1024, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm::<1024, true>(x, w, g, y, ncols, stride, eps) }
} }

kda_gate! {
    /// KDA's decay gate (ggml's five ops) and beta (its sigmoid) as one kernel,
    /// `abi::kda_gate`.
    (Args { x: In(x), dt_bias: In(dt_bias), a: In(a), y: Out(y), n, d_inner, head_dim, lower, b: In(b), b_stride,
            n_head, nb }) => {
    gpu::guard(abi::kda_gate::BLOCK, abi::kda_gate::LDS_BYTES);
    unsafe { elem::kda_gate(x, dt_bias, a, y, n, d_inner, head_dim, lower, b, b_stride, n_head, nb) }
} }

layer_norm! {
    /// ggml's norm·w + b (the indexer's LayerNorm), `abi::layer_norm`.
    (Args { x: In(x), w: In(w), b: In(b), y: Out(y), ncols, nrows, nchannels, s_row, s_channel, s_sample, eps }) => {
    gpu::guard(abi::layer_norm::BLOCK, abi::layer_norm::LDS_BYTES);
    unsafe { norm::layer_norm(x, w, b, y, ncols, nrows, nchannels, s_row, s_channel, s_sample, eps) }
} }

l2_norm! {
    /// ggml's l2_norm (fewer than 1024 columns), `abi::l2_norm`.
    (Args { x: In(x), y: Out(y), ncols, nrows, nchannels, s_row, s_channel, s_sample, eps }) => {
    gpu::guard(abi::l2_norm::BLOCK, abi::l2_norm::LDS_BYTES);
    unsafe { norm::l2_norm::<false>(x, y, ncols, nrows, nchannels, s_row, s_channel, s_sample, eps) }
} }

l2_norm_add_eps! {
    /// The same with eps added to the sum of the squares, `abi::l2_norm`.
    (Args { x: In(x), y: Out(y), ncols, nrows, nchannels, s_row, s_channel, s_sample, eps }) => {
    gpu::guard(abi::l2_norm::BLOCK, abi::l2_norm::LDS_BYTES);
    unsafe { norm::l2_norm::<true>(x, y, ncols, nrows, nchannels, s_row, s_channel, s_sample, eps) }
} }

rms_norm_pair_256! {
    /// NextN's two norms side by side (ggml's two rms_norm·w and their concat),
    /// `abi::rms_norm`'s PAIR_NAMES, at ggml's block of 256.
    (Args { x0: In(x0), w0: In(w0), x1: In(x1), w1: In(w1), y: Out(y), ncols, s0, s1, eps }) => {
    gpu::guard(256, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm_pair::<256>(x0, w0, x1, w1, y, ncols, s0, s1, eps) }
} }

rms_norm_pair_1024! {
    /// The same at ggml's block of 1024.
    (Args { x0: In(x0), w0: In(w0), x1: In(x1), w1: In(w1), y: Out(y), ncols, s0, s1, eps }) => {
    gpu::guard(1024, abi::rms_norm::LDS_BYTES);
    unsafe { norm::rms_norm_pair::<1024>(x0, w0, x1, w1, y, ncols, s0, s1, eps) }
} }

embed_q8! {
    /// The embedding's Q8_0 gather into the streams, `abi::embed_q8`.
    (Args { table: In(table), row_bytes, ids: In(ids), y: Out(y), d, copies }) => {
    gpu::guard(abi::embed_q8::BLOCK, abi::embed_q8::LDS_BYTES);
    unsafe { elem::embed_q8(table, row_bytes, ids, y, d, copies) }
} }

hc_mean! {
    /// The mean over the streams, `abi::hc_mean`.
    (Args { x: In(x), y: Out(y), d, hc, n, inv }) => {
    gpu::guard(abi::hc_mean::BLOCK, abi::hc_mean::LDS_BYTES);
    unsafe { elem::hc_mean(x, y, d, hc, n, inv) }
} }

add_f32! {
    /// An f32 add, `abi::add_f32`.
    (Args { a: In(a), b: In(b), y: Out(y), n }) => {
    gpu::guard(abi::add_f32::BLOCK, abi::add_f32::LDS_BYTES);
    unsafe { elem::add(a, b, y, n) }
} }

gather_rows! {
    /// An f32 row gather, `abi::gather_rows`.
    (Args { x: In(x), idx: In(idx), y: Out(y), d, stride }) => {
    gpu::guard(abi::gather_rows::BLOCK, abi::gather_rows::LDS_BYTES);
    unsafe { elem::gather_rows(x, idx, y, d, stride) }
} }

gather_rows_f16! {
    /// The same from f16 rows (the latent cache).
    (Args { x: In::<F16>(x), idx: In(idx), y: Out(y), d, stride }) => {
    gpu::guard(abi::gather_rows::BLOCK, abi::gather_rows::LDS_BYTES);
    unsafe { elem::gather_rows(x.cast::<f16>(), idx, y, d, stride) }
} }

softmax_rows! {
    /// ggml's soft_max_ext for long rows, `abi::softmax_rows`.
    (Args { x: In(x), mask: In(mask), y: Out(y), ncols, per_mask, mask_stride, scale }) => {
    gpu::guard(abi::softmax_rows::BLOCK, abi::softmax_rows::LDS_BYTES);
    unsafe { elem::softmax_rows(x, mask, y, ncols, per_mask, mask_stride, scale) }
} }

transpose! {
    /// A transpose per batch through LDS tiles, `abi::transpose`.
    (Args { x: In(x), y: Out(y), a, b }) => {
    gpu::guard(abi::transpose::BLOCK, abi::transpose::LDS_BYTES);
    unsafe { elem::transpose(x, y, a, b) }
} }

permute3! {
    /// A copy in another order, `abi::permute3`.
    (Args { x: In(x), y: Out(y), n0, n1, s0, s1, s2 }) => {
    gpu::guard(abi::permute3::BLOCK, abi::permute3::LDS_BYTES);
    unsafe { elem::permute3(x, y, n0, n1, s0, s1, s2) }
} }

copy_ff! {
    /// ggml's cpy, `abi::copy::NAMES` (ff).
    (Args { x: In(x), y: Out(y), nx0, nx1, nx2, nx3, sx0, sx1, sx2, sx3, ny0, ny1, ny2, ny3, sy0, sy1, sy2, sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::copy::<false, false>(x, y, [nx0, nx1, nx2, nx3], [sx0, sx1, sx2, sx3], [ny0, ny1, ny2, ny3], [sy0, sy1, sy2, sy3]) }
} }

copy_fh! {
    /// ggml's cpy, `abi::copy::NAMES` (fh).
    (Args { x: In(x), y: Out(y), nx0, nx1, nx2, nx3, sx0, sx1, sx2, sx3, ny0, ny1, ny2, ny3, sy0, sy1, sy2, sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::copy::<false, true>(x, y, [nx0, nx1, nx2, nx3], [sx0, sx1, sx2, sx3], [ny0, ny1, ny2, ny3], [sy0, sy1, sy2, sy3]) }
} }

copy_hf! {
    /// ggml's cpy, `abi::copy::NAMES` (hf).
    (Args { x: In(x), y: Out(y), nx0, nx1, nx2, nx3, sx0, sx1, sx2, sx3, ny0, ny1, ny2, ny3, sy0, sy1, sy2, sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::copy::<true, false>(x, y, [nx0, nx1, nx2, nx3], [sx0, sx1, sx2, sx3], [ny0, ny1, ny2, ny3], [sy0, sy1, sy2, sy3]) }
} }

copy_hh! {
    /// ggml's cpy, `abi::copy::NAMES` (hh).
    (Args { x: In(x), y: Out(y), nx0, nx1, nx2, nx3, sx0, sx1, sx2, sx3, ny0, ny1, ny2, ny3, sy0, sy1, sy2, sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::copy::<true, true>(x, y, [nx0, nx1, nx2, nx3], [sx0, sx1, sx2, sx3], [ny0, ny1, ny2, ny3], [sy0, sy1, sy2, sy3]) }
} }

set_rows_f_i32! {
    /// ggml's set_rows, `abi::copy::SET_ROWS` (f_i32).
    (Args { x: In(x), idx: In(idx), y: Out(y), n0, n1, n2, n3, sx1, sx2, sx3, ni1, ni2, si0, si1, si2, sy1, sy2,
            sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::set_rows::<false, false>(x, idx, y, [n0, n1, n2, n3], [sx1, sx2, sx3], [ni1, ni2], [si0, si1, si2], [sy1, sy2, sy3]) }
} }

set_rows_f_i64! {
    /// ggml's set_rows, `abi::copy::SET_ROWS` (f_i64).
    (Args { x: In(x), idx: In(idx), y: Out(y), n0, n1, n2, n3, sx1, sx2, sx3, ni1, ni2, si0, si1, si2, sy1, sy2,
            sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::set_rows::<false, true>(x, idx, y, [n0, n1, n2, n3], [sx1, sx2, sx3], [ni1, ni2], [si0, si1, si2], [sy1, sy2, sy3]) }
} }

set_rows_h_i32! {
    /// ggml's set_rows, `abi::copy::SET_ROWS` (h_i32).
    (Args { x: In(x), idx: In(idx), y: Out(y), n0, n1, n2, n3, sx1, sx2, sx3, ni1, ni2, si0, si1, si2, sy1, sy2,
            sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::set_rows::<true, false>(x, idx, y, [n0, n1, n2, n3], [sx1, sx2, sx3], [ni1, ni2], [si0, si1, si2], [sy1, sy2, sy3]) }
} }

set_rows_h_i64! {
    /// ggml's set_rows, `abi::copy::SET_ROWS` (h_i64).
    (Args { x: In(x), idx: In(idx), y: Out(y), n0, n1, n2, n3, sx1, sx2, sx3, ni1, ni2, si0, si1, si2, sy1, sy2,
            sy3 }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::set_rows::<true, true>(x, idx, y, [n0, n1, n2, n3], [sx1, sx2, sx3], [ni1, ni2], [si0, si1, si2], [sy1, sy2, sy3]) }
} }

scale! {
    /// ggml's scale, `abi::copy::SCALE`.
    (Args { x: In(x), y: Out(y), s, b, n }) => {
    gpu::guard(abi::copy::BLOCK, abi::copy::LDS_BYTES);
    unsafe { elem::scale(x, y, s, b, n) }
} }

mmv_f16! {
    /// ggml's `mul_mat_vec_f` for an f16 weight, `abi::mmv::NAME_F16`.
    (Args { x: In::<F16>(x), y: In(y), dst: Out(dst), k, ncols, stride_row, stride_col_y, stride_col_dst, stride_ch_x,
            stride_ch_y, stride_ch_dst }) => {
    mmv_guard(k, ncols);
    let a = mmv::Mmv { y, dst, k, ncols, stride_row, stride_col_y, stride_col_dst, stride_ch_x, stride_ch_y, stride_ch_dst };
    unsafe { mmv::mmv::<true>(x.cast(), &a) }
} }

mmv_f32! {
    /// ggml's `mul_mat_vec_f` for an f32 weight, `abi::mmv::NAME_F32`.
    (Args { x: In::<f32>(x), y: In(y), dst: Out(dst), k, ncols, stride_row, stride_col_y, stride_col_dst, stride_ch_x,
            stride_ch_y, stride_ch_dst }) => {
    mmv_guard(k, ncols);
    let a = mmv::Mmv { y, dst, k, ncols, stride_row, stride_col_y, stride_col_dst, stride_ch_x, stride_ch_y, stride_ch_dst };
    unsafe { mmv::mmv::<false>(x.cast(), &a) }
} }

/// `abi::mmv`'s launch: a block of 32..=MAX_BLOCK threads by 32 with LDS_BYTES, an even row, 1..=MAX_COLS columns.
fn mmv_guard(k: u32, ncols: u32) {
    use abi::mmv::{LDS_BYTES, MAX_BLOCK, MAX_COLS};
    let p = gpu::dispatch();
    let b = p.workgroup_size_x as u32;
    if b % 32 != 0 || b == 0 || b > MAX_BLOCK || p.group_segment_size != LDS_BYTES || k % 2 != 0 || ncols == 0 || ncols > MAX_COLS {
        core::intrinsics::abort();
    }
}

permute3_h! {
    /// `permute3` into f16, `abi::permute3_h`.
    (Args { x: In(x), y: Out::<F16>(y), n0, n1, s0, s1, s2 }) => {
    gpu::guard(abi::permute3_h::BLOCK, abi::permute3_h::LDS_BYTES);
    unsafe { elem::permute3_h(x, y.cast(), n0, n1, s0, s1, s2) }
} }

widen_h! {
    /// f16 into f32, `abi::permute3_h::NAME_WIDEN`.
    (Args { x: In::<F16>(x), y: Out(y), n }) => {
    gpu::guard(abi::permute3_h::BLOCK, abi::permute3_h::LDS_BYTES);
    unsafe { elem::widen_h(x.cast(), y, n) }
} }

hc_post_f32! {
    /// ggml's mHC post, x in f32, `abi::hc_post`.
    (Args { x: In(x), sx1, res: In(res), sr1, sr2, post: In(post), sp0, sp1, comb: In(comb), sc0, sc1, sc2, y: Out(y),
            d, hc, n }) => {
    gpu::guard(abi::hc_post::BLOCK, abi::hc_post::LDS_BYTES);
    unsafe { elem::hc_post(x, sx1, res, sr1, sr2, post, sp0, sp1, comb, sc0, sc1, sc2, y, d, hc, n) }
} }

hc_post_f16! {
    /// The same with x in f16 (a dense GEMM's output).
    (Args { x: In::<F16>(x), sx1, res: In(res), sr1, sr2, post: In(post), sp0, sp1, comb: In(comb), sc0, sc1, sc2,
            y: Out(y), d, hc, n }) => {
    gpu::guard(abi::hc_post::BLOCK, abi::hc_post::LDS_BYTES);
    unsafe { elem::hc_post(x.cast::<f16>(), sx1, res, sr1, sr2, post, sp0, sp1, comb, sc0, sc1, sc2, y, d, hc, n) }
} }

kda_conv_f32! {
    /// KDA's convolution and silu, q|k|v in f32, `abi::kda_conv`.
    (Args { qkv: In(qkv), state: In(state), w: In(w), y: Out(y), ch }) => {
    gpu::guard(abi::kda_conv::BLOCK, abi::kda_conv::LDS_BYTES);
    unsafe { elem::kda_conv(qkv, state, w, y, ch) }
} }

kda_conv_win! {
    /// The convolution over gathered windows, `abi::kda_conv::NAME_WIN`.
    (Args { win: In(win), w: In(w), y: Out(y), ch }) => {
    gpu::guard(abi::kda_conv::BLOCK, abi::kda_conv::LDS_BYTES);
    unsafe { elem::kda_conv_win(win, w, y, ch) }
} }

kda_conv_f16! {
    /// The same with q|k|v in f16 (the dense GEMM's output).
    (Args { qkv: In::<F16>(qkv), state: In(state), w: In(w), y: Out(y), ch }) => {
    gpu::guard(abi::kda_conv::BLOCK, abi::kda_conv::LDS_BYTES);
    unsafe { elem::kda_conv(qkv.cast::<f16>(), state, w, y, ch) }
} }

kda_keep_f32! {
    /// The conv state to store, q|k|v in f32, `abi::kda_conv`.
    (Args { qkv: In(qkv), state: In(state), y: Out(y), ch, end }) => {
    gpu::guard(abi::kda_conv::BLOCK, abi::kda_conv::LDS_BYTES);
    unsafe { elem::kda_keep(qkv, state, y, ch, end) }
} }

kda_keep_f16! {
    /// The same with q|k|v in f16.
    (Args { qkv: In::<F16>(qkv), state: In(state), y: Out(y), ch, end }) => {
    gpu::guard(abi::kda_conv::BLOCK, abi::kda_conv::LDS_BYTES);
    unsafe { elem::kda_keep(qkv.cast::<f16>(), state, y, ch, end) }
} }

sel_expand_cells! {
    /// The sparse selection's cells, `abi::sel_expand`.
    (Args { sel: In(sel), pc_i: In(pc_i), cbase: Maybe(cbase), pc_f: In(pc_f), tail_i: In(tail_i), tail_f: In(tail_f),
            pos: In(pos), out: Out(out), select_k, kpool }) => {
    gpu::guard(abi::sel_expand::BLOCK, abi::sel_expand::LDS_BYTES);
    unsafe { elem::sel_expand::<0>(sel, pc_i, cbase, pc_f, tail_i, tail_f, pos, out, select_k, kpool) }
} }

sel_expand_mask! {
    /// Its mask.
    (Args { sel: In(sel), pc_i: In(pc_i), cbase: Maybe(cbase), pc_f: In(pc_f), tail_i: In(tail_i), tail_f: In(tail_f),
            pos: In(pos), out: Out(out), select_k, kpool }) => {
    gpu::guard(abi::sel_expand::BLOCK, abi::sel_expand::LDS_BYTES);
    unsafe { elem::sel_expand::<1>(sel, pc_i, cbase, pc_f, tail_i, tail_f, pos, out, select_k, kpool) }
} }

sel_expand_valid! {
    /// Its visibility.
    (Args { sel: In(sel), pc_i: In(pc_i), cbase: Maybe(cbase), pc_f: In(pc_f), tail_i: In(tail_i), tail_f: In(tail_f),
            pos: In(pos), out: Out(out), select_k, kpool }) => {
    gpu::guard(abi::sel_expand::BLOCK, abi::sel_expand::LDS_BYTES);
    unsafe { elem::sel_expand::<2>(sel, pc_i, cbase, pc_f, tail_i, tail_f, pos, out, select_k, kpool) }
} }

gdn_scan! {
    /// The KDA prefill scan, the ggml fork's tiled kernel, `abi::gdn_scan`.
    (Args { q: In(q), k: In(k), v: In(v), g: In(g), beta: In(beta), state: In(state), out: Out(out), heads, rows, sq1,
            sq2, sv1, sv2, sb1, sb2, scale, kslots }) => {
    gpu::guard(abi::gdn_scan::BLOCK, abi::gdn_scan::LDS_BYTES);
    unsafe { kda::scan_tiled(q, k, v, g, beta, state, out, heads, rows, sq1, sq2, sv1, sv2, sb1, sb2, scale, kslots) }
} }

gated_residual_down_r1! {
    /// A gated residual's norm and its products with `down` and `inject`, `abi::gated_residual`, for one token.
    (Args { x: In(x), norm: In::<F16>(norm), down: In::<F16>(down), inject: Maybe::<F16>(inject), y: Out(y), d, rank,
            nt, eps }) => {
    use abi::gated_residual::{CHUNK, DOWN_BLOCK, LDS_BYTES};
    gpu::guard(DOWN_BLOCK, LDS_BYTES);
    if d % CHUNK != 0 || rank % CHUNK != 0 || nt == 0 { core::intrinsics::abort(); }
    unsafe { residual::down::<1, 8>(x, norm.cast(), down.cast(), inject.cast(), y, d, rank, nt, eps) }
} }

gated_residual_down_r8! {
    /// The same for 8 tokens.
    (Args { x: In(x), norm: In::<F16>(norm), down: In::<F16>(down), inject: Maybe::<F16>(inject), y: Out(y), d, rank,
            nt, eps }) => {
    use abi::gated_residual::{CHUNK, DOWN_BLOCK, LDS_BYTES, ROWS};
    gpu::guard(DOWN_BLOCK, LDS_BYTES);
    if d % CHUNK != 0 || rank % CHUNK != 0 || nt == 0 { core::intrinsics::abort(); }
    unsafe {
        residual::down::<{ ROWS as usize }, 1>(x, norm.cast(), down.cast(), inject.cast(), y, d, rank, nt, eps)
    }
} }

gated_residual_up_r1! {
    /// A gated residual's gates and the input of its block, `abi::gated_residual`, for one token.
    (Args { x: In(x), norm: In::<F16>(norm), up: In::<F16>(up), low: In(low), y: Out(y), d, rank, nt, row }) => {
    use abi::gated_residual::{lds_up, CHUNK, UP_BLOCK};
    gpu::guard(UP_BLOCK, lds_up(1));
    if rank % CHUNK != 0 || nt == 0 { core::intrinsics::abort(); }
    unsafe { residual::up::<1, 8>(x, norm.cast(), up.cast(), low, y, d, rank, nt, row) }
} }

gated_residual_up_r8! {
    /// The same for 8 tokens.
    (Args { x: In(x), norm: In::<F16>(norm), up: In::<F16>(up), low: In(low), y: Out(y), d, rank, nt, row }) => {
    use abi::gated_residual::{lds_up, CHUNK, ROWS, UP_BLOCK};
    gpu::guard(UP_BLOCK, lds_up(ROWS));
    if rank % CHUNK != 0 || nt == 0 { core::intrinsics::abort(); }
    unsafe { residual::up::<{ ROWS as usize }, 8>(x, norm.cast(), up.cast(), low, y, d, rank, nt, row) }
} }

gated_residual_write! {
    /// The stream after a block, `abi::gated_residual`.
    (Args { x: In(x), reads: In(reads), out: In(out), y: Out(y), d, row }) => {
    gpu::guard(abi::gated_residual::WRITE_BLOCK, abi::gated_residual::LDS_BYTES);
    unsafe { residual::write(x, reads, out, y, d, row) }
} }

gated_residual_wide! {
    /// A gated residual's norm for a library's product with `down`, `abi::gated_residual`.
    (Args { x: In(x), norm: In::<F16>(norm), reads: In(reads), y: Out::<F16>(y), d, row }) => {
    gpu::guard(abi::gated_residual::WRITE_BLOCK, abi::gated_residual::LDS_BYTES);
    unsafe { residual::wide(x, norm.cast(), reads, y.cast(), d, row) }
} }

gated_residual_low! {
    /// What a library's product with `up` takes from the one with `down`, `abi::gated_residual`.
    (Args { x: In(x), y: Out::<F16>(y), rank }) => {
    gpu::guard(abi::gated_residual::WRITE_BLOCK, abi::gated_residual::LDS_BYTES);
    unsafe { residual::low(x, y.cast(), rank) }
} }

gated_residual_gates! {
    /// The input of a gated residual's block from a library's product with `up`, `abi::gated_residual`.
    (Args { x: In(x), norm: In::<F16>(norm), gates: In(gates), reads: In(reads), y: Out(y), d, row }) => {
    gpu::guard(abi::gated_residual::WRITE_BLOCK, abi::gated_residual::LDS_BYTES);
    unsafe { residual::gates(x, norm.cast(), gates, reads, y, d, row) }
} }

ngram_gates! {
    /// The n-gram embedding's gates, in packed rows with the values, `abi::ngram_embedding`.
    (Args { x: In(x), key: In(key), value: In(value), query_norm: In(query_norm), key_norm: In(key_norm), y: Out(y), d,
            s_key, s_value, eps }) => {
    use abi::ngram_embedding::{CHUNK, GATES_BLOCK, LDS_BYTES};
    gpu::guard(GATES_BLOCK, LDS_BYTES);
    if d % CHUNK != 0 { core::intrinsics::abort() }
    unsafe { ngram::gates(x, key, value, query_norm, key_norm, y, d, s_key, s_value, eps) }
} }

ngram_conv! {
    /// The n-gram embedding's convolution and the stream after the layer, `abi::ngram_embedding`.
    (Args { x: In(x), win: In(win), conv: In::<F16>(conv), norm: In(norm), y: Out(y), d, s_position, s_value,
            s_token }) => {
    gpu::guard(abi::ngram_embedding::CONV_BLOCK, abi::ngram_embedding::LDS_BYTES);
    unsafe { ngram::conv(x, win, conv.cast(), norm, y, d, s_position, s_value, s_token) }
} }

gdn_gate! {
    /// Gated DeltaNet's decay gate and beta, `abi::gdn_gate`.
    (Args { x: In(x), dt_bias: In(dt_bias), a: In(a), b: In(b), y: Out(y), heads, rows, head_dim, x_stride,
            b_stride }) => {
    gpu::guard(abi::gdn_gate::BLOCK, abi::gdn_gate::LDS_BYTES);
    unsafe { kda::gdn_gate(x, dt_bias, a, b, y, heads, rows, head_dim, x_stride, b_stride) }
} }

indexer_pool! {
    /// The DSA indexer's key pooling, `abi::indexer_pool`.
    (Args { key: In::<F16>(key), gate: In::<F16>(gate), row, ape: In(ape), cells: In(cells), y: Out(y), hd, n }) => {
    gpu::guard(abi::indexer_pool::BLOCK, abi::indexer_pool::LDS_BYTES);
    unsafe { elem::indexer_pool(key.cast(), gate.cast(), row, ape, cells, y, hd, n) }
} }

moe_router_ids! {
    /// ggml's fused top-k routing, the chosen experts, `abi::moe_router`.
    (Args { logits: In(logits), bias: In(bias), out: Out(out), n_used, clamp, scale }) => {
    gpu::guard(abi::moe_router::BLOCK, abi::moe_router::LDS_BYTES);
    unsafe { moe::route::<{ abi::moe_router::EPT }, true>(logits, bias, out, n_used, clamp, scale) }
} }

moe_router_w! {
    /// The same, their weights.
    (Args { logits: In(logits), bias: In(bias), out: Out(out), n_used, clamp, scale }) => {
    gpu::guard(abi::moe_router::BLOCK, abi::moe_router::LDS_BYTES);
    unsafe { moe::route::<{ abi::moe_router::EPT }, false>(logits, bias, out, n_used, clamp, scale) }
} }

moe_combine! {
    /// The experts' weighted sum and the shared expert, `abi::moe_combine`.
    (Args { d: In(d), w: In(w), s: Maybe(s), y: Out(y), n_embd, n_used, n }) => {
    gpu::guard(abi::moe_combine::BLOCK, abi::moe_combine::LDS_BYTES);
    unsafe { moe::combine(d, w, s, y, n_embd, n_used, n) }
} }

softmax_router! {
    /// Qwen4's choice of experts and their weights, `abi::softmax_router`.
    (Args { logits: In(logits), ids: Out(ids), w: Out(w), row, n_used }) => {
    gpu::guard(abi::softmax_router::BLOCK, abi::softmax_router::LDS_BYTES);
    unsafe { moe::route_softmax::<{ abi::softmax_router::EPT }>(logits, ids, w, row, n_used) }
} }

moe_combine_gated! {
    /// The experts' weighted sum and the shared expert times its gate, `abi::moe_combine_gated`.
    (Args { d: In(d), w: In(w), s: In(s), gate: In(gate), y: Out(y), n_embd, n_used, n, row }) => {
    gpu::guard(abi::moe_combine_gated::BLOCK, abi::moe_combine_gated::LDS_BYTES);
    unsafe { moe::combine_gated(d, w, s, gate, y, n_embd, n_used, n, row) }
} }

swiglu_f32! {
    /// ggml's swiglu_clamp in f32, `abi::swiglu`.
    (Args { g: In(g), u: In(u), y: Out(y), n, limit }) => {
    gpu::guard(abi::swiglu::BLOCK, abi::swiglu::LDS_BYTES);
    unsafe { elem::swiglu(g, u, y, n, limit) }
} }

swiglu_f16! {
    /// The same reading and writing f16 (the dense GEMMs' outputs, the down GEMM's input).
    (Args { g: In::<F16>(g), u: In::<F16>(u), y: Out::<F16>(y), n, limit }) => {
    gpu::guard(abi::swiglu::BLOCK, abi::swiglu::LDS_BYTES);
    unsafe { elem::swiglu(g.cast::<f16>(), u.cast(), y.cast(), n, limit) }
} }

exl3_fold2t! {
    /// A dense EXL3 linear's folded weight stored transposed, [in][out], for an NN GEMM, `abi::exl3_fold_t`.
    (Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out::<F16>(w), kts, nts, k }) => {
    let w = w.cast::<f16>();
    use abi::exl3_fold_t::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if kts % 8 != 0 || nts % 8 != 0 { core::intrinsics::abort(); }
    match k {
        2 => unsafe { exl3::fold2::<2, true>(trellis, suh, svh, w, kts, nts) },
        3 => unsafe { exl3::fold2::<3, true>(trellis, suh, svh, w, kts, nts) },
        4 => unsafe { exl3::fold2::<4, true>(trellis, suh, svh, w, kts, nts) },
        _ => unsafe { exl3::fold2::<5, true>(trellis, suh, svh, w, kts, nts) },
    }
} }

exl3_moe_route! {
    /// The slots grouped by expert for `exl3_moe_gemm`, `abi::exl3_moe_gemm`.
    (Args { ids: In(ids), slots, experts, meta: Out(meta), mt }) => {
    use abi::exl3_moe_gemm::{MAX_EXPERTS, ROUTE_BLOCK, ROUTE_LDS_BYTES};
    gpu::guard(ROUTE_BLOCK, ROUTE_LDS_BYTES);
    if experts == 0 || experts > MAX_EXPERTS || mt == 0 { core::intrinsics::abort(); }
    unsafe { exl3::moe_route(ids, slots, experts, meta, mt) }
} }

exl3_moe_gather! {
    /// x's rows in expert order as fp16 for `exl3_moe_gemm`, `abi::exl3_moe_gemm`.
    (Args { x: In(x), ids: In(ids), meta: In(meta), suh: In(suh), a: Out::<F16>(a), experts, inf, x_div }) => {
    use abi::exl3_moe_gemm::{GATHER_BLOCK, GATHER_LDS_BYTES, MAX_INF};
    gpu::guard(GATHER_BLOCK, GATHER_LDS_BYTES);
    if inf > MAX_INF || inf % 128 != 0 || x_div == 0 { core::intrinsics::abort(); }
    unsafe { exl3::moe_gather(x, ids, meta, suh, a.cast(), experts, inf, x_div) }
} }

exl3_moe_gemm! {
    /// The grouped expert GEMM for prefill, `abi::exl3_moe_gemm`.
    (Args { a: In::<F16>(a), trellis: In(trellis), meta: In(meta), svh: In(svh), y: Out(y), slots, experts, kts, nts,
            k }) => {
    let a = a.cast::<f16>();
    use abi::exl3_moe_gemm::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    match k {
        2 => unsafe { exl3::moe_gemm::<2>(a, trellis, meta, svh, y, slots, experts, kts, nts) },
        3 => unsafe { exl3::moe_gemm::<3>(a, trellis, meta, svh, y, slots, experts, kts, nts) },
        4 => unsafe { exl3::moe_gemm::<4>(a, trellis, meta, svh, y, slots, experts, kts, nts) },
        _ => unsafe { exl3::moe_gemm::<5>(a, trellis, meta, svh, y, slots, experts, kts, nts) },
    }
} }

exl3_moe_gemm2! {
    /// The grouped expert GEMM for prefill after Kyojin's mpw2, `abi::exl3_moe_gemm`: the experts' K, 2 and 3
    /// (4 and 5 would not fit the registers; the host keeps them on exl3_moe_gemm).
    (Args { a: In::<F16>(a), trellis: In(trellis), meta: In(meta), svh: In(svh), y: Out(y), slots, experts, kts, nts, k,
            expert_order }) => {
    let a = a.cast::<f16>();
    use abi::exl3_moe_gemm::{BLOCK, LDS_BYTES2};
    gpu::guard(BLOCK, LDS_BYTES2);
    let eo = expert_order != 0;
    match k {
        2 => unsafe { exl3::moe_gemm2::<2>(a, trellis, meta, svh, y, slots, experts, kts, nts, eo) },
        3 => unsafe { exl3::moe_gemm2::<3>(a, trellis, meta, svh, y, slots, experts, kts, nts, eo) },
        _ => core::intrinsics::abort(),
    }
} }

exl3_moe_act! {
    /// The experts' gate and up through the clamped SwiGLU into the down GEMM's A, `abi::exl3_moe_gemm`.
    (Args { gu: In(gu), ids: In(ids), meta: In(meta), suh: In(suh), a: Out::<F16>(a), experts, inter, slots,
            limit }) => {
    use abi::exl3_moe_gemm::{GATHER_BLOCK, GATHER_LDS_BYTES, MAX_INF};
    gpu::guard(GATHER_BLOCK, GATHER_LDS_BYTES);
    if inter > MAX_INF || inter % 128 != 0 { core::intrinsics::abort(); }
    unsafe { exl3::moe_act(gu, ids, meta, suh, a.cast(), experts, inter, slots, limit) }
} }

exl3_linear_ids! {
    /// The expert GEMV, `abi::exl3_linear_ids`: `exl3_linear` at one row per slot, each slot z through expert
    /// ids[z] of a stack. Pointers move to the slot's expert, input, output, partials and counters; the body is the
    /// same.
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), ids: In::<i32>(ids), kts, nts, k, x_div }) => {
    use abi::exl3_linear::{lds_bytes, BLOCK, COLS};
    let ksplit = gpu::dispatch().grid_size_y;
    gpu::guard(BLOCK, lds_bytes(kts / ksplit, 1));
    let z = workgroup_id_z() as usize;
    let e = unsafe { *ids.add(z) } as usize;
    let (inf, outf) = (16 * kts as usize, 16 * nts as usize);
    let groups = nts.div_ceil(COLS) as usize;
    let tw = (kts * nts * 16 * k) as usize;
    let (x, trellis, suh, svh, y) = unsafe {
        (x.add(z / x_div as usize * inf), trellis.add(e * tw), suh.add(e * inf), svh.add(e * outf), y.add(z * outf))
    };
    let (part, counters) = unsafe { (part.add(z * groups * ksplit as usize * COLS as usize * 16), counters.add(z * groups)) };
    match k {
        2 => unsafe { exl3::linear::<2, 1>(x, trellis, suh, svh, y, part, counters, kts, nts, 1) },
        3 => unsafe { exl3::linear::<3, 1>(x, trellis, suh, svh, y, part, counters, kts, nts, 1) },
        4 => unsafe { exl3::linear::<4, 1>(x, trellis, suh, svh, y, part, counters, kts, nts, 1) },
        _ => unsafe { exl3::linear::<5, 1>(x, trellis, suh, svh, y, part, counters, kts, nts, 1) },
    }
} }

exl3_share! {
    /// The slots of a launch by their experts, `abi::exl3_share`.
    (Args { ids: In::<i32>(ids), table: Out(table), slots }) => {
    use abi::exl3_share::{BLOCK, LDS_BYTES, MAX_SLOTS};
    gpu::guard(BLOCK, LDS_BYTES);
    if slots > MAX_SLOTS { core::intrinsics::abort(); }
    unsafe { exl3::share(ids, table, slots) }
} }

exl3_linear_shared! {
    /// The expert GEMV with an expert decoded once for the slots of a place, `abi::exl3_linear_shared`: block z has
    /// place z of the table. Pointers move to the place's expert and counters; the body finds the slots' inputs,
    /// outputs and partials.
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), table: In::<i32>(table), kts, nts, k, x_div }) => {
    use abi::exl3_linear::{BLOCK, COLS};
    use abi::{exl3_linear_shared::lds_bytes, exl3_share::PLACE};
    gpu::guard(BLOCK, lds_bytes(kts / gpu::dispatch().grid_size_y));
    let z = workgroup_id_z() as usize;
    let place = unsafe { table.add(z * PLACE as usize) };
    let (e, n) = unsafe { (*place, *place.add(1) as usize) };
    if e < 0 { return; }
    let slots = core::array::from_fn(|r| unsafe { *place.add(2 + r) } as usize);
    let (e, inf, outf) = (e as usize, 16 * kts as usize, 16 * nts as usize);
    let tw = (kts * nts * 16 * k) as usize;
    let (trellis, suh, svh) = unsafe { (trellis.add(e * tw), suh.add(e * inf), svh.add(e * outf)) };
    let (counters, x_div) = (unsafe { counters.add(z * nts.div_ceil(COLS) as usize) }, x_div as usize);
    macro_rules! at {
        ($rate:literal) => { unsafe {
            exl3::linear_shared::<$rate>(x, trellis, suh, svh, y, part, counters, slots, n, kts, nts, x_div)
        } };
    }
    match k { 2 => at!(2), 3 => at!(3), 4 => at!(4), _ => at!(5) }
} }

/// The decode GEMV spike at K = 2 and K = 3; see `abi::exl3_gemv_spike` and exl3.rs.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn exl3_gemv_spike2(trellis: *const u16, x: *const f16, part: *mut f32, kts: u32, nts: u32) {
    unsafe { exl3::gemv_spike::<2>(trellis, x, part, kts, nts) }
}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn exl3_gemv_spike3(trellis: *const u16, x: *const f16, part: *mut f32, kts: u32, nts: u32) {
    unsafe { exl3::gemv_spike::<3>(trellis, x, part, kts, nts) }
}

/// c[i] = a[i] + b[i] for i < n, launched as `abi::vadd::grid(n)` blocks of `abi::vadd::BLOCK`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vadd(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    let i = workgroup_id_x() * abi::vadd::BLOCK + workitem_id_x();
    if i < n {
        unsafe { *c.add(i as usize) = *a.add(i as usize) + *b.add(i as usize) };
    }
}

#[inline(always)]
unsafe fn kda_scan_v<const V: u32>(q: *const f32, k: *const f32, v: *const f32, g: *const f32, beta: *const f32, state: *mut f32,
                                   planes: *mut f32, scores: *mut f32, desc: *const i32, n_head: u32, lane_stride: u32, scale: f32,
                                   v_stride: u32) {
    use abi::kda_scan::{BLOCK, DESC, HEAD_DIM, LDS_BYTES, WAVE};
    gpu::guard(BLOCK, LDS_BYTES);
    let id = workitem_id_x();
    let (lane, wave) = ((id % WAVE) as usize, (id / WAVE) as usize);
    let (col, h, entry) = (workgroup_id_x() as usize * (BLOCK / WAVE) as usize + wave, workgroup_id_y() as usize, workgroup_id_z() as usize);
    let d = unsafe { desc.add(entry * DESC) };
    let (ln, row0, n, plane0) = unsafe { (*d as usize, *d.add(1) as usize, *d.add(2) as usize, *d.add(3) as usize) };
    if n == 0 { return; }
    let nh = n_head as usize;
    let head = h * HEAD_DIM * HEAD_DIM + col * HEAD_DIM;      // the column inside one state
    let row = (row0 * nh + h) * HEAD_DIM;                     // (row, head) inside q, k, v, g, scores
    unsafe {
        kda::scan::<V>(lane, col, n, state.add(ln * lane_stride as usize + head), q.add(row), k.add(row),
                       v.add(row0 * v_stride as usize + h * HEAD_DIM), v_stride as usize, g.add(row),
                       beta.add(row0 * nh + h), scores.add(row), nh * HEAD_DIM, nh,
                       planes.add(plane0 * nh * HEAD_DIM * HEAD_DIM + head), nh * HEAD_DIM * HEAD_DIM, scale)
    }
}

kda_scan! {
    /// The KDA scan per lane: see `abi::kda_scan` and kda.rs.
    (Args { q: In(q), k: In(k), v: In(v), g: In(g), beta: In(beta), state: InOut(state), planes: Out(planes),
            scores: Out(scores), desc: In(desc), n_head, lane_stride, scale, v_stride }) => {
    unsafe { kda_scan_v::<{ kda::EXACT }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) }
} }

kda_scan_mutant! {
    /// The scan with one site changed (`variant`: kda.rs's constants): the controls the per-operation tests must
    /// see fail.
    (Args { q: In(q), k: In(k), v: In(v), g: In(g), beta: In(beta), state: InOut(state), planes: Out(planes),
            scores: Out(scores), desc: In(desc), n_head, lane_stride, scale, v_stride, variant }) => {
    match variant {
        kda::KV_UNFUSED => unsafe { kda_scan_v::<{ kda::KV_UNFUSED }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) },
        kda::STATE_UNFUSED => unsafe { kda_scan_v::<{ kda::STATE_UNFUSED }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) },
        kda::ATTN_UNFUSED => unsafe { kda_scan_v::<{ kda::ATTN_UNFUSED }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) },
        kda::EXP_FAST => unsafe { kda_scan_v::<{ kda::EXP_FAST }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) },
        _ => unsafe { kda_scan_v::<{ kda::TREE_REVERSED }>(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale, v_stride) },
    }
} }

/// One descriptor entry: (lane, first row, rows, first plane).
#[inline(always)]
unsafe fn kda_entry(desc: *const i32, e: usize) -> (usize, usize, usize, usize) {
    let d = unsafe { desc.add(e * abi::kda_scan::DESC) };
    unsafe { (*d as usize, *d.add(1) as usize, *d.add(2) as usize, *d.add(3) as usize) }
}

kda_win! {
    /// The convolution's input for rows of several lanes: see `abi::kda_win`. Words, not floats: it moves bytes.
    (Args { conv_in: Out(conv_in), qkv: In(qkv), win: In(win), desc: In(desc), rows, chans, d_conv, entries }) => {
    use abi::kda_win::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let i = workgroup_id_x() * BLOCK + workitem_id_x();
    if i >= rows * chans { return; }
    let (r, ch, c, w) = ((i / chans) as usize, (i % chans) as usize, chans as usize, d_conv as usize - 1);
    let mut e = 0;
    while e < entries as usize {
        let (lane, row0, n, _) = unsafe { kda_entry(desc, e) };
        if r >= row0 && r < row0 + n {
            let t = r - row0;
            let dst = unsafe { conv_in.add((r * c + ch) * (w + 1)) };
            let mut x = 0;
            while x < w {
                // the input w - x rows back: a row of this entry, or the lane's window (oldest first) before its first
                let back = w - x;
                let word = if t >= back { unsafe { *qkv.add((r - back) * c + ch) } } else { unsafe { *win.add((lane * c + ch) * w + t + x) } };
                unsafe { *dst.add(x) = word };
                x += 1;
            }
            unsafe { *dst.add(w) = *qkv.add(r * c + ch) };
            return;
        }
        e += 1;
    }
} }

kda_put! {
    /// What a lane keeps after its rows: see `abi::kda_put`.
    (Args { win: Out(win), state: Out(state), planes: In(planes), conv_in: In(conv_in), desc: In(desc), chans, d_conv,
            state_len, restore }) => {
    use abi::kda_put::{blocks, win_blocks, BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let per = blocks(chans, state_len, restore != 0);
    let (b, id) = (workgroup_id_x(), workitem_id_x());
    let (e, local) = ((b / per) as usize, b % per);
    let (lane, row0, n, plane0) = unsafe { kda_entry(desc, e) };
    if n == 0 { return; }
    let (c, w, last) = (chans as usize, d_conv as usize - 1, row0 + n - 1);
    if local < win_blocks(chans) {
        let ch = (local * BLOCK + id) as usize;
        if ch >= c { return; }
        let mut x = 0;
        while x < w {
            unsafe { *win.add((lane * c + ch) * w + x) = *conv_in.add((last * c + ch) * (w + 1) + x + 1) };
            x += 1;
        }
    } else {
        let i = ((local - win_blocks(chans)) * BLOCK + id) as usize;
        if i >= state_len as usize { return; }
        unsafe { *state.add(lane * state_len as usize + i) = *planes.add((plane0 + n - 1) * state_len as usize + i) };
    }
} }

/// y[i] = expf(x[i]), the precise exp (gpu::expf): launched as `abi::expf_probe::grid(n)` blocks. For the
/// per-operation test that holds it to the device's own exp over every input.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn expf_probe(x: *const f32, y: *mut f32, n: u32) {
    let i = workgroup_id_x() * abi::expf_probe::BLOCK + workitem_id_x();
    if i < n {
        unsafe { *y.add(i as usize) = gpu::expf(*x.add(i as usize)) };
    }
}

/// The same with `expf_fast`: the control the per-operation test must see fail.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn expf_probe_fast(x: *const f32, y: *mut f32, n: u32) {
    let i = workgroup_id_x() * abi::expf_probe::BLOCK + workitem_id_x();
    if i < n {
        unsafe { *y.add(i as usize) = gpu::expf_fast(*x.add(i as usize)) };
    }
}

/// vadd with the lowest bit of every sum flipped: a control for the per-operation tests, never real work.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn vadd_mutant(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    let i = workgroup_id_x() * abi::vadd::BLOCK + workitem_id_x();
    if i < n {
        let s = unsafe { *a.add(i as usize) + *b.add(i as usize) };
        unsafe { *c.add(i as usize) = f32::from_bits(s.to_bits() ^ 1) };
    }
}

/// Launch-sized LDS under the guard (`abi::lds_probe`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn lds_probe(out: *mut u32) {
    use abi::lds_probe::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u32>();
    let (t, b) = (workitem_id_x(), workgroup_id_x());
    unsafe { *lds.add(t as usize) = 3 * t + b };
    gpu::sync_threads();
    let v = unsafe { *lds.add(((t + 1) % BLOCK) as usize) };
    unsafe { *out.add((b * BLOCK + t) as usize) = v };
}

/// What the dispatch packet records for this launch (`abi::lds_echo`). Unguarded on purpose.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn lds_echo(out: *mut u32) {
    if workitem_id_x() == 0 && workgroup_id_x() == 0 {
        let p = gpu::dispatch();
        unsafe {
            *out = p.group_segment_size;
            *out.add(1) = p.workgroup_size_x as u32;
            *out.add(2) = p.private_segment_size;
        }
    }
}

/// Shadow mode's comparison (`abi::shadow_cmp`): copies ggml's output through and counts the
/// words the Rust kernel's differs in.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn shadow_cmp(dst: *mut u32, a: *const u32, b: *const u32, n: u32, counter: *mut u32) {
    use abi::shadow_cmp::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let i = (workgroup_id_x() * BLOCK + workitem_id_x()) as usize;
    if i < n as usize {
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        unsafe { *dst.add(i) = x };
        if x != y {
            unsafe { core::sync::atomic::AtomicU32::from_ptr(counter) }.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// For the Rust indexer: ggml's descending argsort of each row of x [ncols, nrows] (ncols <= 1024)
/// through `topk::ggml_argsort_desc`, every index out — held against ggml's ARGSORT on the same rows
/// (`abi::topk_argsort`). One block per row.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_ggml_argsort(x: *const f32, out: *mut i32, ncols: u32) {
    unsafe { ggml_argsort_rows::<false>(x, out, ncols) }
}

/// The same with equal scores swapped too: the control a tie class must catch, never real work.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_ggml_argsort_mutant(x: *const f32, out: *mut i32, ncols: u32) {
    unsafe { ggml_argsort_rows::<true>(x, out, ncols) }
}

#[inline(always)]
unsafe fn ggml_argsort_rows<const MUTANT: bool>(x: *const f32, out: *mut i32, ncols: u32) {
    use abi::topk_argsort::{BLOCK, IDX_OFF, LDS_BYTES, ROW_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (d, row) = unsafe { (lds.add(IDX_OFF) as *mut u32, lds.add(ROW_OFF) as *mut f32) };
    let (t, r) = (workitem_id_x(), workgroup_id_x() as usize);
    let x = unsafe { x.add(r * ncols as usize) };
    let mut c = t;
    while c < ncols { unsafe { *row.add(c as usize) = *x.add(c as usize) }; c += BLOCK; }
    // the network's first barrier (after it numbers the slots) also publishes the row
    unsafe { topk::ggml_argsort_desc::<MUTANT>(d, row, ncols, t, BLOCK) };
    let mut c = t;
    while c < ncols { unsafe { *out.add(r * ncols as usize + c as usize) = *d.add(c as usize) as i32 }; c += BLOCK; }
}

/// Each row of x [ncols, nrows] (ncols <= 1024) in rocPRIM's order — `topk::rank` of every
/// entry, sorted largest first — every index out; held against the host's stable radix order
/// (`abi::topk_rank_sort`). One block per row.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_rank_sort(x: *const f32, out: *mut i32, ncols: u32) {
    use abi::topk_rank_sort::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let ranks = gpu_launch_sized_workgroup_mem::<u64>();
    let (t, r) = (workitem_id_x(), workgroup_id_x() as usize);
    let x = unsafe { x.add(r * ncols as usize) };
    let np = ncols.next_power_of_two();
    // padding ranks 0, below every real rank (a real one has the complement of its index below)
    let mut i = t;
    while i < np { unsafe { *ranks.add(i as usize) = if i < ncols { topk::rank(*x.add(i as usize), i) } else { 0 } }; i += BLOCK; }
    gpu::sync_threads();
    unsafe { topk::sort_desc_u64(ranks, np, t, BLOCK) };
    let mut i = t;
    while i < ncols { unsafe { *out.add(r * ncols as usize + i as usize) = topk::rank_index(*ranks.add(i as usize)) as i32 }; i += BLOCK; }
}

/// Every i < n with x[i] > thr writes i to out[slot], its slot from `topk::compact` on *count —
/// dense, in no fixed order; held against the host's set (`abi::topk_compact`).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_compact(x: *const f32, thr: f32, out: *mut u32, count: *mut u32, n: u32) {
    use abi::topk_compact::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let i = workgroup_id_x() * BLOCK + workitem_id_x();
    let keep = i < n && unsafe { *x.add(i as usize) } > thr;
    let slot = unsafe { topk::compact(keep, count) };
    if keep { unsafe { *out.add(slot as usize) = i }; }
}

topk_bitonic! {
    /// `abi::topk_select::bitonic`: up to 1,024 pools, ggml's network over the query's row, its
    /// first k indices out — ggml's selection bit for bit, ties in the network's order.
    (Args { scores: In(scores), p, k, sel: Out(sel) }) => {
    use abi::topk_select::bitonic::{BLOCK, IDX_OFF, LDS_BYTES, ROW_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (d, row) = unsafe { (lds.add(IDX_OFF) as *mut u32, lds.add(ROW_OFF) as *mut f32) };
    let (tid, t) = (workitem_id_x(), workgroup_id_x() as usize);
    let x = unsafe { scores.add(t * p as usize) };
    let mut c = tid;
    while c < p { unsafe { *row.add(c as usize) = *x.add(c as usize) }; c += BLOCK; }
    unsafe { topk::ggml_argsort_desc::<false>(d, row, p, tid, BLOCK) };
    let mut c = tid;
    while c < k { unsafe { *sel.add(t * k as usize + c as usize) = *d.add(c as usize) as i32 }; c += BLOCK; }
} }

/// `abi::topk_select::stream`: past 1,024 pools, the exact top k of this split's range of the
/// query's pools under `topk::rank` — rocPRIM's order, total, so any exact top k is ggml's. Tiles of
/// BLOCK pools, one a thread: a pool whose rank beats the k-th kept one (`theta`) goes to the
/// staging slots (`topk::compact`); when the next tile might not fit, kept and staging are sorted
/// together and the best KEEP stay. A pool turned away ranked below a theta that only rises, so it
/// is not in the final top k, whatever the order the pools come in. One split writes the indices
/// to `sel`; several write their kept ranks to `cand` for `topk_merge`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn topk_stream(scores: *const f32, p: u32, k: u32, splits: u32, sel: *mut i32, cand: *mut u64) {
    use abi::topk_select::stream::{BLOCK, CAP, COUNT_OFF, KEEP, LDS_BYTES, RANKS_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (ranks, count) = unsafe { (lds.add(RANKS_OFF) as *mut u64, lds.add(COUNT_OFF) as *mut u32) };
    let (tid, g) = (workitem_id_x(), workgroup_id_x());
    let (t, s) = (g / splits, g % splits);
    let chunk = p.div_ceil(splits);
    let (lo, hi) = ((s * chunk).min(p), ((s + 1) * chunk).min(p));
    let row = unsafe { scores.add(t as usize * p as usize) };
    // every slot the minimum rank, 0: below any pool's
    let mut j = tid;
    while j < KEEP + CAP { unsafe { *ranks.add(j as usize) = 0 }; j += BLOCK; }
    if tid == 0 { unsafe { *count = 0 }; }
    gpu::sync_threads();
    let mut theta = 0u64;
    let mut base = lo;
    while base < hi {
        let i = base + tid;
        let r = if i < hi { topk::rank(unsafe { *row.add(i as usize) }, i) } else { 0 };
        let keep = r > theta;
        let slot = unsafe { topk::compact(keep, count) };
        if keep { unsafe { *ranks.add((KEEP + slot) as usize) = r }; }
        gpu::sync_threads();
        base += BLOCK;
        // every thread must take the same branch: read the count, then let no wave move on (and
        // add to it) before all have read it
        let n = unsafe { *count };
        gpu::sync_threads();
        if n > CAP - BLOCK || (base >= hi && n > 0) {
            unsafe { topk::sort_desc_u64(ranks, KEEP + CAP, tid, BLOCK) };
            theta = unsafe { *ranks.add(KEEP as usize - 1) };
            let mut j = KEEP + tid;
            while j < KEEP + CAP { unsafe { *ranks.add(j as usize) = 0 }; j += BLOCK; }
            if tid == 0 { unsafe { *count = 0 }; }
            gpu::sync_threads();
        }
    }
    let mut j = tid;
    while j < k {
        let r = unsafe { *ranks.add(j as usize) };
        if splits == 1 {
            unsafe { *sel.add(t as usize * k as usize + j as usize) = topk::rank_index(r) as i32 };
        } else {
            unsafe { *cand.add(g as usize * k as usize + j as usize) = r };
        }
        j += BLOCK;
    }
}

topk_merge! {
    /// `abi::topk_select::merge`: the top k of a query's splits' candidates (k ranks each, padding
    /// rank 0 where a split saw fewer pools) — the top k of the union, exactly, for a total order.
    (Args { cand: In(cand), splits, k, sel: Out(sel) }) => {
    use abi::topk_select::merge::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    let ranks = gpu_launch_sized_workgroup_mem::<u64>();
    let (tid, t) = (workitem_id_x(), workgroup_id_x() as usize);
    let n = splits * k;
    let np = n.next_power_of_two();
    let mut j = tid;
    while j < np { unsafe { *ranks.add(j as usize) = if j < n { *cand.add(t * n as usize + j as usize) } else { 0 } }; j += BLOCK; }
    gpu::sync_threads();
    unsafe { topk::sort_desc_u64(ranks, np, tid, BLOCK) };
    let mut j = tid;
    while j < k { unsafe { *sel.add(t * k as usize + j as usize) = topk::rank_index(*ranks.add(j as usize)) as i32 }; j += BLOCK; }
} }

/// The pools a query at `pos` sees: pool p's last cell 4p+3 must be <= pos — the rule of the
/// 0/−inf mask that the model graph adds through ggml — so the first (pos + 1) / 4, at most p. Positions arrive
/// as f32 (the graph's `pos` input), exact for any context this runs.
#[inline(always)]
pub(crate) fn visible(pos: f32, p: u32) -> u32 {
    ((pos as u32 + 1) / 4).min(p)
}

lid_scores! {
    /// `abi::lid_scores`: the score plane [p, t] of ggml's indexer chain — `LIGHTNING_INDEXER` plus its mask —
    /// bit for bit, from what the model holds: keys read as f16 from the pool cache (widening is exact, as ggml's
    /// cast), visibility from the query's position: a pool it cannot see is −inf, one it can is `score + 0` (the mask's
    /// +0: an underflowed −0 becomes +0, as in the chain's add). A block of pools the query cannot see writes −inf
    /// without scoring. `variant` picks a control. `pbase[t]` is query t's first pool row in `cache`: a
    /// slot's pools start there, and `i` stays the slot's own pool index -- the plane's column, the top-k's answer.
    /// Only where the keys are read moves.
    (Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), out: Out(out), p, variant, pbase: In(pbase) }) => {
    match variant {
        lid::DOT_UNFUSED => unsafe { lid_scores_v::<{ lid::DOT_UNFUSED }>(q, cache, w, pos, out, p, pbase) },
        lid::SCORE_UNFUSED => unsafe { lid_scores_v::<{ lid::SCORE_UNFUSED }>(q, cache, w, pos, out, p, pbase) },
        lid::TREE_REVERSED => unsafe { lid_scores_v::<{ lid::TREE_REVERSED }>(q, cache, w, pos, out, p, pbase) },
        _ => unsafe { lid_scores_v::<{ lid::EXACT }>(q, cache, w, pos, out, p, pbase) },
    }
} }

/// Lane l's dims 4l..4l+3 of pool key `i`, widened from the f16 cache.
#[inline(always)]
unsafe fn key4(cache: *const u16, i: usize, lane: usize, head_dim: usize) -> [f32; 4] {
    let b = unsafe { cache.add(i * head_dim + lane * 4) };
    unsafe { [f16::from_bits(*b) as f32, f16::from_bits(*b.add(1)) as f32, f16::from_bits(*b.add(2)) as f32, f16::from_bits(*b.add(3)) as f32] }
}

#[inline(always)]
unsafe fn lid_scores_v<const V: u32>(q: *const f32, cache: *const u16, w: *const f32, pos: *const f32, out: *mut f32, p: u32,
                                      pbase: *const u32) {
    use abi::lid_scores::{blocks, BLOCK, DST_OFF, HEADS, HEAD_DIM, LDS_BYTES, POOLS_PER_BLOCK, Q_OFF, W_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (q_sh, w_sh, dst_sh) = unsafe { (lds.add(Q_OFF) as *mut f32, lds.add(W_OFF) as *mut f32, lds.add(DST_OFF) as *mut f32) };
    let (tid, g) = (workitem_id_x(), workgroup_id_x());
    let nb = blocks(p);
    let (pb, t) = (g % nb, (g / nb) as usize);
    let first = pb * POOLS_PER_BLOCK;
    let n_vis = visible(unsafe { *pos.add(t) }, p);
    let orow = unsafe { out.add(t * p as usize) };
    if first >= n_vis {
        // none of this block's pools is seen: −inf, what score + mask(−inf) gives. The whole block takes
        // this branch, so no barrier is left waiting.
        let i = first + tid;
        if tid < POOLS_PER_BLOCK && i < p { unsafe { *orow.add(i as usize) = f32::NEG_INFINITY }; }
        return;
    }
    // the query's slot: its pools start pbase[t] rows into the cache. `--cfg lid_nobase` / `lid_pbase0` build the
    // negative controls that the per-operation tests with a pool base must catch: the base ignored, or query 0's
    // for every query.
    #[cfg(not(any(lid_nobase, lid_pbase0)))]
    let cache = unsafe { cache.add(*pbase.add(t) as usize * HEAD_DIM) };
    #[cfg(lid_pbase0)]
    let cache = unsafe { cache.add(*pbase as usize * HEAD_DIM) };
    #[cfg(lid_nobase)]
    let _ = pbase;
    let (lane, wave) = ((tid % 32) as usize, (tid / 32) as usize);
    let start = first as usize + wave * 8;
    let mut kr = [[0f32; 4]; 8];
    for kk in 0..8 {
        let i = start + kk;
        if i < p as usize { kr[kk] = unsafe { key4(cache, i, lane, HEAD_DIM) }; }
    }
    let (qt, wt) = unsafe { (q.add(t * HEADS * HEAD_DIM), w.add(t * HEADS)) };
    let mut i = tid as usize;
    while i < HEADS * HEAD_DIM { unsafe { *q_sh.add(i) = *qt.add(i) }; i += BLOCK as usize; }
    if (tid as usize) < HEADS { unsafe { *w_sh.add(tid as usize) = *wt.add(tid as usize) }; }
    gpu::sync_threads();
    let score = lid::scores8::<V>(&kr, |h| unsafe {
        let b = q_sh.add(h * HEAD_DIM + lane * 4);
        [*b, *b.add(1), *b.add(2), *b.add(3)]
    }, |h| unsafe { *w_sh.add(h) }, lane == 0);
    if lane == 0 {
        for kk in 0..8 { unsafe { *dst_sh.add(wave * 8 + kk) = score[kk] }; }
    }
    gpu::sync_threads();
    if tid < POOLS_PER_BLOCK {
        let i = first + tid;
        if i < p {
            let x = if i < n_vis { (unsafe { *dst_sh.add(tid as usize) }) + 0.0 } else { f32::NEG_INFINITY };
            unsafe { *orow.add(i as usize) = x };
        }
    }
}

lid_wmma! {
    /// `abi::lid_wmma`: the tensor-core indexer score plane, the inexact arm.
    (Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), out: Out(out), p, t, pbase: In(pbase), nq }) => {
    use abi::lid_wmma::{BLOCK, HEADS, LDS_BYTES, NQ};
    gpu::guard(BLOCK, LDS_BYTES);
    match nq {
        NQ => unsafe { lid::wmma_plane::<4, HEADS>(q, cache, w, pos, out, p, t, pbase, nq) },
        1 => unsafe { lid::wmma_plane::<1, HEADS>(q, cache, w, pos, out, p, t, pbase, nq) },
        _ => core::intrinsics::abort(),
    }
} }

block_scores! {
    /// Qwen4's indexer: the blocks' scores of 4 heads without weights, `abi::block_scores`.
    (Args { q: In(q), cache: In(cache), pos: In(pos), out: Out(out), p, t, pbase: In(pbase), nq }) => {
    use abi::block_scores::{BLOCK, HEADS, LDS_BYTES, NQ};
    gpu::guard(BLOCK, LDS_BYTES);
    let w = core::ptr::null();
    match nq {
        NQ => unsafe { lid::wmma_plane::<4, HEADS>(q, cache, w, pos, out, p, t, pbase, nq) },
        1 => unsafe { lid::wmma_plane::<1, HEADS>(q, cache, w, pos, out, p, t, pbase, nq) },
        _ => core::intrinsics::abort(),
    }
} }

rms_norm_rope! {
    /// Qwen4's queries and keys, normed and rotated, `abi::rms_norm_rope`.
    (Args { x: In(x), w: In(w), rates: In(rates), pos: In(pos), y: Out(y), ncols, nheads, pairs, s_head, s_row,
            eps }) => {
    gpu::guard(abi::rms_norm_rope::BLOCK, abi::rms_norm_rope::LDS_BYTES);
    unsafe { sparse::rms_norm_rope(x, w, rates, pos, y, ncols, nheads, pairs, s_head, s_row, eps) }
} }

rows_mean! {
    /// The mean of each four cached rows, `abi::rows_mean`.
    (Args { x: In::<F16>(x), cells: In(cells), y: Out(y), row, ncols, n }) => {
    gpu::guard(abi::rows_mean::BLOCK, abi::rows_mean::LDS_BYTES);
    unsafe { sparse::rows_mean(x.cast(), cells, y, row, ncols, n) }
} }

sparse_attn_kv! {
    /// Qwen4's attention over the chosen cells, `abi::sparse_attn_kv`.
    (Args { q: In(q), gate: In(gate), k: In::<F16>(k), v: In::<F16>(v), cells: In(cells), mask: In(mask), out: Out(out),
            n_sel, s_head, s_row }) => {
    gpu::guard(abi::sparse_attn_kv::BLOCK, abi::sparse_attn_kv::LDS_BYTES);
    unsafe { sparse::attention(q, gate, k.cast(), v.cast(), cells, mask, out, n_sel, s_head, s_row) }
} }

sparse_attn_kv_part! {
    /// A piece of a token's attention over the chosen cells, `abi::sparse_attn_kv_part`.
    (Args { q: In(q), k: In::<F16>(k), v: In::<F16>(v), cells: In(cells), mask: In(mask), part: Out(part), n_sel,
            pieces }) => {
    gpu::guard(abi::sparse_attn_kv_part::BLOCK, abi::sparse_attn_kv_part::LDS_BYTES);
    unsafe { sparse::part(q, k.cast(), v.cast(), cells, mask, part, n_sel, pieces) }
} }

sparse_attn_kv_fold! {
    /// The pieces of each token's attention put together, `abi::sparse_attn_kv_fold`.
    (Args { part: In(part), gate: In(gate), out: Out(out), pieces, s_head, s_row }) => {
    gpu::guard(abi::sparse_attn_kv_fold::BLOCK, abi::sparse_attn_kv_fold::LDS_BYTES);
    unsafe { sparse::fold(part, gate, out, pieces, s_head, s_row) }
} }

sparse_attn_part! {
    /// A piece of a token's sparse attention, `abi::sparse_attn_part`.
    (Args { q: In(q), kv: In::<F16>(kv), cells: In(cells), mask: In(mask), part: Out(part), n_sel, pieces, scale }) => {
    gpu::guard(abi::sparse_attn_part::BLOCK, abi::sparse_attn_part::LDS_BYTES);
    unsafe { sparse_split::part(q, kv.cast(), cells, mask, part, n_sel, pieces, scale) }
} }

sparse_attn_fold! {
    /// The pieces of each token's sparse attention put together, `abi::sparse_attn_fold`.
    (Args { part: In(part), out: Out(out), pieces, n_tok }) => {
    gpu::guard(abi::sparse_attn_fold::BLOCK, abi::sparse_attn_fold::LDS_BYTES);
    unsafe { sparse_split::fold(part, out, pieces, n_tok) }
} }

lid_select! {
    /// `abi::lid_select`: the lightning indexer's score core and its top-k in one kernel — ggml's
    /// chain bit for bit, without the score plane — fed what the model holds (the f16 pool cache, the
    /// query's position). Each pass scores TILE pools (lid.rs) into LDS; past MAX_P_BITONIC pools the
    /// tile feeds the streaming top-k, up to it the row stays in LDS (unseen pools −inf) and ggml's network
    /// sorts it at the end. Past it the block looks only at its split's seen pools and, after them, at
    /// most k_sel unseen ones as −inf candidates without scoring: those tie at −inf and rank by index, so
    /// no later one can make the cut. Barriers per pass: after the tile is written (A), after it is read
    /// (B), after the staging count is read (C).
    (Args { q: In(q), cache: In(cache), w: In(w), pos: In(pos), p, k_sel, splits, force_rank, sel: Out(sel),
            cand: MaybeOut(cand) }) => {
    use abi::lid_select::{BLOCK, CAP, COUNT_OFF, HEADS, HEAD_DIM, KEEP, LDS_BYTES, MAX_P_BITONIC, Q_OFF, ROW_OFF, SEL_OFF,
                          SLOTS_OFF, TILE, TILE_OFF, W_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (q_sh, w_sh, tile) = unsafe { (lds.add(Q_OFF) as *mut f32, lds.add(W_OFF) as *mut f32, lds.add(TILE_OFF) as *mut f32) };
    let (ranks, row, slots, count) = unsafe {
        (lds.add(SEL_OFF) as *mut u64, lds.add(ROW_OFF) as *mut f32, lds.add(SLOTS_OFF) as *mut u32, lds.add(COUNT_OFF) as *mut u32)
    };
    let (tid, g) = (workitem_id_x(), workgroup_id_x());
    let (t, s) = (g / splits, g % splits);
    let (lane, wave) = ((tid % 32) as usize, (tid / 32) as usize);
    let bitonic = p <= MAX_P_BITONIC && force_rank == 0;
    let chunk = p.div_ceil(splits);
    let (lo, hi) = ((s * chunk).min(p), ((s + 1) * chunk).min(p));
    let n_vis = visible(unsafe { *pos.add(t as usize) }, p);
    let end = if bitonic { hi } else { hi.min(lo.max(n_vis) + k_sel) };
    let (qt, wt) = unsafe { (q.add(t as usize * HEADS * HEAD_DIM), w.add(t as usize * HEADS)) };
    let mut i = tid as usize;
    while i < HEADS * HEAD_DIM { unsafe { *q_sh.add(i) = *qt.add(i) }; i += BLOCK as usize; }
    if (tid as usize) < HEADS { unsafe { *w_sh.add(tid as usize) = *wt.add(tid as usize) }; }
    if !bitonic {
        let mut j = tid;
        while j < KEEP + CAP { unsafe { *ranks.add(j as usize) = 0 }; j += BLOCK; }
        if tid == 0 { unsafe { *count = 0 }; }
    }
    gpu::sync_threads();
    let mut theta = 0u64;
    let mut base = lo;
    while base < end {
        // score the pass only if the query sees any of it (the same for the whole block)
        if base < n_vis {
            let start = base as usize + wave * 8;
            let mut kr = [[0f32; 4]; 8];
            for kk in 0..8 {
                let i = start + kk;
                if i < p as usize { kr[kk] = unsafe { key4(cache, i, lane, HEAD_DIM) }; }
            }
            let score = lid::scores8::<{ lid::EXACT }>(&kr, |h| unsafe {
                let b = q_sh.add(h * HEAD_DIM + lane * 4);
                [*b, *b.add(1), *b.add(2), *b.add(3)]
            }, |h| unsafe { *w_sh.add(h) }, lane == 0);
            if lane == 0 {
                for kk in 0..8 { unsafe { *tile.add(wave * 8 + kk) = score[kk] }; }
            }
        }
        gpu::sync_threads(); // A
        let i = base + tid;
        let live = tid < TILE && i < end;
        let x = if !live { 0.0 } else if i < n_vis { (unsafe { *tile.add(tid as usize) }) + 0.0 } else { f32::NEG_INFINITY };
        if bitonic {
            if live { unsafe { *row.add(i as usize) = x }; }
            gpu::sync_threads(); // B
        } else {
            let r = if live { topk::rank(x, i) } else { 0 };
            let keep = r > theta;
            let slot = unsafe { topk::compact(keep, count) };
            if keep { unsafe { *ranks.add((KEEP + slot) as usize) = r }; }
            gpu::sync_threads(); // B
            let n = unsafe { *count };
            gpu::sync_threads(); // C
            if n > CAP - TILE || (base + TILE >= end && n > 0) {
                unsafe { topk::sort_desc_u64(ranks, KEEP + CAP, tid, BLOCK) };
                theta = unsafe { *ranks.add(KEEP as usize - 1) };
                let mut j = KEEP + tid;
                while j < KEEP + CAP { unsafe { *ranks.add(j as usize) = 0 }; j += BLOCK; }
                if tid == 0 { unsafe { *count = 0 }; }
                gpu::sync_threads();
            }
        }
        base += TILE;
    }
    if bitonic {
        unsafe { topk::ggml_argsort_desc::<false>(slots, row, p, tid, BLOCK) };
        let mut j = tid;
        while j < k_sel { unsafe { *sel.add(t as usize * k_sel as usize + j as usize) = *slots.add(j as usize) as i32 }; j += BLOCK; }
    } else {
        let mut j = tid;
        while j < k_sel {
            let r = unsafe { *ranks.add(j as usize) };
            if splits == 1 {
                unsafe { *sel.add(t as usize * k_sel as usize + j as usize) = topk::rank_index(r) as i32 };
            } else {
                unsafe { *cand.add(g as usize * k_sel as usize + j as usize) = r };
            }
            j += BLOCK;
        }
    }
} }

topk_radix! {
    /// `abi::topk_radix`: the exact top k of one row of scores, any p from k on, under `topk::rank`, for
    /// the decode plans' few rows, seeing only the pools the query at `pos` can. With fewer seen
    /// pools than picks the picks are pools 0..k — every seen one, then the unseen in index order (−inf
    /// ties) — and only their ranks are sorted. Otherwise the top k lie among the seen pools (finite
    /// against −inf), and the radix select runs over them alone: the k-th largest key found 8 bits at a
    /// time (a pass histograms the keys agreeing with the digits so far, `topk::hist_add`; the bin where
    /// the count from the top reaches the rank still wanted is the next digit), then every pool above it
    /// kept, and of those at it the lowest-indexed until k, each lane's ordinal counted from the waves
    /// before it. The k ranks are sorted and written: ggml's (rocPRIM's) selection bit for bit.
    (Args { scores: In(scores), pos: In(pos), p, k, sel: Out(sel) }) => {
    use abi::topk_radix::{BLOCK, HIST_OFF, KEEP, LDS_BYTES, RANKS_OFF, STATE_OFF, WAVES, WAVES_OFF};
    gpu::guard(BLOCK, LDS_BYTES);
    let lds = gpu_launch_sized_workgroup_mem::<u8>();
    let (hist, ranks, waves, state) = unsafe {
        (lds.add(HIST_OFF) as *mut u32, lds.add(RANKS_OFF) as *mut u64, lds.add(WAVES_OFF) as *mut u32, lds.add(STATE_OFF) as *mut u32)
    };
    let (tid, t) = (workitem_id_x(), workgroup_id_x() as usize);
    let wave = (tid / 32) as usize;
    let row = unsafe { scores.add(t * p as usize) };
    let n_vis = visible(unsafe { *pos.add(t) }, p);
    let mut j = tid;
    while j < KEEP { unsafe { *ranks.add(j as usize) = 0 }; j += BLOCK; }
    if n_vis < k {
        let mut j = tid;
        while j < k {
            let x = if j < n_vis { unsafe { *row.add(j as usize) } } else { f32::NEG_INFINITY };
            unsafe { *ranks.add(j as usize) = topk::rank(x, j) };
            j += BLOCK;
        }
    } else {
        let p = n_vis;
        // the k-th key, 8 bits a pass from the top; `remaining`: its rank among the keys sharing the digits so far
        let (mut prefix, mut mask, mut remaining) = (0u32, 0u32, k);
        for pass in 0..4u32 {
            let shift = 24 - 8 * pass;
            if tid < 256 { unsafe { *hist.add(tid as usize) = 0 }; }
            gpu::sync_threads();
            let mut base = 0;
            while base < p {
                let i = base + tid;
                let u = if i < p { topk::order_key(unsafe { *row.add(i as usize) }) } else { 0 };
                unsafe { topk::hist_add(hist, (u >> shift) & 0xFF, i < p && (u & mask) == prefix) };
                base += BLOCK;
            }
            gpu::sync_threads();
            if tid == 0 {
                let (mut acc, mut d) = (0u32, 255u32);
                loop {
                    let c = unsafe { *hist.add(d as usize) };
                    if acc + c >= remaining || d == 0 { break; }
                    acc += c;
                    d -= 1;
                }
                unsafe { *state = d; *state.add(1) = remaining - acc; }
            }
            gpu::sync_threads();
            let d = unsafe { *state };
            remaining = unsafe { *state.add(1) };
            prefix |= d << shift;
            mask |= 0xFF << shift;
            // all have read the state and the histogram before thread 0 rewrites one and the next pass clears the other
            gpu::sync_threads();
        }
        // collect: every pool above the k-th key, and the `remaining` lowest-indexed pools at it
        let kth = prefix;
        if tid == 0 { unsafe { *state.add(2) = 0 }; }
        gpu::sync_threads();
        let mut ties_before = 0u32;
        let mut base = 0;
        while base < p {
            let i = base + tid;
            let x = if i < p { unsafe { *row.add(i as usize) } } else { 0.0 };
            let u = topk::order_key(x);
            let above = i < p && u > kth;
            let tie = i < p && u == kth;
            let (below, n) = topk::wave_rank(tie);
            if tid % 32 == 0 { unsafe { *waves.add(wave) = n }; }
            gpu::sync_threads();
            let (mut before, mut total) = (0u32, 0u32);
            for w in 0..WAVES {
                let c = unsafe { *waves.add(w) };
                if w < wave { before += c; }
                total += c;
            }
            let take = above || (tie && ties_before + before + below < remaining);
            let slot = unsafe { topk::compact(take, state.add(2)) };
            if take { unsafe { *ranks.add(slot as usize) = topk::rank(x, i) }; }
            ties_before += total;
            gpu::sync_threads(); // the next tile rewrites the wave counts
            base += BLOCK;
        }
    }
    gpu::sync_threads();
    unsafe { topk::sort_desc_u64(ranks, KEEP, tid, BLOCK) };
    let mut j = tid;
    while j < k { unsafe { *sel.add(t * k as usize + j as usize) = topk::rank_index(*ranks.add(j as usize)) as i32 }; j += BLOCK; }
} }

/// `abi::exl3_linear` at K = 8, a kernel of its own per row count. A kernel's registers are fixed for all its rates, so
/// as an arm of `exl3_linear_k` this one would raise them for the lower rates too.
#[inline(always)]
fn exl3_linear8<const R: usize>(x: *const f32, trellis: *const u16, suh: *const f32, svh: *const f32, y: *mut f32,
                                part: *mut f32, counters: *mut u32, kts: u32, nts: u32, rows: u32) {
    use abi::exl3_linear::{lds_bytes, BLOCK};
    gpu::guard(BLOCK, lds_bytes(kts / gpu::dispatch().grid_size_y, R as u32));
    unsafe { exl3::linear::<8, R>(x, trellis, suh, svh, y, part, counters, kts, nts, rows) }
}

exl3_linear8_r1! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, rows }) => {
    exl3_linear8::<1>(x, trellis, suh, svh, y, part, counters, kts, nts, rows)
} }

exl3_linear8_r2! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, rows }) => {
    exl3_linear8::<2>(x, trellis, suh, svh, y, part, counters, kts, nts, rows)
} }

exl3_linear8_r3! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, rows }) => {
    exl3_linear8::<3>(x, trellis, suh, svh, y, part, counters, kts, nts, rows)
} }

exl3_linear8_r4! {
    (Args { x: In(x), trellis: In(trellis), suh: In(suh), svh: In(svh), y: Out(y), part: InOut(part),
            counters: InOut(counters), kts, nts, rows }) => {
    exl3_linear8::<4>(x, trellis, suh, svh, y, part, counters, kts, nts, rows)
} }

exl3_fold8! {
    /// `abi::exl3_fold` at K = 8. A kernel of its own, so that no rate can be passed that it does not have.
    (Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out::<F16>(w), kts, nts }) => {
    use abi::exl3_fold::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if kts % 8 != 0 || nts % 8 != 0 { core::intrinsics::abort(); }
    unsafe { exl3::fold2::<8, false>(trellis, suh, svh, w.cast::<f16>(), kts, nts) }
} }

exl3_fold8t! {
    /// `abi::exl3_fold_t` at K = 8, as `exl3_fold8`.
    (Args { trellis: In(trellis), suh: In(suh), svh: In(svh), w: Out::<F16>(w), kts, nts }) => {
    use abi::exl3_fold_t::{BLOCK, LDS_BYTES};
    gpu::guard(BLOCK, LDS_BYTES);
    if kts % 8 != 0 || nts % 8 != 0 { core::intrinsics::abort(); }
    unsafe { exl3::fold2::<8, true>(trellis, suh, svh, w.cast::<f16>(), kts, nts) }
} }
