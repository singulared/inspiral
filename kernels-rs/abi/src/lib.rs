//! Launch geometry and argument layouts shared by inspiral's GPU kernels (`kernels-rs/gpu`) and
//! their host launchers (`crates/runtime/src/kernels.rs`). Both compile this one crate — the kernels for
//! amdgcn-amd-amdhsa, the host for x86-64 — so a block size or an LDS size cannot drift between
//! the kernel that assumes it and the launch that provides it. A Rust kernel's code object does not
//! record its LDS (its size is launch-sized), so this crate is where that contract lives.
//!
//! It also holds the kernel list: `for_each_kernel!` names every kernel a launch reaches with its fields and what the
//! kernel may do through each, and generates per entry `k::<entry>::{Args, K}`, `KernelId`, `NAMES`, `ENTRIES` and
//! `ABI_HASH` (list.rs, vocab.rs, kernels.rs). The gpu crate's listed kernels have their entries generated from it, and
//! the host builds each launch of a listed kernel from its entry's `Args` (`crates/runtime/src/kernels.rs`).
#![no_std]
#![cfg_attr(target_arch = "amdgpu", feature(f16))]

mod kernels;
#[cfg(test)]
mod layout;
mod list;
mod vocab;
// each kernel's geometry (its names, block and LDS sizes, launch arithmetic), in the list's families and `LEGACY`'s
// and in their order; every module is re-exported below by name, so its path stays `abi::<module>`
mod dsa;
mod elem;
mod exl3;
mod hc;
mod kda;
mod legacy;
mod lid;
mod moe;
mod ngram;
mod norm;
mod residual;
mod sparse;

pub use kernels::{k, KernelId, ABI_HASH, ENTRIES, NAMES, N_KERNELS};
pub use list::LEGACY;
pub use vocab::{abi_hash, Elem, Entry, Field, FieldInfo, In, InOut, Kernel, Kind, Maybe, MaybeOut, Out, ARGS_MAX, F16,
                FIELDS_MAX};

pub use dsa::{indexer_pool, sel_expand, sparse_attn, sparse_attn_fold, sparse_attn_part, sparse_attn_wmma};
pub use elem::{add_f32, copy, embed_q8, gather_rows, hc_mean, kda_gate, mmv, permute3, permute3_h, softmax_rows, swiglu,
               transpose};
pub use exl3::{exl3_dequant_t, exl3_fold, exl3_fold_t, exl3_linear, exl3_linear_ids, exl3_linear_shared, exl3_moe_gemm,
               exl3_rot, exl3_share};
pub use hc::{hc_mix, hc_post};
pub use kda::{gdn_gate, gdn_scan, kda_conv, kda_put, kda_scan, kda_win, KdaEntry};
pub use legacy::{exl3_dequant, exl3_gemv_spike, expf_probe, lds_echo, lds_probe, shadow_cmp, topk_argsort, topk_compact,
                 topk_rank_sort, vadd, vadd_mutant, wmma_probe};
pub use lid::{lid_scores, lid_select, lid_wmma, topk_radix, topk_select};
pub use moe::{moe_combine, moe_combine_gated, moe_router, softmax_router};
pub use ngram::ngram_embedding;
pub use norm::{l2_norm, layer_norm, rms_norm};
pub use residual::gated_residual;
pub use sparse::{block_scores, rms_norm_rope, rows_mean, sparse_attn_kv, sparse_attn_kv_fold, sparse_attn_kv_part};

/// Kernels compiled with LLVM's launch bound `"amdgpu-flat-work-group-size"="1,<block>"` (the runtime's build.rs adds
/// it to the IR and codegens through the toolchain's llc): Rust has no attribute for it, and without it LLVM plans
/// every kernel for 1024-thread blocks, which caps a lane at 192 VGPRs. A kernel here is launched only with blocks of
/// its size (its `gpu::guard` checks), and may use 256. An empty list selects rustc's own code generator.
pub const LAUNCH_BOUNDS: &[(&str, u32)] = &[];
