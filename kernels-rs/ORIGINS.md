# Where the kernels come from

The GPU kernels in `gpu/` and their launch geometry in `abi/` were written for this project in Rust. Several of them
port a kernel of another project or follow its design. All of those projects are under the MIT licence. Their notices
are in `licenses/`. Each file in `gpu/src` that holds a port, or follows another project's design closely, names its
sources in its first line, and so does `abi/src/exl3.rs`. The other files in `abi/src` take only launch parameters,
such as block and tile sizes, from their sources. This list gives the detail, file by file.

The code in this directory is licensed like the rest of the repository, under MIT OR Apache-2.0. The parts derived
from the projects below also remain under their MIT licences: a copy of them must keep the notices in `licenses/`,
and so must a binary that embeds the code object, as the runtime does.

## Sources

| Name | Project | Licence |
|---|---|---|
| ggml | ggml, in llama.cpp (`github.com/ggml-org/llama.cpp`) | MIT, `licenses/ggml.txt` |
| Piotr Wilkin | Piotr Wilkin's fork of llama.cpp (`github.com/pwilkin/llama.cpp`), branch `strix-halo`, commit `964c6f2f0`, "ggml-cuda: tiled gated delta-net for large prefill batches", which is not in upstream ggml | MIT, the same licence file as ggml's |
| ExLlamaV3 | ExLlamaV3 by turboderp (`github.com/turboderp-org/exllamav3`) and Kyojin, its AMD port by Yamz-Labs (`github.com/Yamz-Labs/kyojin`) | MIT, `licenses/exllamav3.txt`; Kyojin's additions are under the same licence |

Two kernels port HIP operations that this project first wrote itself, in its fork of ggml: the sparse attention and
the packed row of the mHC mix. They need no notice beyond this repository's.

This project used [llama.cpp at `3057bb66c`](https://github.com/ggml-org/llama.cpp/tree/3057bb66c/ggml/src/ggml-cuda)
(12 September 2026) with changes of its own,
among them the sparse attention and the mHC mix it wrote and its ports of Piotr Wilkin's tiled gated delta-net and DPP
reductions. Where the code's comments say "ggml", they mean ggml as that fork has it, and their file names, symbols and
line numbers are the fork's. Upstream has moved some of them since: `gated_delta_net_cuda`, for example, has a fourth
template parameter now.

A file name below without a directory is in `ggml/src/ggml-cuda/` for ggml and Piotr Wilkin's fork, and in
`exllamav3/exllamav3_ext/quant/` for ExLlamaV3.

## Kinds of origin

- **Port:** the Rust follows the source kernel's code: the same structure, loop nest, order of reduction and constants.
- **Design:** the Rust follows the source's tiling, data or LDS layout, launch geometry or pipeline; the code is new.
- **Comparison:** the Rust reproduces the source's behaviour (an operation's output, an order, a number format) so that
  results can be compared bit for bit. No code or structure is taken.
- **Original:** written here.

## `gpu/src`

| File | Origin | Source |
|---|---|---|
| `exl3.rs` | port and design | ExLlamaV3. `codes` ports `mul1_pair` (`exl3_dec.cu`), its inline assembly nearly word for word. `MUL1`, `K_INV`, `K_BIAS` and `mul1` are the codebook's constants (`codebook.cuh`; `exllamav3/modules/quant/exl3_lib/quantize.py`). `state`, `window`, `place` and `position` read the format as `exl3_dec.cu` does. `pair`, `step`, `tile`, `step_r` and `tile_r` port `pair_dot` (`exl3_dec.cu`). `h4` and `h32` port `fwht128` (`exl3_dec.cu`): `h4` its first stage, `h32` its exchange across lanes, as `shuffle_had_fx32` (`hadamard_inner.cuh`) does it. `fold2` follows `reconstruct_had_tile` (`reconstruct.cu`) closely. `gemv_spike` and `linear` follow `gemv_kernel` (`exl3_dec.cu`). `linear_shared` is `linear` with the idea of Kyojin's `moe_gu_kernel_r` (`exl3_dec.cu`), which decodes an expert once for the rows that use it, and `share` follows the design of `moe_union_build_kernel` there: the different experts in the order of their first slots, each with the list of its slots, and the rest of the places marked empty. `moe_route`, `moe_gather`, `moe_act`, `moe_gemm` and `moe_gemm2` follow `mpw_metadata_kernel`, `mpw_gather_had_kernel`, `mpw_act_kernel`, `mpw_gemm_kernel` and `mpw2_gemm_kernel` (`exl3_moe_prefill.cu`). `moe_act`'s clamp is ggml's `swiglu_clamp` (comparison). |
| `gpu.rs` | port, comparison and original | Piotr Wilkin: the DPP warp reductions (`gdn_permlanex16_swap`, `gdn_dpp_row_xmask`, `gdn_warp_reduce_sum32` in `gated_delta_net.cu`), which this project's fork also uses for ggml's `warp_reduce_sum` and `warp_reduce_max` (`common.cuh`); upstream's `__shfl_xor` loop pairs the same lanes. ggml: `block_reduce_sum` follows `block_reduce` (`common.cuh`), and `sigmoid` is `op_sigmoid` (`unary.cu`). `rsqrtf`, `expf` and `expf_fast` reproduce the code that hipcc and clang generate (comparison). `softplus` and `sincosf` are original. |
| `kda.rs` | port and original | ggml: `scan` follows `gated_delta_net_cuda` (`gated_delta_net.cu`) line for line. Piotr Wilkin: `scan_tiled` follows `gated_delta_net_tiled_cuda`, with this project's KDA variant. `gdn_gate` is original. |
| `lid.rs` | port and design | ggml: `scores8` ports `lightning_indexer_kernel_vec` (`lightning-indexer.cu`). ExLlamaV3: `wmma_plane` follows Kyojin's `_dsa_indexer_kernel` (`exllamav3/modules/attention_fn/dsa_triton.py`) with its operands swapped; Qwen4's `block_scores` is the same kernel with fewer heads. |
| `mmv.rs` | port | ggml: `mul_mat_vec_f` (`mmvf.cu`). |
| `moe.rs` | port, design and comparison | ggml: `route` ports `topk_moe_cuda` (`topk-moe.cu`), and `route_softmax` has its rounds, one winner each; the order of its keys and its softmax are our own. `combine` reproduces ggml's chain of operations, and `combine_gated` follows `combine`. |
| `norm.rs` | port | ggml: `rms_norm_f32`, `l2_norm_f32` and `norm_f32` (`norm.cu`), `unary_gated_op_kernel` (`unary.cu`). `l2_norm_add_eps` is the loop of `l2_norm_f32` with the epsilon added to the sum, as Gated DeltaNet has it. |
| `topk.rs` | port and comparison | ggml: the bitonic sort ports `k_argsort_f32_i32` (`argsort.cu`). `order_key` and `rank` reproduce the order of rocPRIM's radix sort (comparison). `compact` and `hist_add` are original. |
| `elem.rs` | port and comparison, kernel by kernel | ggml: `unary.cu` (`swiglu_clamp`), `getrows.cu` (`k_get_rows`, Q8_0), `dsv4-hc.cu` (`dsv4_hc_post_f32`), `ssm-conv.cu` (`ssm_conv_f32`, then silu), `softmax.cu` (`soft_max_f32`), `cpy.cu`, `set-rows.cu` (`k_set_rows`), `scale.cu` and `convert.cu`. `kda_gate`, `add`, `hc_mean`, `indexer_pool` and `sel_expand` reproduce chains of ggml operations (comparison). `transpose`, `permute3` and `widen_h` are original. |
| `sparse_attn.rs` | port of this project's own operation | The sparse attention that this project first wrote as a HIP operation in its fork of ggml. Its reductions are `gpu.rs`'s. |
| `sparse_split.rs` | design | ExLlamaV3: Kyojin's attention for a few tokens (`_dsa_attn_split_fast_kernel` and `_dsa_attn_combine_kernel`, `exllamav3/modules/attention_fn/dsa_triton.py`) splits a token's cells over several blocks, keeps a largest score, a mass and sums for each, puts them together in a second launch, and looks up a tile's rows while it works on the tile before. That the rows themselves are loaded then, and the layout of the LDS, are our own; the arithmetic is that of this project's `sparse_attn_wmma`. |
| `hc.rs` | design, comparison and original | ExLlamaV3: the design of Kyojin's mHC kernel (`exllamav3/exllamav3_ext/hc_mix.cu`): the Sinkhorn on 16 lanes of one wave, one lane per element of the comb, and partial sums before a finish. ggml: the arithmetic of the comb follows `dsv4_hc_comb_f32` (`dsv4-hc.cu`) in order (comparison), and the packed row is that of this project's own mix operation. The mix on the tensor cores is original. |
| `residual.rs` | original | |
| `ngram.rs` | original | |
| `sparse.rs` | original and design | ExLlamaV3: `part` and `fold` have the design of `sparse_split.rs`'s: a token's cells split over several blocks, and a largest score, a mass and sums for each put together in a second launch. `part`'s arithmetic is that of `attention`, which is original, as are the other kernels; `fold`'s is that of `sparse_split.rs`'s. |
| `wmma.rs` | original | The `v_wmma` lane layout is AMD's, from its ISA documentation. |
| `lib.rs` | original and port | The entry points; most bodies call their module's kernel. ggml: `lid_scores_v`, the body of `lid_scores`, follows the block of `lightning_indexer_kernel_vec` (`lightning-indexer.cu`): 8 waves of 8 keys, Q and w staged in LDS, each wave's scores written back together with the mask. |

## `abi/src`

| File | Origin | Source |
|---|---|---|
| `lib.rs`, `kernels.rs`, `list.rs`, `vocab.rs`, `layout.rs` | original | The kernel list, its argument layouts and its hash. |
| `exl3.rs` | design | ExLlamaV3: the EXL3 tile and trellis format, the fold's geometry (`reconstruct_had_tile`), and `NAME2`'s tile sizes and unpadded swizzled LDS (`mpw2`, `exl3_moe_prefill.cu`). Kyojin: a table of the different experts for a decode kernel (`exl3_dec.cu`). |
| `kda.rs` | design | ggml and Piotr Wilkin: `gdn_scan`'s tile parameters are the tiled kernel's; `kda_conv` is `ssm_conv` then silu. `KdaEntry`, `kda_win`, `kda_put` and `gdn_gate` are original. |
| `lid.rs` | design and comparison | ggml: the block shape of `lightning_indexer_kernel_vec`, and the bitonic sort of `argsort.cu` up to 1,024 keys. Above that, the order of rocPRIM's radix sort (comparison). |
| `moe.rs` | design and comparison | ggml: the experts-per-thread layout of `topk_moe_cuda`, which both routers have; `moe_combine` reproduces ggml's chain. |
| `norm.rs` | design | ggml: the block sizes of `norm.cu`. |
| `elem.rs` | design and comparison | ggml: the launch shapes of the kernels that `gpu/src/elem.rs` ports. |
| `dsa.rs` | comparison and design | ggml: `sel_expand` and `indexer_pool` describe chains of ggml operations. ExLlamaV3: the two launches of `sparse_attn_part` and `sparse_attn_fold` are Kyojin's design (`dsa_triton.py`). The LDS offsets of `sparse_attn` follow this project's own operation; `sparse_attn_wmma` is original. |
| `hc.rs` | comparison | ggml: the semantics of `dsv4_hc_post_f32`, and the packed row of this project's own mix operation. |
| `residual.rs` | original | |
| `ngram.rs` | original | |
| `sparse.rs` | original and design | ExLlamaV3: the two launches of `sparse_attn_kv_part` and `sparse_attn_kv_fold` are Kyojin's design, as those of `dsa.rs`. The others are original. |
| `legacy.rs` | design and comparison | ggml: the bitonic network of `argsort.cu`; rocPRIM's order; the EXL3 format. |

## `check/src`

All of it is original. `model.rs` computes what the kernels of `gpu/src/exl3.rs` compute, in the same order and with the
same roundings (comparison), and decodes with `crates/exl3`, which has its own notice.

The build files (`gpu/Cargo.toml`, `gpu/.cargo/config.toml`, `gpu/rust-toolchain.toml`, `abi/Cargo.toml`,
`check/Cargo.toml`, `check/rustfmt.toml`) are
original.

## Followed, but not a source of code

These are reproduced in behaviour or read as documentation, and no code is taken from them: the order of rocPRIM's
radix sort (AMD), the layout of the HSA kernel dispatch packet, the code that clang and hipcc generate for `expf` and
`rsqrtf`, and AMD's ISA documentation.
