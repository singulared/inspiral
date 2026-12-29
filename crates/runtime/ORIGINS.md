# Where the runtime comes from

The code of this crate was written for this project. Some of it follows another project closely enough to be named here.
Both projects are under the MIT licence. Their notices are in [licenses](licenses/). The embedded GPU kernels have a
[source list](../../kernels-rs/ORIGINS.md) of their own. A binary that embeds them must keep those notices too.

The code is licensed like the rest of the repository, under MIT OR Apache-2.0. The parts that follow the projects below
also remain under their MIT licences: a copy of them must keep the notices in `licenses/`.

## Sources

| Name | Project | Licence |
|---|---|---|
| ggml | ggml, in llama.cpp (`github.com/ggml-org/llama.cpp`) | MIT, `licenses/ggml.txt` |
| Kyojin | Kyojin, the AMD port of ExLlamaV3 by Yamz-Labs (`github.com/Yamz-Labs/kyojin`) | MIT, `licenses/exllamav3.txt` |

The ggml reference was based on [llama.cpp at `3057bb66c`](https://github.com/ggml-org/llama.cpp/tree/3057bb66c/ggml/src)
(12 September 2026). Search by function name in that tree. Local changes shifted the line numbers quoted in
comments by up to 160 lines. The original engine also added `ggml_ext`, a constructor that wrapped a kernel
launch in a graph node. Its counterpart here is [`Rec::node`](src/rec.rs).

## Files

| File | Origin | Source |
|---|---|---|
| `src/rec.rs` | port | ggml: the size and view arithmetic of `Desc` follows `ggml.c` function by function (`ggml_nbytes`, `ggml_row_size`, `ggml_new_tensor_impl`, the views, `ggml_reshape_*`, `ggml_permute`, the contiguity tests), and `alloc_size` follows the padding of its HIP buffer type (`ggml-cuda.cu`). `Name` cuts a name as `ggml_set_name` and `ggml_format_name` do. The order in which a recording is finished is that of `ggml_build_forward_expand`. |
| `src/kernels.rs` | port and design | ggml: `mmv_block` follows the choice of the block size in `launch_mul_mat_vec_f_cuda` (`mmvf.cu`). Kyojin (`exllamav3_ext/exl3_moe_prefill.cu`): the sequence of launches of the grouped expert GEMM. |
| `src/mem.rs` | design | ggml: `pack` places the tensors of one owner as `ggml_backend_alloc_ctx_tensors` and `ggml_tallocr_alloc` do (`ggml-alloc.c`). |
| `src/hipblas.rs` | comparison | ggml: the calls of `ggml_cuda_mul_mat_cublas_impl` (`ggml-cuda.cu`), so that a product has the same bits. |
| `src/rocblas.rs`, `src/ops/blas.rs` | design | Kyojin (`exllamav3_ext/hgemm.cu`): a rocBLAS solution chosen for each shape by timing, in two rounds, kept only if it is 3 % faster than the default; and the layout of the weight in the product without a transpose. `src/blaslt.rs` also chooses its algorithm by timing in two rounds. |
| all other files | original | |

"Port", "design", "comparison" and "original" have the meaning that `kernels-rs/ORIGINS.md` gives them.
