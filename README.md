# inspiral

inspiral is an inference engine written in Rust for one class of hardware: AMD Strix Halo (Ryzen AI Max, the
`gfx1151` integrated GPU with unified memory). It tests one idea: an engine built for the exact hardware and the
exact model can run a large mixture-of-experts model faster than a general engine can.

## Status

Early. The CPU reference has five components: Gated DeltaNet, the sparse attention with its block indexer, the
gated residual, the n-gram embedding and the mixture-of-experts block. Together they give the logits of a small
random model. The tokenizer gives the ids of the model's reference tokenizer on every text tested. The loader
reads the headers and tensors of safetensors checkpoints. The reference reads a model in the published layout from
its directory, one layer at a time, and gives the logits of the chosen tokens; on a small random model in that
layout, they differ from those of transformers by at most 1e-5 of the largest logit. It has not run the published model yet. The GPU kernels of the
runtime are here (`kernels-rs`); the runtime itself follows (see the plan).

## Plan

The first model is **Qwen4-35B-A3B**. The work is done in this order:

1. A CPU reference implementation, one component at a time: Gated DeltaNet, the sparse attention with its block
   indexer, the gated residual, the n-gram embedding and the MoE router. Each component is checked against the
   outputs of Hugging Face transformers on small random configurations, so the tests need no weights. The
   reference is written from the model's published description and configuration; transformers is used as a test
   oracle only. The MTP layer waits until a reference implementation runs it.
2. The tokenizer.
3. A safetensors loader, and later a GGUF loader.
4. GPU kernels for the parts that are new in Qwen4, each with a standalone test against the CPU reference.
5. An EXL3 converter in Rust, with the CPU reference as its calibration front end.

The GPU runtime (the HIP executor, memory management, the recorder and the kernels it serves) was developed
separately, for GLM-5.3-Flash. Its kernels are in `kernels-rs`; the runtime crate moves into this repository when its
current refactoring is complete. Qwen4's Gated DeltaNet and MoE on the GPU wait for that move.

## Layout

| Path               | Contents                                                                        |
| ------------------ | ------------------------------------------------------------------------------- |
| `crates/loader`    | `inspiral-loader`: reads safetensors checkpoints (headers, tensors and rows)    |
| `crates/qwen4`     | `inspiral-qwen4`: the CPU reference for Qwen4                                   |
| `crates/tokenizer` | `inspiral-tokenizer`: the tokenizer of Qwen4                                    |
| `kernels-rs/gpu`   | `inspiral-kernels`: the runtime's GPU kernels for gfx1151, in Rust              |
| `kernels-rs/abi`   | `inspiral-kernel-abi`: the launch geometry that the kernels and launchers share |
| `oracle`           | Python scripts that write the test fixtures                                     |

## Building

A stable Rust toolchain, version 1.100 or later:

```sh
cargo test --workspace
```

The tests read files from `crates/*/tests/fixtures` and `crates/*/tests/data`, so they need no Python. The fixtures
come from Hugging Face transformers, at the version that `oracle/uv.lock` pins, and the data from the repository of
the model. To write them again, with [uv](https://docs.astral.sh/uv/):

```sh
cd oracle
uv run --locked moe.py
uv run --locked gated_delta_net.py
uv run --locked sparse_attention.py
uv run --locked gated_residual.py
uv run --locked ngram_embedding.py
uv run --locked model.py
uv run --locked sharded.py
uv run --locked tokenizer.py
uv run --locked checkpoint.py
```

On another CPU, the last bits of the results can differ from the committed files. `sharded.py` writes a small
model in the layout of the published checkpoint, in three shards, and reads it back with transformers to check the
layout. `tokenizer.py` downloads the
tokenizer of Qwen4-35B-A3B from Hugging Face at a fixed revision, and runs its Python code (`trust_remote_code`)
as the reference. `checkpoint.py` reads the configuration of the published checkpoint and the headers of its files
at the same revision, without the weights.

### The GPU kernels

`kernels-rs` is outside the workspace. The kernels build for `amdgcn-amd-amdhsa` with the nightly that
`kernels-rs/gpu/rust-toolchain.toml` pins; rustup installs it, with `rust-src` and `llvm-tools`:

```sh
cargo test --manifest-path kernels-rs/abi/Cargo.toml
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path kernels-rs/abi/Cargo.toml --no-deps
cd kernels-rs/gpu && cargo build --release
```

The last command writes the code object for gfx1151, `inspiral_kernels.elf`, into
`kernels-rs/gpu/target/amdgcn-amd-amdhsa/release`. The runtime's build script, which comes with the runtime crate,
builds it the same way, holds it to the rules the kernels keep (no static LDS, no scratch, no spills) and checks the
arguments of each kernel on the kernel list (`kernels-rs/abi`): their number, offsets, sizes and kinds.

## License

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), or
- the MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The vocabulary file of Qwen4-35B-A3B in `crates/tokenizer/tests/data/qwen4` and its configuration in
`crates/qwen4/tests/data/qwen4` come from the model's repository and are licensed under the Apache License,
Version 2.0, as its own licence file there states.

Parts of `kernels-rs` are derived from ggml, Piotr Wilkin's fork of llama.cpp, ExLlamaV3 and Kyojin, all under the
MIT license. `kernels-rs/ORIGINS.md` lists them file by file, and `kernels-rs/licenses` holds their notices.
