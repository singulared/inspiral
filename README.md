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
layout, they differ from those of transformers by at most 1e-5 of the largest logit. The EXL3 decoder, for the
codebook `mul1`, agrees with two decoders in PyTorch on tensors of random bits. The reference also reads the model
from an EXL3 pack of ExLlamaV3; on a small pack of random bits, the same bound holds.

The reference has run the text model of Qwen4-35B-A3B, without the MTP layer, from one such pack
(`turboderp/Qwen4-35B-A3B-exl3`, branch `4.17bpw_h5_ng8`). On the first 4,096 tokens of the WikiText-2 raw test set its
perplexity is 6.233; ExLlamaV3 1.7.4 gives 6.225 to 6.248 on the same tokens, in four runs with different precision and
kernel settings. These were runs by hand, not a test in this repository. The published BF16 weights have not been run.

The GPU kernels of the runtime are here (`kernels-rs`); the runtime itself follows (see the plan).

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
5. A reader for EXL3, the quantized format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3), so that the
   reference and then the runtime can run the packs that are published in it. A converter in Rust may follow.

The GPU runtime (the HIP executor, memory management, the recorder and the kernels it serves) was developed
separately, for GLM-5.3-Flash. Its kernels are in `kernels-rs`; the runtime crate moves into this repository when its
current refactoring is complete. Qwen4's Gated DeltaNet and MoE on the GPU wait for that move.

## Layout

| Path               | Contents                                                                          |
| ------------------ | --------------------------------------------------------------------------------- |
| `crates/exl3`      | `inspiral-exl3`: decodes EXL3 tensors with the codebook `mul1`                    |
| `crates/loader`    | `inspiral-loader`: reads safetensors checkpoints (headers, tensors and rows)      |
| `crates/mix`       | `inspiral-mix`: writes a pack in which some experts have more bits                |
| `crates/qwen4`     | `inspiral-qwen4`: the CPU reference for Qwen4                                     |
| `crates/replay`    | `inspiral-replay`: runs token sequences with experts of two precisions            |
| `crates/tokenizer` | `inspiral-tokenizer`: the tokenizer of Qwen4                                      |
| `kernels-rs/gpu`   | `inspiral-kernels`: the runtime's GPU kernels for gfx1151, in Rust                |
| `kernels-rs/abi`   | `inspiral-kernel-abi`: the launch geometry that the kernels and launchers share   |
| `kernels-rs/check` | `inspiral-kernel-check`: runs EXL3 kernels and compares them with the CPU         |
| `oracle`           | Python scripts that write the test fixtures                                       |

## Building

A stable Rust toolchain, version 1.100 or later:

```sh
cargo test --workspace
```

The tests read files from `crates/*/tests/fixtures` and `crates/*/tests/data`, so they need no Python. The fixtures
come from Hugging Face transformers, at the version that `oracle/uv.lock` pins. Those of `crates/exl3` come from
decoders of ExLlamaV3 and [Kyojin](https://github.com/Yamz-Labs/kyojin). The data come from the repositories of
the model and of a published EXL3 pack. To write them again, with [uv](https://docs.astral.sh/uv/):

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
uv run --locked exl3.py
uv run --locked pack.py
```

On another CPU, the last bits of the results can differ from the committed files. `sharded.py` writes a small
model in the layout of the published checkpoint, in three shards, and reads it back with transformers to check the
layout. `tokenizer.py` downloads the tokenizer of Qwen4-35B-A3B from Hugging Face at a fixed revision, and runs its
Python code (`trust_remote_code`) as the reference. `checkpoint.py` reads the configuration of the published
checkpoint and the headers of its files at the same revision, without the weights. It also reads the headers of a
published EXL3 pack. `exl3.py` and `pack.py` download two Python files, from ExLlamaV3 and Kyojin, at fixed commits,
check their hashes and run them.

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

`kernels-rs/check` launches the kernels that decode EXL3 linear layers and compares the results with a model of them on
the CPU, which decodes with `crates/exl3`. The folded weights must be equal bit for bit. It needs a gfx1151 GPU and the
HIP runtime of ROCm; its own tests need neither:

```sh
cargo test --manifest-path kernels-rs/check/Cargo.toml
cargo run --release --manifest-path kernels-rs/check/Cargo.toml -- \
    kernels-rs/gpu/target/amdgcn-amd-amdhsa/release/inspiral_kernels.elf
```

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
`crates/exl3` follows the source of ExLlamaV3, and `crates/exl3/licenses` holds its notice. The derived parts also
remain under the MIT license, so a copy of them must keep the notices.
