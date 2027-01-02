# inspiral

inspiral is an inference engine written in Rust for one class of hardware: AMD Strix Halo (Ryzen AI Max, the
`gfx1151` integrated GPU with unified memory). It tests one idea: an engine built for the exact hardware and the
exact model can run a large mixture-of-experts model faster than a general engine can.

## Status

Early. The CPU reference has five components: Gated DeltaNet, the sparse attention with its block indexer, the
gated residual, the n-gram embedding and the mixture-of-experts block. Together they give the logits of a small
random model. The tokenizers of Qwen4 and GLM-5.3-Flash give the ids of their references on every text tested, but
nothing in this repository runs GLM yet. The loader reads the headers and tensors of safetensors checkpoints. The
reference reads a model in the published layout from
its directory, one layer at a time, and gives the logits of the chosen tokens; on a small random model in that
layout, they differ from those of transformers by at most 1e-5 of the largest logit. The EXL3 decoder, for the
codebook `mul1`, agrees with two decoders in PyTorch on tensors of random bits. The reference also reads the model
from an EXL3 pack of ExLlamaV3; on a small pack of random bits, the same bound holds.

The reference has run the text model of **Qwen4-35B-A3B** from a published EXL3 pack, without the MTP layer.
The published BF16 weights have not been run. The [development history](docs/history.md) covers the comparison
with ExLlamaV3, experiments with expert precision and the migration from ggml.

`inspiral-qwen4-gpu` runs the same pack on the GPU: it goes on with a text or answers a question. On the first 4,096
tokens of the WikiText-2 raw test set, it gave **6.25 perplexity** and the CPU reference 6.23. On a Radeon 8060S it
took 1.8 s for a prompt of 2,048 tokens, about as long as ExLlamaV3 1.7.4, and then wrote 37 to 38 tokens a second.
ExLlamaV3 wrote 47 with the same pack. So the idea above is not shown yet. The
[development history](docs/history.md) has the details and says where the time goes.

## Plan

The runtime and kernels first ran GLM-5.3-Flash in a separate engine. The kernels of Qwen4's operations are here too,
each checked against the CPU reference. `crates/qwen4-gpu` puts them together: it loads the weights of an EXL3 pack to
the GPU and runs the model over a text, the prompt in chunks and then one token at a time.

The CPU reference follows the published model description and configuration. Hugging Face transformers is used
only as a test oracle: it supplies outputs for small random models. The MTP layer waits for a reference
implementation that runs it. A GGUF loader and a Rust converter for EXL3, the quantized format of
[ExLlamaV3](https://github.com/turboderp-org/exllamav3), may follow.

## Layout

| Path               | Contents                                                                          |
| ------------------ | --------------------------------------------------------------------------------- |
| `crates/exl3`      | `inspiral-exl3`: decodes EXL3 tensors with the codebook `mul1`                    |
| `crates/loader`    | `inspiral-loader`: reads safetensors checkpoints (headers, tensors and rows)      |
| `crates/mix`       | `inspiral-mix`: writes a pack in which some experts have more bits                |
| `crates/qwen4`     | `inspiral-qwen4`: the CPU reference for Qwen4                                     |
| `crates/qwen4-gpu` | `inspiral-qwen4-gpu`: Qwen4 on the GPU, and the program that runs it              |
| `crates/replay`    | `inspiral-replay`: runs token sequences with experts of two precisions            |
| `crates/runtime`   | `inspiral-runtime`: the GPU runtime: recorder, plans, executor, memory, libraries |
| `crates/tokenizer` | `inspiral-tokenizer`: the tokenizers of Qwen4 and GLM-5.3-Flash                   |
| `kernels-rs/gpu`   | `inspiral-kernels`: the runtime's GPU kernels for gfx1151, in Rust                |
| `kernels-rs/abi`   | `inspiral-kernel-abi`: the launch geometry that the kernels and launchers share   |
| `kernels-rs/check` | `inspiral-kernel-check`: runs some of the kernels and compares them with the CPU  |
| `oracle`           | Python scripts that write the test fixtures                                       |

### Local experiments

Keep inputs, replay outputs and diagnostic dumps outside the repository or under the ignored `runs/` directory
at its root. Replay files include the input token IDs, which can be decoded back into text. Runtime dumps include
caller-supplied labels and tensor names. Use synthetic inputs for test fixtures and record aggregate results in
[the development history](docs/history.md).

`inspiral-mix` copies extra files from the input pack and creates an absolute symlink to the n-gram table.
Before sharing a pack, check the copied files and replace the link with a copy of the table to keep local paths
out of the archive.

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
uv run --locked tokenizer_glm.py
uv run --locked checkpoint.py
uv run --locked exl3.py
uv run --locked pack.py
```

On another CPU, the last bits of the results can differ from the committed files. `sharded.py` writes a small
model in the layout of the published checkpoint, in three shards, and reads it back with transformers to check the
layout. `tokenizer.py` downloads the tokenizer of Qwen4-35B-A3B from Hugging Face at a fixed revision, and runs its
Python code (`trust_remote_code`) as the reference. `tokenizer_glm.py` downloads the `tokenizer.json` of
GLM-5.3-Flash at a fixed revision, and Hugging Face tokenizers is the reference. `checkpoint.py`
reads the configuration of the published
checkpoint and the headers of its files at the same revision, without the weights. It also reads the headers of a
published EXL3 pack. `exl3.py` and `pack.py` download two Python files, from ExLlamaV3 and Kyojin, at fixed commits,
check their hashes and run them.

### The GPU kernels

`kernels-rs` is outside the workspace. The kernels build for `amdgcn-amd-amdhsa` with the nightly that
`kernels-rs/gpu/rust-toolchain.toml` pins; rustup installs it, with `rust-src` and `llvm-tools`:

```sh
cargo test --manifest-path kernels-rs/abi/Cargo.toml
RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path kernels-rs/abi/Cargo.toml --no-deps
(cd kernels-rs/gpu && cargo build --release)
```

The last command writes the code object for gfx1151, `inspiral_kernels.elf`, into
`kernels-rs/gpu/target/amdgcn-amd-amdhsa/release`. The runtime's build script (`crates/runtime/build.rs`) builds it
the same way, holds it to the rules the kernels keep (no static LDS, no scratch, no spills) and checks the
arguments of each kernel on the kernel list (`kernels-rs/abi`): their number, offsets, sizes and kinds.

`kernels-rs/check` launches the kernels that decode EXL3 linear layers and compares the results with a model of them on
the CPU, which decodes with `crates/exl3`. The folded weights must be equal bit for bit. It also runs five parts
of Qwen4 with random weights and compares them with `crates/qwen4`: a Gated DeltaNet layer, first over many rows at once
and then over one to three at a time; the gated residual, over three blocks and the last mixer; the n-gram embedding,
whose results must have the same bits for a whole text, for chunks of it and for a few tokens at a time; the sparse
attention with its block indexer, also with blocks whose scores are equal; and the mixture of experts, whose router is
also held to the order of every kind of float. The two sparse attentions that split the cells of each token over
several workgroups, Qwen4's and GLM's, are held to their formulas, and a token alone must have the same bits as among
others. The program needs a gfx1151 GPU and the HIP runtime of ROCm; its own tests need neither:

```sh
cargo test --manifest-path kernels-rs/check/Cargo.toml
cargo run --release --manifest-path kernels-rs/check/Cargo.toml -- \
    kernels-rs/gpu/target/amdgcn-amd-amdhsa/release/inspiral_kernels.elf
```

### The runtime

`crates/runtime` is outside the workspace too, because it embeds the GPU kernels. Its build needs the pinned nightly
above, a C++ compiler and the headers of HIP and hipBLASLt (on Debian, `libhipblaslt-dev` and `libhipblas-common-dev`).
It looks for them in `/opt/rocm/include` and `/usr/include`; `INSPIRAL_ROCM_INCLUDE` names another directory. The tests
need no GPU, and `HIP_VISIBLE_DEVICES=-1` keeps them off one:

```sh
HIP_VISIBLE_DEVICES=-1 cargo test --manifest-path crates/runtime/Cargo.toml
```

The crate links to no ROCm library. A GPU backend uses the HIP library that the process has already loaded. If there is
none, it opens hipBLASLt and uses the HIP library that comes with it, so that HIP fits ROCm's BLAS libraries. Without
hipBLASLt it tries rocBLAS, then HIP alone, which is enough for the kernels. It looks where the dynamic linker looks,
then in `/opt/rocm/lib`; a program can name another directory with `hip::open`. The BLAS libraries are opened from HIP's
directory when they are needed. This test shows which libraries a system gives, without using a GPU:

```sh
cargo test --manifest-path crates/runtime/Cargo.toml open_finds_the_installed_rocm -- --ignored --nocapture
```

`crates/qwen4-gpu` builds on the runtime, so it is outside the workspace for the same reason and needs the same. Its
tests write a small EXL3 pack and read each tensor back from a backend in host memory. They also record the
whole model at its published sizes, without a GPU. The plans of the three kinds of layer and of what is before and after
all layers are held to the files in `goldens`, for a chunk of 64 tokens and for steps of one and of eight:

```sh
cargo fmt --manifest-path crates/qwen4-gpu/Cargo.toml --check
cargo clippy --manifest-path crates/qwen4-gpu/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path crates/qwen4-gpu/Cargo.toml
```

## Running Qwen4 on the GPU

The program needs a gfx1151 GPU with about 19 GiB of memory for it, ROCm with HIP and hipBLASLt (ROCm 10 was used
here), and the directory of an EXL3 pack of Qwen4-35B-A3B. The results above are for
`turboderp/Qwen4-35B-A3B-exl3`, branch `4.17bpw_h5_ng8`.

```sh
cargo build --release --manifest-path crates/qwen4-gpu/Cargo.toml
cd crates/qwen4-gpu/target/release
echo "Why is the sky blue?" | ./inspiral-qwen4-gpu write PACK --chat
./inspiral-qwen4-gpu time PACK TEXT
./inspiral-qwen4-gpu compare PACK TEXT
```

`write` writes the text that follows the prompt, and with `--chat` the answer to a question, after the model's thoughts.
It always takes the likeliest token, and stops after 1,024 tokens. The thoughts count too, and those about a hard
question can be longer, so give it more tokens, such as `--tokens 16000`.

`time` measures a prompt and the tokens after it, and `compare` holds the GPU to the CPU reference, both on the first
tokens of the file `TEXT`. For 4,096 tokens `compare` takes about two minutes, most of them on the CPU, and 6 GiB of
host memory.

The first start measures which products of hipBLASLt are the fastest on the machine and keeps the choices in
`inspiral/hipblaslt.tsv` in the user's cache directory. With the same choices, a prompt gave the same text twice. Other
choices round differently, so it can give another text on another machine or with another version of ROCm.

## License

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), or
- the MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

The vocabulary file of Qwen4-35B-A3B in `crates/tokenizer/tests/data/qwen4` and its configuration in
`crates/qwen4/tests/data/qwen4` come from the model's repository and are licensed under the Apache License,
Version 2.0, as its own licence file there states. The vocabulary of GLM-5.3-Flash in
`crates/tokenizer/tests/data/glm` is made from the `tokenizer.json` of the model's repository, which is under the
MIT license; the notice is beside it.

Parts of `kernels-rs` are derived from ggml, Piotr Wilkin's fork of llama.cpp, ExLlamaV3 and Kyojin, all under the
MIT license. `kernels-rs/ORIGINS.md` lists them file by file, and `kernels-rs/licenses` holds their notices.
Parts of `crates/runtime` follow ggml and Kyojin; `crates/runtime/ORIGINS.md` lists them, and `crates/runtime/licenses`
holds the notices. `crates/exl3` follows the source of ExLlamaV3, and `crates/exl3/licenses` holds its notice. The
derived parts also remain under the MIT license, so a copy of them must keep the notices.
