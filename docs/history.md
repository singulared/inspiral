# Development history

*July 2026 – January 2027. For current capabilities and build instructions, see the [README](../README.md).*

inspiral began with a question about decoding on AMD Strix Halo (`gfx1151`). How many weight bytes must the GPU
read for each token the model accepts? This led to two lines of work. The first was a Rust engine for
GLM-5.3-Flash that gradually replaced ggml. The second was a CPU reference for Qwen4-35B-A3B that made it
possible to measure what happens when different experts use different numbers of bits.

The [runtime](../crates/runtime/) and [kernels](../kernels-rs/) came from the first engine. Its model graph and
server stayed separate. The performance figures below describe particular development runs. The repository
contains small, repeatable tests for many of the underlying operations. It does not include the original
serving workloads or raw experiment logs.

## From measurement to a standalone runtime

| When in 2026 | Change | What it established |
|---|---|---|
| July–August | Measured memory bandwidth and modelled decoding cost. | Weight traffic per accepted token was a useful way to compare decoding strategies. |
| September | Built the model graph, caches, speculative decoder and server in Rust, initially using ggml from a fork of llama.cpp. | The engine could change its prefill and scheduling independently of the underlying operations. |
| 25–29 September | Vendored ggml and added a way to run a Rust kernel as a node in its graph. | Each replacement could run beside the original operation and use it as a reference. |
| 12–15 October | Saved reference outputs and replaced the graph's operations with Rust GPU kernels. | Two deliberate changes in arithmetic were tested separately. Their perplexity differences fell within the observed variation. |
| 15–16 October | Took over execution on a HIP stream, then tensor placement and allocation for plans. | ggml still built the graphs. The new executor could run them independently. |
| 16 October–15 November | Recorded launches and plans, built a recorder, and removed the ggml graph path on 6 November. | The recorder could determine execution order, tensor lifetimes, layout and memory bindings. |
| 15 November–15 December | Moved device allocations, persistent tensors, copy operations and device startup into the runtime. Extracted `inspiral-runtime`. | The model could depend on the runtime without the runtime depending on the model. |
| December | Moved the kernels, shared ABI and runtime into this repository. Moved launch preparation to the point where a recording becomes a plan. | A run reuses prepared kernel calls and BLAS operations. Binding a plan patches the addresses in those calls. |

### Replacing the graph builder

The hardest part of replacing ggml was keeping the old implementation available long enough to check the new
one. For a time each recording had a *twin*, a ggml graph built from the same operations. The two paths compared
tensor descriptors, traversal order, lifetimes, offsets and the sequence of launches, called the *tape*.
Decode and verification plans moved first, then prefill chunks, rollbacks and restores. A rollback can read a
previous plan's buffers, so the recorder also had to track which plan last ran and where its data lived.

Before removing the twin, the project saved the answers for 4,000 generated graphs and a set of model plans.
The [graph tests](../crates/runtime/src/plan.rs) still check the generated cases against
[their digests](../crates/runtime/goldens/dags.tsv). The [operation tests](../crates/runtime/src/ops.rs)
check [launch descriptions](../crates/runtime/goldens/steps.tsv) using synthetic addresses. Both checks run
without a GPU.

### Sizing the runtime's tables

The allocation checks needed room for different workloads. One GLM configuration used 61 entries in the table of
live persistent owners and a benchmark used up to 117. The effects audit counted 2,770 persistent source slots for
decode, 2,702 for four-row verification, 2,250 for a 2,048-row prefill chunk and 68 for rollback. These counts
helped set the capacity for live owners (`OWNERS`) and for each effects audit list (`HELD`). They describe the
sampled plans only.

## How the migration was checked

From mid-October, **a change that claimed to preserve behaviour had to reproduce the previous build's results
bit for bit**. An intentional change in arithmetic was measured on its own before replacing any reference.
Each change selected the checks relevant to it.

| Check | Evidence collected during development |
|---|---|
| Build and interfaces | Tests, lints, generated kernel arguments, code object and compiled host code. |
| Plans and launches | Ordered records of launches, arguments and memory layouts. Addresses were represented by buffer names and offsets so that different runs could be compared. |
| Numerical results | Perplexity digests with and without poisoning unused memory, operation outputs and tests that deliberately changed one operation. |
| Buffer lifetime | Moved the arena by 1 MiB between runs and forced a stale binding to check that the test detected it. |
| Declared reads and writes | Checked for reads before writes and unordered overlapping accesses. On the GPU, hashed buffers that each launch promised to leave unchanged. |
| Allocation | Counted large host allocations, allocations during decode and device allocations after warm-up. Compared device counts with the HIP log. |
| Performance | Alternated old and new builds in A–B–B–A order and recorded clock and power settings. |

For sparse attention and the gated delta scan, the Rust kernels had to reproduce recorded HIP outputs bit
for bit. Inspecting the compiled HIP instructions showed which products and sums fused into one instruction.
The Rust code makes those operations explicit. The sparse attention checks also used builds that disabled
fusion at individual sites.

Development used AI coding tools. One review checked correctness and introduced deliberate faults to see
which tests caught them. A separate review traced the reported figures back to measurements.

## Measurements that shaped the implementation

The comparisons below came from the original engine on `gfx1151`. They explain choices in the code and give
a starting point for future measurements. They are specific to the shapes, compiler and libraries in those runs.

| Experiment | Observation | Decision |
|---|---|---|
| Rebuild a graph for each token | In one 504 ms step, graph capture took 395 ms. Rebuilding changed the source addresses needed for replay. | Keep the recording and allocation alive across steps. |
| Place roughly 3,400 tensors in a decode plan | Maintaining an ordered list of placements took about 5 ms, compared with 14 ms when sorting again for each tensor. | Keep the list ordered and use tensor index to break ties. |
| Generate kernel entry points from the ABI list | Even with forced inlining, wrapping bodies in functions changed the compiled code of 35 of the 93 kernels in the object at that time. Expanding the bodies as blocks preserved every kernel. | Expand a block at the entry point. |
| Give kernels more registers through launch bounds | Compiling through LLVM's `llc` gave no general speedup. The tested uses of extra registers in the grouped expert product were slower. | Leave the launch-bound list empty by default. |
| Gather cells for sparse attention | Serializing each load with its store into shared memory cost 5–25% in the cases measured. | Issue loads for eight cells before storing the results. |
| Prefetch for the EXL3 grouped expert product | Loading two steps ahead increased one call from 18 to 21 ms. | Hold one step ahead in registers. |
| Tune dense matrix multiplication | In the sampled large FP16 products, timing rocBLAS solutions by shape improved speed by 20–35% over its default. FP32 accumulation took 2–5 times as long. | Keep FP16 accumulation, as in ggml, and select a rocBLAS solution for each shape. |
| Tune hipBLASLt after dequantization | Timing with fully warm or cold weights picked slower algorithms for the actual graph. | Rebuild the weight immediately before timing each candidate. |

### Checks that initially misled us

- **Matching tokens hid a bad restore.** Skipping a restore left the recurrent state wrong even when the next
  tokens matched. Hashing unused cache slots caused false alarms. Comparing just the live state and forcing
  rejections at specific positions exposed partial restores reliably.
- **Batch width changed rounding.** Changing the width altered partial sums and kernel selection. Using a fixed
  split per weight shape restored agreement for two and three rows. Four or more rows also required a change
  to the half-precision matrix-vector implementation.
- **Code placement looked like a regression.** Moving 4,443 lines between files appeared to slow one host
  benchmark by 5.57%. Adding 16 bytes of padding to the old code alone moved a case by 4.23%. This exceeded
  the 2% threshold. The migration switched to inspecting compiled code and reporting timings separately.
- **GPU utilization hid clock changes.** Holding the memory and fabric clocks steady raised prefill speed by
  about 7% in one comparison. Later measurements recorded those clocks alongside the power profile.

## Qwen4 in the public repository

| December 2026 | Milestone |
|---|---|
| 5–14 | Created the Cargo workspace. Built the five CPU components, combined them into a small model and added the tokenizer. The [oracle scripts](../oracle/) generated fixtures for offline tests. The multi-token prediction layer was left out pending a reference implementation. |
| 17–19 | Imported the GPU kernels and their ABI. Added a [safetensors loader](../crates/loader/) with buffered `io_uring` and a `pread` fallback. The CPU reference could now read published checkpoints one layer at a time and decode EXL3 packs. |
| 22 | Added multicore execution, [expert replay](../crates/replay/src/main.rs) and an independent [GPU kernel checker](../kernels-rs/check/). Added 8-bit EXL3 linear kernels. |
| 24 | Fixed overflow in wide EXL3 rows, ensured waiting readers are released after a ring failure and tightened model validation. Added checks that each retry row agrees with a separate pass. |
| 27 | Shared the expert-selection table between replay and [`inspiral-mix`](../crates/mix/src/main.rs). The pack writer copies selected expert tensors at their original precision without requantizing them. |
| 29 | Integrated the GPU runtime as a separate crate. Its build checks the embedded kernel object against the ABI, and its host tests can run without a GPU. The Qwen4 GPU graph was still outstanding. |

### Checking the CPU reference

On the first 4,096 tokens of the WikiText-2 raw test set, the Qwen4-35B-A3B text model gave **6.233 perplexity**
from the `turboderp/Qwen4-35B-A3B-exl3` pack on branch `4.17bpw_h5_ng8`. Four runs of ExLlamaV3 1.7.4 with
different precision and kernel settings gave 6.225–6.248 on the same tokens. This manual comparison provided
a check on the full inference path. It used quantized weights and excluded the multi-token prediction layer.

### Selective expert precision

The question was where to spend extra weight memory. The CPU reference replayed fixed token sequences with
different routed experts while keeping the other tensors unchanged. The model has 10,240 routed experts, 256 in
each of 40 layers. The comparison used a 4.17-bit-per-weight pack as the reference. **Regret** is the difference
between the reference log probabilities of its own first choice and the candidate's first choice. **KL
divergence** measures the difference between their full next-token distributions. Smaller values are better for
both.

**22 December · Retrying one token.** In a 4,096-token WikiText pilot, replacing the routed experts with
2-bit versions changed 785 first choices. Recomputing every position separately with higher-precision experts
removed 51% of the regret. Each retry inherited the lower-precision state of previous positions, so it could
only correct part of the error. This motivated testing a fixed set of higher-precision experts throughout the
sequence.

**26 December · Choosing a set.** On four texts, keeping a selected 10% of experts at 4 bits removed 32% of regret
and 37% of KL divergence. Keeping a random 10% at 4 bits removed no measurable regret, but it removed 6% of KL
divergence. The selection combined usage with the size of each expert's output change under quantization,
estimated on separate calibration data.

The comparison then expanded to eight texts with 23,483 model-generated tokens. The table shows reductions
relative to 2-bit routed experts. Extra memory is the added size of the routed expert tensors, in decimal GB.

| Expert allocation | Extra memory | Regret removed | KL removed |
|---|---:|---:|---:|
| All at 2.5 bits | 2.01 GB | 37% | 39% |
| Selected 20% at 4 bits, rest at 2 | 1.61 GB | 49% | 48% |
| Selected groups at 4 and 2.5 bits, rest at 2 | 1.63 GB | 53% | 55% |

The 20% selection improved regret reduction by 12 percentage points over the uniform 2.5-bit allocation
(95% interval 6 to 19). For tool calls and answers alone the interval included zero (−2 to 19 points).
The extra benefit of using three precisions also remained uncertain (−1 to 11 points overall).

**27 December · Choosing experts or layers.** With the same additional 1.51 GB (one extra bit for 3,840 experts or
two for 1,920), selecting individual experts reduced divergence more than raising the precision of entire layers.
The remaining experts used 2 bits.

| Allocation | Mean KL divergence |
|---|---:|
| 2-bit baseline | 0.1008 |
| First 15 of 40 layers at 3 bits | 0.0845 |
| Last 15 layers at 3 bits | 0.0784 |
| 1,920 selected experts at 4 bits | 0.0518 |
| 3,840 selected experts at 3 bits | 0.0509 |
| 96 selected experts in every layer at 3 bits | 0.0497 |

Selecting 3,840 experts globally beat upgrading the last 15 layers on all eight texts. Selecting 96 per layer
gave a similar result and made the groups uniform. Both choices increased expert bytes read per token by about
15% compared with upgrading the last 15 layers. Equal storage can still mean different bandwidth costs.

The four-text and eight-text comparisons replayed fixed token sequences from coding benchmark runs. A 4-bit GGUF
of the same model had written them in another engine, and only its own tokens were scored. The 95% intervals
resampled blocks of 128 tokens within each text, so they omit variation between tasks. These replay results alone
do not establish the effect on free generation, task completion, other models or agreement with BF16.

**28 December · Finished tasks.** A separate test let the model write its own answers to 100 public tasks: 30 from
AIME 2025, 20 from MATH-500 (level 5) and 50 from LiveCodeBench (January to April 2025). ExLlamaV3 1.7.4 ran them
with the 4.17-bit pack, and again with all routed experts at 2 bits. Each version gave one answer per task, with
the same seed and at most 16,384 new tokens. A maths answer had to match the expected number, and code had to pass
every test. Thinking that was cut off counted up to the limit, and the task counted as unsolved.

The 4.17-bit pack solved 62 tasks. With 2-bit experts the model solved 61, a difference of −1 percentage point
(95% interval −9 to +6). This is compatible with both a loss and a gain. Mean thinking length across all 100 tasks
was 2.0% longer, 7,342 tokens against 7,196 (−8.2% to +12.5%). On the 62 tasks where neither version reached the
limit, it was 27% longer (2% to 58%). How the answers ended decided which tasks are in that group, so this may not
hold for all tasks. The intervals resampled whole tasks and kept both answers to a task together.

### Estimating the cost of streaming weights

On 28 December, the [pack's tensor shapes](../crates/qwen4/tests/data/pack/tensors.txt) suggested two very
different workloads. The n-gram table occupies about 20.8 GB across 128 shards, yet a token needs only 16 rows of
130 bytes each. The routed experts occupy about 16.3 GB, and eight experts in each of 40 layers amount to about
508 MB per token before cache reuse. The n-gram indices depend on the tokens alone, and the second layer (layer 1)
is the first to need the rows. The loader could therefore request them while layer 0 runs. These are layout
estimates. The study had not measured streaming throughput or end-to-end latency.

### The whole model on the GPU

On 2 January 2027, `inspiral-qwen4-gpu compare` ran the first 4,096 tokens of the WikiText-2 raw test set on a
Radeon 8060S and on the CPU reference. In chunks of 2,048, the mean KL divergence from
the reference over all tokens was 0.0090 (median 0.0020), and the perplexity 6.255 against 6.233. The second half,
one token at a time, gave 0.0076 (median 0.0023) and 7.890 against 7.898. Each token's loss changed by 0.150 (root mean
square) in chunks and by 0.145 in single steps. Four runs of ExLlamaV3 on the same tokens changed it by 0.171 to 0.188,
so token by token the GPU is closer to the reference than they are. Their perplexities, 6.225 to 6.248, are closer to
6.233 than 6.255 is. That difference is a mean loss change of 0.0035, about 1.5 times its standard error of 0.0023
(computed as if the tokens were independent), so it can be chance.

For the speed, both engines got the same prompt of 2,048 tokens and wrote 512 more, always the likeliest token, in
turns and twice each:

| | Prompt | Tokens written per second |
|---|---:|---:|
| `inspiral-qwen4-gpu` | 1.77 s, 1.82 s | 37.1, 38.4 |
| ExLlamaV3 1.7.4 | 1.71 s, 1.79 s | 46.8, 46.5 |

A trace of the single steps shows 1,200 kernel launches in about 27 ms, with the tracing. The products with the 8-bit
matrices take 37% of the time, the routed experts 15%, the gated residual 15%, the chosen cells of the sparse
attention 6% and the output head 6%. Large matrices are read at 150 to 200 GB/s, which is near the limit of the
memory. Small ones reach 70 to 125 GB/s, and each launch starts about 2 µs after the one before it ended. ExLlamaV3's
source has kernels that join several of these launches. Whether they explain the difference was not measured, because
two profilers recorded nothing from it.

The sparse attention of a step was the first of these parts to change. One workgroup for a token read its 2,051 cells,
4.2 MB, in about 150 µs, while the rest of the GPU had nothing to do. Now ten workgroups share the cells and a second
launch puts their sums together, as in ExLlamaV3's kernel for a few tokens. That takes about 38 µs for one token, and
for 8 tokens, the most of a step, still a little less than before. `inspiral-qwen4-gpu time`, which feeds the tokens
of a text one by one, ran with the old and the new program in turns, twice each: a step took 24.5 to 24.8 ms instead
of 25.6 to 25.8. Writing 512 tokens as in the table, four times each while a browser was in use, gave 37.0 to 39.4
tokens per second instead of 36.8 to 37.3. The results of a step are not bit for bit those of the numbers above: the
second half, one token at a time, now has a mean KL divergence of 0.0073 (median 0.0024), a loss change of 0.143 and a
perplexity of 7.885.
