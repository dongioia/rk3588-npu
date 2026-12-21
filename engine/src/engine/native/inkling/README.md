# Inkling 2 Mini CPU graph for RK3588

[Optional A76 and Vulkan placement in the full graph](PLACEMENT.md)

[Four-core MoE optimization and joint dispatch](JOINT.md)

[Four-core scheduling, long generation and GPU measurements](A76.md)

I implemented the text graph for the exact Unsloth UD-IQ3_XXS checkpoint
in [components.yaml](../../../../../components.yaml). The engine exposes
`inkling::Session` with Cargo feature `inkling-cpu`. This is a token-ID
API. The production server, model registry and Rocket path stay unchanged.
The native code uses GGML CPU operators including the mixed GGUF
matrix kernels. Only the reference program links libllama. See
[NOTICE](NOTICE) for authorship and the upstream license.

## Optional adaptive execution

I added [single-token IQ2_S, IQ3_XXS and NVFP4 kernels](TOKEN.md)
behind the token feature. They require four workers, an adaptive cache
and explicit selection. I keep both switches off by default.

[Single-token generation](GENERATION.md) uses borrowed state buffers,
shorter visible attention ranges and a 4/7/6 CPU schedule with automatic
threading and a positive cache budget. A separate Vulkan experiment
tests concurrent attention gates. It is not linked by Cargo.

[Grouped NVFP4 execution](GROUPED.md) shares each decoded weight
block across up to eight routes. The IQ3 selector now switches to
ARM at four rows. Both changes apply to 127 and 128 tokens only.

The [multi-expert CPU selector](ADAPTIVE.md) uses ARM dot products
for selected IQ3 prefill rows and GGML for the others. See the
[measured runs](adaptive_results.json) for comparisons with and
without packed-weight retention. The default feature stays unchanged.

See [phase-specific threading and context tests](SCHEDULE.md) for the
current policy and [dense projection measurements](DENSE.md) for the
standalone Mali and Rocket path.

## Execution

Rust maps 48 visits onto 24 physical blocks and 48 independent state
slots. Each middle pass restarts at the prelude and mixes messages from
the previous pass into Q, K, V and the expert input. The CPU graph
implements depth mixing, gated residuals, short convolutions, local
and global attention with relative bias, eight selected experts out
of 128 and the capped output projection. I map the weights once.
I keep FP16 K/V and convolution history per visit. Scratch storage is
reused between phases.

One sequence, batches of 1–128 tokens, at most 2,048 positions. The
API returns last-token logits. Reset clears all pass state. I also replayed 2,048 tokens
from WikiText-2 against the same CPU reference. I checked the last
logits at each 128-token boundary and at position 1,025, then verified
the engine refused token 2,049. All 17 argmaxes and all 3,400,986 logits
matched exactly. The reference and engine use the same GGML kernels.

I keep the eight global histories intact. For each of 40 local histories
I discard complete 128-token blocks outside the 1,024-token causal
window. I retain the full window needed by the first query of a batch.
With 256-position padding the local allocation is at most 1,280 slots.
I measured 264 MiB of combined K/V capacity on the board, down from a
384 MiB full-history payload. The figure excludes scratch space,
convolution, weights and allocator overhead. The window test checks both
buffers for every fixed batch size from 1 to 128. I reuse CPU thread
pools and graph scratch storage within a session.

Run `bash verify_long.sh MODEL WIKI_TEST_RAW NEW_DIRECTORY` with
the environment and external guard described below. I recorded
[the long-context checks](long_results.json) separately from timing.
I did other build work during this replay and excluded its times.

The loader assumes
a trusted, immutable file. Verify the SHA-256 before calling unsafe
open. The shape checks alone cannot validate a different model.

## CPU validation on the ROCK 5B+

I used llama.cpp v1.2.0, revision 7b923e60af99239b876f33c192b736623ab573cf,
with extra weight buffers disabled, and the same GGML libraries in
both graphs. I replayed 8 and 128 tokens from the [earlier CPU
test](../../../../../conversion/inkling-cpu.md), then two forced single
tokens after each prompt. The harness compared every layer output
in each evaluation and all 200,058 final logits. The first run used
four big cores. I repeated the check with mixed scheduling and again
with the release Cargo binary. I checked the optional dependency in
the parent Cargo tree and built and tested the CPU crate separately.

All 288 state arrays and 1,200,348 logits per comparison matched with
zero maximum absolute error. All six argmax tokens matched. Acceptance
requires finite values, matching argmax and maximum absolute error at
most 0.001 for logits and states. Sharing CPU kernels isolates graph
construction and state management. It does not independently validate
the arithmetic inside those kernels or any future NPU conversion.

## Scheduling experiment

I timed the graph after checking the outputs. The two configurations
used the same Rust and C++ execution code, the same mapped model and
the same input. I alternated mixed, big, big, mixed, mixed, big in
fresh processes with warm file pages. Each run processed 128 tokens
then ran 16 more greedy decode steps. All six runs produced the same
17 token IDs as the T5.3 reference. I excluded loading and tokenization.
The preliminary all-core sweep overlapped build preparation at the end.
I excluded that sweep from the performance results.

| Median of three runs | A76 only | Mixed |
| --- | ---: | ---: |
| Prompt through first token, seconds | 27.812 | 24.649 |
| Prompt range, seconds | 27.786–27.828 | 24.628–24.675 |
| Attention phase, seconds | 5.844 | 5.860 |
| Expert phase, seconds | 21.835 | 18.641 |
| Decode, tokens/s | 3.017 | 3.036 |
| Decode range, tokens/s | 2.996–3.051 | 3.024–3.041 |

In this earlier experiment I used four A76 threads for attention and decode. Thread count zero
opts into eight workers for the expert phase of exactly 128-token
batches, with A76 cores first in the OpenMP placement list. This cut
median prompt time by 11.4%. Expert timing includes routing, depth
mixing, feed-forward convolution and residual operations. The two
decode ranges overlap. The earlier llama.cpp reference achieved
3.22 tokens/s on this sample. Its timing method and run order differ,
so I would repeat a paired comparison before claiming a speed advantage.
The next optimization target is expert execution during decode. Test
packing and transfer overhead before scheduling projections on Rocket.

[Raw aggregate measurements](results.json) contain no token IDs or weights.

## Short prompts

When the batch ends at or before position 256, I project only the
first 256 relative-distance bins and one masked bin. All visible
distances fit in that prefix. Longer batches retain the original table.
I checked the same 288 hidden outputs and 1,200,348 logits as above.
All matched exactly. The 2,048-token run above preceded this change.

I alternated short, base, base, short, short, base on the same board,
using mixed scheduling and 128 prompt tokens plus 16 decode steps.
Base is the full table at commit bce1d22. Every run matched the 17
reference IDs. I excluded an earlier series that overlapped calibration.

| Median of three | Full table | Short prefix |
| --- | ---: | ---: |
| Prompt, seconds | 24.616 | 24.274 |
| Decode, tokens/s | 3.061 | 3.084 |

[Paired measurements](short_results.json) show a
1.39% prompt time reduction on this input.
The decode difference is small. I would test more prompts before
generalizing it.

## Reproduction

Use a native Linux RK3588 host, Rust 1.95 or later, a C++17 compiler,
Python with NumPy and the CPU-only GGML build described in the earlier
CPU test. Set INKLING_GGML to that source tree with libraries in
build/bin. The input file is the 256 little-endian i32 IDs written by
inkling_probe.cpp from WikiText-2 raw test. The script checks both hashes.
Use a fresh private output directory and keep the raw traces private.

```sh
export INKLING_GGML=/path/to/llama.cpp
bash verify.sh "$MODEL" "$INPUT" "$NEW_DIRECTORY"
```

The script runs the stand-alone CPU crate. For the parent engine append
`--features inkling-cpu` to CARGO_FLAGS in its normal build and include
the GGML library directory in LD_LIBRARY_PATH. When invoking the API
directly, set OMP_NUM_THREADS=4, OMP_PROC_BIND=close and
OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' before starting a mixed
run with CPUs 0–7 allowed. Verify CPU numbering on other boards.
I used the project's separate hardware monitor, stopping at 80 °C,
less than 5 GiB available or any new swap-out. The reproduction script
does not configure system policy or hardware monitoring.

I measured [expert quantization and replay error](EXPERTS.md) separately.

I verified [original expert scales and ARM reductions](BLOCKS.md) on the layer 11 sample.

I compared [progressive reduction and fused ARM execution against GGML](STREAM.md) on the same routed expert.

I tested [ARM routing with a bounded cache](HYBRID.md) and [concurrent CPU, Mali and Rocket projections](TRIAD.md).
