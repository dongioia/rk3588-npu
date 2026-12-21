# Small-model inference plan

I updated the [order of work](../../../../../../docs/decisions/placement.md) after the mixed-chain test. The estimates below describe the earlier experiments.

I measured [single-stream decode and worker placement](STREAM.md). I want lower response time at identical precision. I also track CPU seconds separately. Saving CPU time can make sense for another workload even when the caller waits longer.

## How much work has to disappear?

I used the [complete requests](MEASUREMENTS.md) on the ROCK 5B+ at revision c546265. For each GGUF I took the six timed requests per path, two texts and three rounds. C is the original CPU graph in the test build. R keeps selected pairs in mapped Vulkan memory. Both start with an empty context. These are calculations on existing times.

| GGUF | Prefill share of C | Decode share of C | Cut in R decode to match C decode | Cut in C prefill for a 20% shorter request if nothing else changes |
| --- | ---: | ---: | ---: | ---: |
| lxask Q4_K_M | 89.05% | 10.63% | 86.82% | 22.46% |
| Qwen3.5 4B Q8_0 | 45.52% | 54.26% | 19.95% | 43.93% |
| Gemma 3 4B IT Q8_0 | 45.57% | 54.06% | 17.90% | 43.89% |
| Inkling Unsloth | 67.60% | 32.24% | 9.24% | 29.58% |
| Inkling ISTA | 70.04% | 29.81% | 29.06% | 28.55% |

To reproduce the table, run [the analyzer](analyze_requests.py). Divide the C prefill and decode means by the C request mean. The remaining time includes sampling and rendering. The last two columns use 1 − C decode / R decode and 0.20 × C request / C prefill. I use 20% to size the work. It is a scenario, not a forecast or a change to the release criteria.

## 1. Reuse the fixed part of lxask

I tested [prefix reuse](PREFIX.md) on the full CPU graph. Reusing 91 IDs brought both questions below one second. I kept tiled attention for short suffixes to match the fresh reference. I will keep the cache opt-in until it meets the acceptance criteria below. I will use a fresh context for the next CPU comparison.

## 2. Establish a faster CPU control for fresh prompts

The measured build had GGML_CPU_REPACK enabled, but [the loader](session.cpp) sets use_extra_bufts to false. The pinned [model loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model.cpp#L1394) and [ARM repack choices](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/repack.cpp#L5019) make this a testable difference.

I tested [ARM layouts and complete requests](ARM.md). Stock repacking changed logits on all three files. For fresh requests I will use four-column Q4_K packing on lxask and four-row activation packing with the original Q8_0 weights on Qwen and Gemma. Including setup, these cuts were 23.07%, 7.09% and 4.23% respectively. I will keep the ordinary CPU control as well. The lxask copy needs about 590 MiB more at peak.

I kept the [Vulkan hook](hook.inc) off for these tests. It expects ordinary GGUF rows. The Q8_0 paths preserve those rows. I used the mapped Q8_0 path for the split tests below.

## 3. Decide where to run single-token decode

I tested [signed integer dots on real layer-zero pairs and full
graphs](DOT.md). Keeping the original FP16 scales and loading four
words at once helped more on Gemma than changing the dot instruction
alone. A 50% split beat the ARM mean on all three pairs. It also
raised all three pair p95s. I will keep the split experimental.

For 2,560 inputs, each Q8_0 output reads 80 blocks of 34 bytes.
The measured layer counts give 1,806.25 MiB per Gemma step and
2,295 MiB per Qwen step for these pairs alone. These are logical
weight sizes. I did not measure DRAM traffic. A split still reads
the same number of weight bytes. In the Gemma replay, half the
columns took the four A76s 2.42 ms while Mali ran, compared with
2.66 ms for all columns on ARM alone. This is consistent with shared
memory contention. It does not isolate a hardware bandwidth limit.

### Single-stream results and next tests

I compared [two and four CPU workers](STREAM.md) on the half left by
Mali. On Gemma, two workers cut decode CPU time by 19.75% against
ARM alone and added 1.93% to elapsed decode. On Qwen3.5 the figures
were 21.86% and 2.67%. I keep four for latency and two as an option
when another process needs CPU time. These samples do not qualify
a default change.

The ARM profile puts Gemma gate/up and down at about 141 ms
per step together, with another 35 ms for the vocabulary head.
On Qwen3.5 the corresponding totals are about 119 and 33 ms.
A 5% cut in the whole step would take about 10.5 and 11.9 ms.
I will next check whether I can share one weight traversal across
two independent requests without changing either sequence's
single-row accumulation order. I will report per-stream latency
and aggregate throughput separately.

On lxask and both Inkling files I measured a small gain from a
256-row chunk. I would test that with the packed lxask path and
the Inkling expert cache before adopting it. The routed products
alone took about 170 ms per step on both Inkling files. I will
keep the current CPU path on SmolLM2 and Qwen2.5. I saw no
repeatable benefit across these smaller models.

For lxask the current shader writes 12 integers per output and one worker revisits the original Q4_K blocks for scales. Across 28 pairs of 17,920 outputs, that is 22.97 MiB of logical partials and 3,010,560 block visits per step. A contiguous FP16 scale and minimum array would cost 11.48 MiB. These counts exclude cache effects. I will defer this layout until an isolated projection can justify the large decode gap. For Inkling I will test the same dot primitive before adding new expert copies. I will leave Bonsai's qualified shapes alone.

## 4. Restrict the next Rocket test to a compatible reduction

I will keep Rocket on the separately qualified Qwen W4A8 path.
That service uses a different representation. I cannot use its
tokens/s as a same-precision result for these GGUF files.
A direct Q8_0 design returning four INT32 lanes per 32 weights
would produce 850 MiB per token for all the Gemma pairs and
1,080 MiB for Qwen (outputs × 80 × 16 bytes). Reading these
partials back adds another pass. These are estimates for this
particular layout, not NPU measurements. I will require an exact
reduction close to the computation or a smaller measured transfer
before trying three devices together. I will check scale products,
even and odd sums, cancellation and rounding before timing.

I used [runtime observations](../../../../../../kernel/RUNTIME.md) to separate model preparation, per-shape programs and per-request work. The static evidence supports partitioned linears and per-worker buffers. It does not establish the active dispatch pattern or exact GGUF arithmetic for a given model.

I found two optimizations already present in the engine. The [linear cache](../../../../kernels/rocket_t1/s02/s02_runtime.cpp#L127) retains prepared programs. The [native W4 packer](../../../../kernels/rocket_t1/s02/s02_w4.hpp#L274) writes into the slot buffer directly. I will skip a second command cache and another direct-write implementation.

I tested [per-core W4 preparation](../../../../kernels/rocket_t1/W4-PLAN.md#qwen35-4b-on-rocket) on the full Qwen3.5 4B graph before the prefix work. Shared packing saved 0.75% on warm requests versus the native off control. I kept the standard adapter. Setup and first binding fell outside the warm timer.

I will keep [lxask K512](../../lxask/PAIRED.md) and [Inkling K256](../ACCUMULATE.md) as controls. Before expanding coverage I need an exact scale-aware reduction on mixed signs, cancellation and rounding boundaries, then a faster complete projection including the CPU tail. I have no evidence for an autonomous NPU graph or a need to change Linux. [Gemma W4](../../../../../../conversion/gemma-quality.md) still has an independent quality problem.

## Acceptance

I will compare every finite FP32 logit byte, generated ID and rendered response before timing. I will reject the first completed GPU result and verify CPU recovery on both that request and the next. I will separate cold starts, fresh contexts and prefix hits, run held-out texts with the same output length and report wall time, CPU seconds, p95 and resident memory. I will keep the board guard and verify restoration by readback.

For changes to the default I use the [placement criteria](../decision.md) against both stock and optimized CPU. I require 30 paired observations per scenario, balanced order, at least 5% improvement in the target phase, a positive lower confidence bound and at most 2% regression in the other phase and total p95, including the p95 upper bound. Until then I keep the current defaults.
