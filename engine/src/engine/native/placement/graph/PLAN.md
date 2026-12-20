# Small-model inference plan

I will start with lxask prefix reuse, then compare packed CPU prefill and signed integer dots on Qwen and Gemma. I want lower response time at identical precision. I also track CPU seconds separately. Saving CPU time can make sense for another workload even when the caller waits longer.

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

The [request harness](requests.inc) clears all state even for the same system prompt. The [older resident code](../../lxask/lx.cpp) already finds the common token prefix and removes the stale suffix. The [two older CPU means](../../lxask/README.md) for the date and disk questions were 596 and 752 ms. The fresh-context test averaged 3,579 ms across those questions. The older build used different batch and attention settings. I cannot attribute that gap to the cache alone.

I will keep the current 2,048-token context, batch and microbatch 128, four A76s, the same attention setting (auto, with the resolved path recorded) and original sampler. I will compare a fresh request with a warm request on the same build, first with two different questions and then in reverse order. I will count reused IDs and new rows, time the initial fill, first choice and full request, and report memory and the number of hits needed to pay for setup.

For the two original questions I will check whether warm requests can finish in under one second each. At the current mean decode cost of 381 ms and about 11 ms outside the model calls, that leaves about 608 ms for prefill on average. I will report misses separately.

I will cache only a verified prefix within one session and keep at least the last prompt token for evaluation. A model, adapter, template or execution change invalidates it. I will test a changed system prompt, a shorter prompt, a repeat, a failed restore and a new session. If processing a suffix in a different batch changes even one logit, I will test an identical split on the control for diagnosis and keep the original fresh reference for acceptance. A miss or invalid snapshot must take the exact CPU path. I will never execute generated commands.

## 2. Establish a faster CPU control for fresh prompts

The measured build had GGML_CPU_REPACK enabled, but [the loader](session.cpp) sets use_extra_bufts to false. The pinned [model loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model.cpp#L1394) and [ARM repack choices](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/repack.cpp#L5019) make this a testable difference.

I will first run CPU alone with and without extra buffers on lxask Q4_K and both 4B Q8_0 files. I will verify the selected buffer and kernel per tensor. A changed flag alone proves nothing. I will measure first pack, RSS, prompt rows per second and generation separately. I will check one row, a full tile, a partial tile and the actual 43–48 and 99–102 token prompts before extending to 128 and 256 tokens. For the two 4B models I will keep the original 16-step sample and add a separate longer generation case. I will compare 16 and 64 steps on matched prompts, reporting early stops separately.

I will keep the [graph hook](hook.inc) off for repacked weights. Its pointer arithmetic assumes ordinary GGUF rows. If the stock packed kernels change accumulation order, I will try a CPU tile over multiple input rows that shares weight reads but keeps each row's original scale, lane order and rounding. The faster exact control becomes the baseline for further placement tests.

## 3. Give Mali useful work while the A76s run

I checked the archived modules with spirv-dis. The [paired shader](../transfer/paired.comp) and [mixed shader](mixed.comp) both had zero OpSDot instructions. The modules contain signed bit-field extracts. I cannot infer the final machine instructions or speed from SPIR-V. The [Bonsai path](../../bonsai/runtime/SINGLE.md) already checked acceleration for packed signed bytes on this GPU.

| Module | SHA-256 | OpSDot | OpBitFieldSExtract |
| --- | --- | ---: | ---: |
| paired | 25a00d5354f7d26867d626d0e11292eca7857634cfff4e3fbc3ac458036781a2 | 0 | 2 |
| mixed | 9ee7249ab44c72517a4ca9d774dbe3ffc820fcba23221228ccde6c7c0346b9cd | 0 | 3 |

1. Start with one real Gemma gate/up pair, then Qwen FFN and QKV/gate. Compare the current shader with packed signed dots at the same layout and dispatch count. Reuse the [feature check](../../bonsai/runtime/prepare.py), validate SPIR-V and preserve the four lanes, even/odd sums and FP32 rounding. Keep the portable path when the feature is absent.
2. The [current callback](session.cpp) submits and waits before it returns. Other workers meet at a barrier. I will measure input preparation, wait and reduction separately. I will split disjoint output columns between Mali and A76, issue the GPU part first and join before the first consumer. I will compare 0%, 25%, 50%, 75% and 100% GPU columns on one pair. I will reject a split if concurrent memory traffic erases the isolated gain.
3. I will test the winning split on the graph only if it beats the faster CPU pair including synchronization. For a 5% shorter whole request than the original C, with CPU prefill and overhead fixed at C, the current R decode would need to shrink by 27.33% on Qwen or 25.49% on Gemma. I will recompute those limits after changing the CPU control.

For lxask the current shader writes 12 integers per output and one worker revisits the original Q4_K blocks for scales. Across 28 pairs of 17,920 outputs, that is 22.97 MiB of logical partials and 3,010,560 block visits per step. A contiguous FP16 scale and minimum array would cost 11.48 MiB. These counts exclude cache effects. I will defer this layout until an isolated projection can justify the large decode gap. For Inkling I will test the same dot primitive before adding new expert copies. I will leave Bonsai's qualified shapes alone.

## 4. Restrict the next Rocket test to a compatible reduction

I used [runtime observations](../../../../../../kernel/RUNTIME.md) to separate model preparation, per-shape programs and per-request work. The static evidence supports partitioned linears and per-worker buffers. It does not establish the active dispatch pattern or exact GGUF arithmetic for a given model.

I found two optimizations already present in the engine. The [linear cache](../../../../kernels/rocket_t1/s02/s02_runtime.cpp#L127) retains prepared programs. The [native W4 packer](../../../../kernels/rocket_t1/s02/s02_w4.hpp#L274) writes into the slot buffer directly. I will skip a second command cache and another direct-write implementation.

My first Rocket case is one resident Qwen W4A8 linear on the existing M=2 route. I will verify the selected path, active slots and wave geometry before attributing a cost. The pack callback receives a slot but iterates the same wave list. I will compare its bytes and scales across active slots. Only for identical inputs will I test packing once and distributing the result against direct parallel packing. I will include cache maintenance, copies, worker waits and reduction in the comparison. If the inputs differ or distribution costs more, I will keep direct packing. I will use a separate control for prompt tiles. I will never substitute W4A8 for Q8_0 in an identity comparison.

I will keep [lxask K512](../../lxask/PAIRED.md) and [Inkling K256](../ACCUMULATE.md) as controls. Before expanding coverage I need an exact scale-aware reduction on mixed signs, cancellation and rounding boundaries, then a faster complete projection including the CPU tail. I have no evidence for an autonomous NPU graph or a need to change Linux. [Gemma W4](../../../../../../conversion/gemma-quality.md) still has an independent quality problem.

## Acceptance

I will compare every finite FP32 logit byte, generated ID and rendered response before timing. I will reject the first completed GPU result and verify CPU recovery on both that request and the next. I will separate cold starts, fresh contexts and prefix hits, run held-out texts with the same output length and report wall time, CPU seconds, p95 and resident memory. I will keep the board guard and verify restoration by readback.

For changes to the default I use the [placement criteria](../decision.md) against both stock and optimized CPU. I require 30 paired observations per scenario, balanced order, at least 5% improvement in the target phase, a positive lower confidence bound and at most 2% regression in the other phase and total p95, including the p95 upper bound. Until then I keep the current defaults.
