# Three routed Inkling experts on RK3588

I used the [same Inkling CPU oracle](README.md) and 128-token input as
the [routing experiment](HYBRID.md). I isolated gate/up at the first
visit to physical layer 11. I ranked the selected experts by row count
with ties going to the smaller ID. This is a fixed experiment to test
concurrency before changing the service.

| Expert | Rows | Execution in the three-device test |
| ---: | ---: | --- |
| 44 | 109 | Three Rocket cores, 72 groups, ARM reduction |
| 3 | 50 | Mali-G610 MC4 via PanVK, ARM reduction |
| 37 | 48 | GGML CPU with the original IQ3_XXS weights |

The three experts account for 207 of the 1,024 selected slots at this
operation. The routing decision uses the whole input, so it only tests
prefill. I left the other experts, down projection and decode on the CPU
in the graph check. The device benchmark runs outside the graph. The
replay checks each replaced row against GGML before passing it on.

## Reference designs

I studied these implementations and wrote the benchmark independently.

- Jiaxing Hu's [Charsiu, RK3588](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/npu3588.c)
  divides output channels between CPU and NPU, using CPU time between
  submission and completion. The [scheduler](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/sched.h)
  considers worker speed. I found no Mali compute path in the stable
  sources reviewed. I chose whole experts for independent outputs.
- [JustVugg's Colibri](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/vk_tier.c)
  tracks residency and stages promotions outside the execution critical
  section. Its [admission policy](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/qwen36_cache_policy.h)
  separates demand history from speculative reads. On RK3588 all three
  engines share DRAM. Count every prepared copy against a single memory
  budget. The experiment keeps a fixed set for one process. It does
  not implement NVMe streaming or online promotion.
- [displague's ggml-rocket proposal](https://github.com/displague/ggml-rocket/pull/1)
  (d15e953d) separates frequently routed experts from CPU work and
  joins independent outputs. I test that scheduling idea with an extra
  Vulkan queue. I keep the checkpoint's group scales throughout.
- [Mesa Rocket merge request 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
  (5d8ccde6) prepares batches in advance and flushes at visible outputs.
  I record a reusable Vulkan command buffer and transpose the prepared
  weight layout once. The existing Rocket provider still submits each
  group separately. No Mesa code or kernel changes were applied.

## Numerical contract and measurement

The shader unpacks signed bytes and accumulates 32 products in INT32.
Even the conservative bound of 32 times 128 squared fits. It writes
72 contiguous planes of columns. ARM processes four columns per vector,
preserving the even and odd accumulation order and original scales.
I use a coherent mapping, a compute-to-host barrier and a fence. The
GPU output buffer alone uses 33,177,600 bytes. The first scalar prototype
instead stored all 72 groups together per output.

I time the same three projections per round. G runs GGML serially. S
runs the assigned paths serially. P launches two asynchronous host tasks
and runs the third locally, then waits for both tasks. I compare all
476,928 FP32 values with the saved oracle after every round. The first
S is warm-up. Timings include activation preparation, device waits and
reductions. They exclude one-time weight and pipeline preparation,
comparison and file writes. Branch intervals measure host wall time,
including waits. They do not measure simultaneous hardware occupancy.
The host control substitutes the packed ARM kernel for Rocket only.
The separate ARM control runs all three projections with resident weights.

## Results on 18 December 2026

[Individual runs and branch intervals](triad_results.json). Each cell
contains a median of four timed rounds in milliseconds. In the ARM
control I excluded one warm-up per mode. The table covers only the
three gate/up projections with prepared weights.

| Configuration | GGML | Serial assignment | Concurrent assignment |
| --- | ---: | ---: | ---: |
| ARM, Mali with scalar reduction, GGML | 68.13 | 126.59 | 100.53 |
| ARM, Mali with vector reduction, GGML | 68.24 | 59.70 | 48.89 |
| Rocket, Mali with vector reduction, GGML | 68.49 | 116.61 | 94.73 |
| Packed ARM for all three experts | 68.18 | 10.33 | Not measured |

The first two lines are separate host runs using the same Mali.
I changed both the layout and the CPU reduction in the second.
The three-device run used the repository kernel. The other controls
used the normal CPU test boot. Each run has its own GGML baseline.

Concurrent scheduling saved 18.77% over the same serial three-device
assignment, but took 38.31% longer than its GGML baseline. In concurrent
rounds the Rocket branch took a median 94.48 ms including ARM work.
The three host intervals intersected for 17.79 to 22.61 ms. Each trial
ran with affinity to CPUs 4 through 7. Host thread contention and
shared memory traffic can affect all three paths. I cannot isolate
either effect from these intervals.

The first setup for three packed CPU experts took 62.46 ms. Their
packed weights consumed 18,164,736 bytes in addition to the original
model and scratch. The GPU path took 42.20 ms to initialize in the
three-device run and the first expert took 43.00 ms to prepare,
including an unused CPU pack. These costs matter for infrequent experts.

I counted 1,944 Rocket tasks and the same interrupt delta over nine
Rocket calls. The service check generated another 141,054 interrupts.
The monitor recorded 883 samples at 1 GHz with a 70.23 °C peak. After
the clock returned to 200 MHz and the normal kernel booted, I verified
the three saved output hashes and replayed the results. All 144 layer
outputs and three complete logit vectors matched the CPU oracle exactly.

I kept the service unchanged. For similar inputs the next candidate
is a byte-limited packed ARM cache that admits experts on repeat demand,
compared against the full GGML graph. Larger operations deserve a
separate test of device batching. The observed timings cannot establish
a model-wide speedup or a general device threshold.

## Reproduction

Use the [pinned GGML build](README.md), ARM dot product support,
glslangValidator, Vulkan headers and the [submission ledger](ROCKET.md).
Keep weights, activations and raw vectors private. Build in a fresh
directory with SRC pointing here and OUT pointing to the provider.
Run trace under the CPU guard with the same affinity as verify_triad.sh.
Compare its 147 files against the reference before continuing.

```bash
k=$INKLING_GGML
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I"$k/ggml/include" -I"$k/ggml/src")
libs=(-L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base)
g++ "${flags[@]}" -DINKLING_TRIAD_TRACE "$SRC/blocks.cpp" "${libs[@]}" -o trace
export OMP_NUM_THREADS=4
OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 \
    taskset -c 0-7 ./trace "$MODEL" "$INPUT"
glslangValidator -V "$SRC/triad.comp" --vn triad_spv -o triad_spv.h
g++ "${flags[@]}" -I. -fopenmp -DINKLING_ROCKET "$SRC/triad.cpp" \
    "$OUT/w8-ledger.o" "$OUT/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
    "${libs[@]}" -lvulkan -pthread -o triad
mkdir host
MESA_SHADER_CACHE_DISABLE=true taskset -c 4-7 ./triad host . host
```

Only within the qualified hardware session, with the same guards and
four-thread setting, run the following command using fresh output storage.

```bash
MESA_SHADER_CACHE_DISABLE=true taskset -c 4-7 ./triad rocket "$FIXTURES" "$DEVICE"
```

Check the task ledger against the interrupt delta. After returning to
the CPU configuration run the independent graph replay and ARM control.

```bash
bash "$SRC/verify_triad.sh" "$MODEL" "$INPUT" "$REFERENCE" "$NEW" "$FIXTURES" "$DEVICE"
```
