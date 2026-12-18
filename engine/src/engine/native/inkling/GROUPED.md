# Grouped expert projections on RK3588

See [T5.15](GENERATION.md) for subsequent single-token changes.

## Why change the plan

The [previous full-model run](SCHEDULE.md) spent approximately 71% of
temporary prefill time and 57% of decode time in the MoE section. The
[attention gate experiment](DENSE.md) needed 129 ms on Mali or 249 ms
on Rocket just for the device calls. ARM completed the projection in
17 ms. Removing the host reduction alone would still leave both
device paths slower. That result applies to this implementation and
shape. I prioritized reuse inside the full graph before another device
experiment.

I compared the following code paths.

* In the pinned [GGML CPU expert loop](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/ggml-cpu.c)
  each routed row calls a vector dot for each output channel.
  The [ARM NVFP4 dot](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/arch/arm/quants.c)
  expands E2M1 nibbles and shuffles Q8 activations inside that loop.
* [gahingwoo's Charsiu](https://github.com/gahingwoo/charsiu/blob/59849e6fa964af2a673d1732c39cc7d58191318d/src/npu3588.c)
  splits channel ranges into small work items for the CPU pool and
  uses SDOT with independent accumulators. Its single-token integer
  scaling cannot replace Inkling's per-group floating-point factors.
  I used the scheduling idea independently. No Charsiu code was copied.
* Our prior [adaptive path](ADAPTIVE.md) reused IQ3 gate panels but
  delegated the entire down projection to GGML. The earlier
  [Colibri-inspired](ADAPTIVE.md#cache-lifetime-and-budget) demand
  policy remains separate from the decision to compute a temporary
  panel. The previous retention gain was under 0.3% of request time.

## Implementation and limits

For 127 or 128 tokens, the adaptive path now groups up to eight
activation rows of the same NVFP4 expert. The first graph operation
builds the groups in routing order and uses GGML to quantize each
hidden row once. Workers rearrange those bytes and duplicate the
activation scales once. A dependent graph operation distributes
64-column tiles through an atomic cursor. Each tile decodes weights
inside the block loop and shares them across its live rows. Separate
specializations handle group sizes 1 through 8. Workers scatter directly
to the original slots. Router probabilities and final summation stay
in graph order.

The 18 blocks per row retain four independent FP32 accumulators,
original UE4M3 factors, GGML Q8_0 scales, pairwise summation and
external expert scaling. The prepared activation array takes 1,474,560
bytes per adaptive selector plus group indices and metadata. No
additional unpacked weight cache is required. The session budget
limits retained panels only. Decode and other batch lengths preserve
the previous path. No accelerator, kernel or service change is required.

A pilot on A took 19.179 and 19.233 s at the previous IQ3 miss
threshold of 12, 18.776 at eight, 18.609 at six and 18.458 at four.
Four fills one panel. With that threshold the NVFP4 four-row pilot
took 17.171 and 16.925 s on A and B. Eight rows took 16.996 and
16.758 s. These single trace runs informed tuning. The following
request measurements exclude tracing.

## Full-model comparison

The same process alternated the previous policy (p and q, 12-row
miss threshold and standard down) and the new policy (u and v,
four-row threshold and grouped down). Both used the automatic eight
MoE workers and zero retained panels. Each cell reports seconds for
128 prompt tokens and 16 single-token calls. Totals are medians of
paired sums. The common binary includes the extra scratch in both
controls. See [measurements](grouped_results.json).

| Window | Execution | Runs | Prefill | Decode | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| A | GGML | 1 | 24.035 | 5.194 | 29.229 |
| A | T5.13 | 3 | 19.181 | 5.132 | 24.297 |
| A | T5.14 | 3 | 16.759 | 5.108 | 21.878 |
| A | T5.14 with 256 MiB | 1 | 16.732 | 5.164 | 21.896 |
| B | GGML | 1 | 24.050 | 5.202 | 29.252 |
| B | T5.13 | 3 | 19.090 | 5.134 | 24.211 |
| B | T5.14 | 3 | 16.695 | 5.117 | 21.814 |
| B | T5.14 with 256 MiB | 1 | 16.634 | 5.113 | 21.747 |

Against T5.13, prefill time fell by 12.63% and 12.55%, total time by
9.95% and 9.90%. The small differences in decode time are within run
variation. For a long generated answer the proportional benefit will
shrink. Against one GGML control per prompt the total reductions were
25.15% and 25.42%. The retained cache was shared across A and B in
that order. Its small incremental effect does not justify recommending
a larger budget for these two windows. They come from the same sequence.

Each timed request compared all 17 logit vectors to the per-window GGML
control. The independent llama.cpp checks matched 288 layer states and
1,200,348 logits byte for byte. The Rust check also passed both library
test configurations, 294 trace files and the greedy token digest.

## Clock and reproduction protocol

The CPU-only engine ran on the ROCK 5B+ under the external temperature,
memory and swap guard. The performance governor reported 1.8 GHz on
A55 and 2.4 GHz on both A76 clusters for all 828 half-second samples
of the full comparison. Peak sampled temperature was 70.23 °C. These
are policy readings, with no visibility between samples. No GPU or NPU
work was submitted. Their previous measurements are in [DENSE.md](DENSE.md).

Use the pinned build and the outputs of [verify_adaptive.sh](verify_adaptive.sh)
and [verify_long.sh](verify_long.sh). In a fresh directory set SRC to this
source directory, AD to the adaptive output, LONG to the long reference
directory, MODEL and INPUT to the same pinned absolute paths. The
clock checker rejects different CPU policies and does not change them.

```bash
set -euo pipefail
k=$INKLING_GGML
export OMP_NUM_THREADS=4 OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}'
export OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for tool in adaptive context; do
    g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
        -I"$k/ggml/include" -I"$k/ggml/src" "$SRC/$tool.cpp" \
        -L"$k/build/bin" -lggml -lggml-cpu -lggml-base -o "$tool"
done
taskset -c 0-7 python3 -IBu "$SRC/check_clocks.py" ./adaptive \
    "$MODEL" "$INPUT" "$AD/b.i32" "$AD/ref_a" "$AD/ref_b" 256 xyabpuqvvquppuqvAB
mv freq full.freq
taskset -c 0-7 python3 -IBu "$SRC/check_clocks.py" ./context "$MODEL" "$LONG"
```

## Continuous history

The 2,048-position test took 288.661 seconds of forward calls. All
3,400,986 logits at the 17 checkpoints matched the independent CPU
reference bit for bit. All 578 clock samples were at the policy maxima
and the peak sampled temperature was 70.23 °C. The previous T5.13 run
took 331.239 seconds. The 12.85% difference is a historical comparison
with one run per version. The short alternating requests above provide
the stronger evidence for the gain. This is a teacher-forced sequence
with mixed batch sizes, not a 2,048-token greedy generation test.
