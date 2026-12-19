# T5.25 · Who should compute the rest of the up projection?

I kept CPU inference as the default. I tested three layer positions
on two prompts. None of the six splits beat the instrumented CPU
mean for any of the six layer and prompt combinations. I left the
other layers alone.

The fastest hybrid response used 32 rows with the A76s handling the
remaining columns (N). It took 11.24 ms longer than the same-boot
CPU control. The instrumented CPU control itself took 9.47 ms longer
than that control on average. With four observations per mode I
would not attribute such small response differences to the split
alone. The layer timings explain why I stopped here.

## What changed in the three layers

* With 32 rows and the A76 remainder, up fell from 34.19 to 26.80 ms.
  Gate grew from 35.27 to 47.58 ms. The Rocket callbacks consumed
  31.65 ms of aggregate CPU time in addition to the 247.40 ms in
  the GGML workers. CPU-only GGML used 271.77 ms. The host still
  had work to do even though the final join took just 0.03 ms.
* At 64 rows, moving the remainder from Mali to the A76s reduced
  response time by 40.14 ms. Rocket ran the same columns. Its
  provider time fell from 113.53 to 58.05 ms. This comparison
  changes the schedule and memory access pattern together.
* Assigning all 64 rows and 8,960 columns to Rocket (Z) gave the
  highest useful provider rate, 26.97 GMAC/s. The three layers
  took 23.12% longer than CPU. The Rocket window covered at most
  2.35% of prefill on average in Z. I cannot infer per-core
  saturation from this interval.

I would next hand the synchronized partials to the existing A76
team after gate and compare that with reducing on separate workers.
That would test the scheduling cost at a fixed four-core budget.

## Resident requests

C disables the callback. P times the unchanged CPU graph. M/N/U
use 32 rows and X/Y/Z use 64. Within each set, Mali, A76 or a second
Rocket pass handles the remaining columns, respectively.

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Date runs ms | Kernel runs ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,704.31 | +0.00% | +1.17% | 1,292.56 | 1,648.03, 1,644.99 | 1,762.88, 1,761.35 |
| P | 1,713.78 | +0.56% | +1.73% | 1,291.36 | 1,657.74, 1,644.38 | 1,765.60, 1,787.41 |
| M | 1,717.24 | +0.76% | +1.94% | 1,298.95 | 1,664.61, 1,655.00 | 1,773.25, 1,776.11 |
| N | 1,715.55 | +0.66% | +1.84% | 1,300.42 | 1,662.24, 1,654.59 | 1,769.84, 1,775.53 |
| U | 1,724.79 | +1.20% | +2.39% | 1,302.52 | 1,660.30, 1,665.94 | 1,786.18, 1,786.75 |
| X | 1,757.40 | +3.11% | +4.32% | 1,338.90 | 1,691.61, 1,695.17 | 1,813.02, 1,829.79 |
| Y | 1,717.26 | +0.76% | +1.94% | 1,303.09 | 1,661.09, 1,657.35 | 1,781.37, 1,769.23 |
| Z | 1,738.01 | +1.98% | +3.17% | 1,322.82 | 1,676.57, 1,685.51 | 1,793.53, 1,796.43 |

I used C with the hook disabled as the same-boot control. Unmodified
llama.cpp averaged 1,684.61 ms on the ordinary boot with the same model,
warm prefix and A76 affinity. That run supplied the reference logits.
Boot and thermal history differ.

## Three full layers

I used P as the CPU timing control. Each row gives the sum across
blocks 0, 13 and 26 averaged over four requests. Gate and up are
wall times. The GGML column sums thread CPU time for gate and up
on four workers. Correction sums CPU time in the three Rocket
readback callbacks. These intervals can overlap.

| Mode | Layers ms | vs. P | Gate ms | Up ms | GGML CPU ms | Correction CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 141.64 | +0.00% | 35.27 | 34.19 | 271.77 | — |
| M | 149.34 | +5.44% | 44.90 | 31.98 | 241.98 | 35.06 |
| N | 148.61 | +4.92% | 47.58 | 26.80 | 247.40 | 31.65 |
| U | 150.37 | +6.16% | 55.89 | 22.28 | 218.02 | 63.47 |
| X | 188.81 | +33.30% | 44.83 | 71.65 | 165.58 | 121.25 |
| Y | 154.02 | +8.74% | 59.70 | 20.58 | 218.21 | 73.12 |
| Z | 174.39 | +23.12% | 59.50 | 41.62 | 150.12 | 146.46 |

Mean layer times by prompt in ms, date / kernel version.

| Mode | 0 | 13 | 26 |
| --- | ---: | ---: | ---: |
| P | 46.96 / 48.19 | 46.78 / 47.57 | 46.64 / 47.14 |
| M | 49.87 / 51.86 | 48.91 / 48.37 | 49.26 / 50.42 |
| N | 53.61 / 49.35 | 48.29 / 48.19 | 48.54 / 49.22 |
| U | 50.08 / 49.52 | 50.33 / 50.23 | 50.37 / 50.22 |
| X | 65.37 / 63.62 | 62.03 / 62.22 | 61.67 / 62.71 |
| Y | 51.93 / 51.67 | 50.35 / 50.87 | 50.36 / 52.86 |
| Z | 58.83 / 60.31 | 57.25 / 56.75 | 57.79 / 57.84 |

## Accelerator times

| Mode | Provider ms | Exposed wait ms | Mali ms | Rocket window ms | Window / prefill | Useful GMAC/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 69.26 | 0.65 | 47.97 | 45.06 | 3.47% | 9.81 |
| N | 32.51 | 0.03 | — | 9.87 | 0.76% | 20.90 |
| U | 63.99 | 0.03 | — | 20.38 | 1.56% | 20.65 |
| X | 113.53 | 70.08 | 94.73 | 75.07 | 5.61% | 11.97 |
| Y | 58.05 | 0.02 | — | 14.62 | 1.12% | 23.41 |
| Z | 97.99 | 40.94 | — | 31.08 | 2.35% | 26.97 |

I checked 256 token IDs and 38,895,616 float32 logits bit for bit
against the stock reference. Before timing I checked 2,580,480 values
from six complete up projections against GGML and 73,728 padding
values against zero. The 72 mixed projections and six warmups used
324 submissions and 7,776 tasks. The interrupt delta matched after
excluding 141,054 qualification jobs. I recorded 399 guard checks
and 59 independent samples with both A76 clusters at 2.4 GHz and
Mali and Rocket at 1 GHz. Inference ran on CPUs 4 through 7.

## Methods

I changed only the up projection in blocks 0, 13 and 26 of resident
lxask. Each prompt recomputes 64 tokens after a warm prefix. The
A76s compute gate, any remaining rows and single-token decode.
I used [T5.24](FENCE.md)'s four-row K64 correction throughout.

| Rows | First 4,608 columns | Mali remainder | A76 remainder | Second Rocket pass |
| --- | --- | --- | --- | --- |
| 32 | Rocket | M | N | U |
| 64 | Rocket | X | Y | Z |

M and X launch Mali alongside Rocket. N and Y use the same Rocket
work and slice the original Q4_K weight tensor at column 4,608.
I use the GGML CPU backend for the remaining 4,352 columns, then
copy the contiguous result into the output. This includes the cost
of the slice and copy. I keep both weight banks and the Vulkan
resources resident in all instrumented modes. N, Y, U and Z issue
no Vulkan dispatches.

U and Z run two successive banks of 4,608 columns each. I pad the
second with 256 zeros and discard them after reduction. Z assigns
all integer dots in the full 64 × 8,960 up projection to Rocket.
The A76s still quantize, recompute odd dots and apply scales and
minimum corrections. I exclude padding and repeated work when
counting useful MACs. Provider time includes both banks where used.

I time a layer from the RMS normalization immediately before
attention until the next graph node after its residual output.
Gate time includes preparing and launching the up work. Up time
includes the join, correction still pending and output merge.
I read each GGML worker's thread clock around the gate and up
operations. Waiting and scheduling affect wall time differently
from CPU time. A fixed affinity mask does not reserve a core per
thread. Four GGML workers and three reduction workers share four A76s.
I use the [same Vulkan and Rocket windows](FENCE.md) as before,
summing the two windows for a two-bank projection. These intervals
do not measure hardware utilization or DRAM bandwidth.

## Reproduction

Follow the [resident procedure](README.md) with
`LX_SPLIT=columns bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
I used write with original libraries, then host and rocket with the
private backend. Host checks simulated integer outputs with real Mali.
I ran the hardware test before formatting the source and repeated
host on the packaged build after returning to the ordinary boot.

I ran CPMNUXYZ and its reverse on the date question, then reversed
those two sequences on the kernel question. I compared the complete
logit vectors and token IDs outside the response timer. This is a
small paired experiment with two prompts, not a latency distribution.

The [log](columns/measurements.json) uses the [T5.22 profile](TILES.md).
Each layer line gives the residual node name, elapsed, gate and up
milliseconds and four thread CPU times. Timing lines give the
remainder index (0 Mali, 1 CPU, 2 Rocket), Vulkan time, Rocket
window, sum of callback arrival spreads and readback CPU time in ms.
