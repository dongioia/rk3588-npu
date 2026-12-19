# T5.24 · When to launch Mali

I kept CPU inference as the default. The best hybrid mean was
1,718.97 ms with the original K64 correction and concurrent Mali,
7.62 ms slower than the same-boot CPU control. I saw no repeatable
end-to-end win on these two questions.

In isolation the four-row correction cut mean worker reduction
from 4.44 to 3.29 ms. The projection fell from 7.29 to 6.29 ms
(13.8%). This version reached 36.00 useful GMAC/s including host
work. The best full-model prefill among hybrid runs used four-row
correction with Mali last. It still took 4.89 ms longer than CPU.

## Where the time went

I compared the four-row version with Mali first (V), after the
last Rocket output became readable (J), and after reduction (D).
From V to J, the Rocket window shrank from 47.55 to 9.86 ms and
Mali dispatch fell from 47.86 to 44.07 ms. Yet mean worker reduction
rose from 15.57 to 48.37 ms across three layers. The interval from
early launch to the up operation grew from 48.58 to 66.14 ms.
Waiting at the join cost only 0.12 ms in J. This did not make
the request faster. CPU scheduling and memory contention remain
possible explanations.

Even the largest ratio of mean Rocket window to mean prefill was
only 4.23% (S). It was 0.75% in J. Those figures are upper bounds
for these three projections, not busy counters. Single-token decode
never used Rocket. All 10,368 full-request commands hit the cache.

I would next keep the same Rocket columns, compare CPU and Mali
for the remaining columns and measure gate time with a fixed A76
thread budget. I would expand coverage only after a full layer
beats its CPU control.

## Resident requests

C is CPU only. S/F/V launch Mali first, G/H/J launch on the third
output callback and A/B/D launch after reduction. Within each set
the methods are staged K32, original K64 and four-row K64.

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Provider ms | Exposed wait ms | Mali ms | Window ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,711.35 | +0.00% | +2.35% | 1,294.38 | — | — | — | — |
| S | 1,720.24 | +0.52% | +2.89% | 1,305.30 | 75.44 | 4.90 | 48.25 | 55.22 |
| F | 1,718.97 | +0.45% | +2.81% | 1,304.31 | 72.58 | 0.67 | 47.91 | 46.31 |
| V | 1,726.49 | +0.88% | +3.26% | 1,301.45 | 66.73 | 1.24 | 47.86 | 47.55 |
| G | 1,735.84 | +1.43% | +3.82% | 1,316.67 | 69.82 | 0.12 | 44.64 | 14.66 |
| H | 1,725.15 | +0.81% | +3.18% | 1,310.32 | 67.91 | 0.12 | 43.47 | 10.53 |
| J | 1,728.28 | +0.99% | +3.37% | 1,308.53 | 61.79 | 0.12 | 44.07 | 9.86 |
| A | 1,724.92 | +0.79% | +3.16% | 1,308.90 | 38.99 | 8.74 | 40.89 | 14.21 |
| B | 1,728.71 | +1.01% | +3.39% | 1,311.68 | 38.98 | 8.57 | 41.10 | 10.00 |
| D | 1,719.80 | +0.49% | +2.86% | 1,299.26 | 30.31 | 3.04 | 41.29 | 10.01 |

| Mode | Date runs (ms) | Kernel runs (ms) |
| --- | ---: | ---: |
| C | 1,650.15, 1,654.48 | 1,769.98, 1,770.78 |
| S | 1,660.23, 1,665.31 | 1,772.96, 1,782.47 |
| F | 1,655.66, 1,660.68 | 1,777.12, 1,782.40 |
| V | 1,676.39, 1,652.45 | 1,790.05, 1,787.07 |
| G | 1,674.80, 1,678.84 | 1,785.29, 1,804.43 |
| H | 1,670.42, 1,666.18 | 1,781.24, 1,782.75 |
| J | 1,660.37, 1,671.62 | 1,793.47, 1,787.64 |
| A | 1,664.60, 1,660.30 | 1,791.52, 1,783.25 |
| B | 1,666.63, 1,670.01 | 1,777.86, 1,800.35 |
| D | 1,652.16, 1,657.73 | 1,776.17, 1,793.13 |

I used C as the same-boot control. Unmodified llama.cpp averaged
1,672.00 ms on the ordinary boot with the same warm prefix and A76
affinity. That run supplied the reference logits. Boot and thermal
history differ. I used two questions with two runs each for every
mode on the experimental boot. The second table lists every run.

## Isolated projections

| Mode | Mean ms | Median ms | Fence ms | Reduction ms | GMAC/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 8.69 | 8.18 | 4.62 | 3.68 | 26.06 |
| F | 7.29 | 7.45 | 2.55 | 4.44 | 31.05 |
| V | 6.29 | 6.31 | 2.70 | 3.29 | 36.00 |

I checked 320 token IDs and 48,619,520 float32 logits bit for bit
against the stock reference. All 5,308,416 intermediate outputs
from 36 isolated projections matched GGML, including warmup.
The 108 mixed and 36 isolated projections accounted for 432 submissions,
13,824 tasks and the same interrupt delta after excluding 141,054
qualification jobs. I recorded 491 guard checks and 71 independent
samples with both A76 clusters at 2.4 GHz and Mali and Rocket at 1 GHz.
Inference ran on CPUs 4 through 7.

## Methods

I kept the [T5.23 split](FOLD.md) on the up projections in blocks
0, 13 and 26. Each request recomputes 64 prompt tokens after a warm
prefix. On 32 rows Rocket computes 4,608 columns and Mali computes
4,352. The A76s handle gate, the other rows and single-token decode.
C uses llama.cpp with the hook disabled.

| Mali launch | K32 staged | K64 original | K64 four-row |
| --- | --- | --- | --- |
| Before Rocket | S | F | V |
| Last Rocket output ready | G | H | J |
| After CPU reduction | A | B | D |

Each Rocket worker enters the callback after its output buffer is
synchronized. In G, H and J the third arrival submits Mali. Earlier
workers can already be reducing their columns. No worker waits at a
barrier. I join the provider and check the GPU fence before merging.

For two integer dots x and y with scales a and b, Rocket returns x+y
in K64 mode. Instead of reconstructing x, I use a(x+y) + (b−a)y.
The new code loads each weight vector once for four activation rows
and uses lane SDOT to recover y. The bound 2 × 122,880 × 63 fits in
signed int32. I keep the same minimum correction and float operations.
I still recompute half the dot products on CPU.

I checked 331,776 scale pairs across the three Rocket weight banks.
Only 10,618 pairs had equal scales. None of the 82,944 four-channel
vectors had four matches. An unconditional pair sum would lose scale
information. The 128-lane grouped scheme I studied in Rockchip's Gemma
programs does not establish how to reproduce these Q4_K corrections.

## Reading the measurements

I used Vulkan timestamp queries around dispatch on the Mali compute
queue. The timer reports 64 valid bits and 41.6667 ns per tick.
The measured interval includes stalls. It does not identify their
cause. Provider time includes Rocket setup and host reduction.
Window runs from the provider call to the latest synchronized output
callback. It includes setup, scheduling and waits. It bounds possible
NPU work in these projections but cannot measure hardware utilization.
Exposed wait is the host time spent joining both paths when the graph
needs the result. These intervals overlap. The table reports their
totals over three layers, averaged across requests.

I used the [resident procedure](README.md) with
`LX_SPLIT=fence bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
I ran write with the original libraries and host and rocket with the
private backend. Host uses simulated integer output and real Mali.
I ran the device cycle before formatting the source, then rebuilt the
packaged variant and repeated host on the ordinary boot.

The [log](fence/measurements.json) uses the [T5.22 fields](TILES.md).
Each timing line gives launch index (0, 1 or 2 in table order),
Mali ms, window ms and the summed first-to-last callback gaps in ms.
I used CSFVGHJABD and its reverse on the date question, then reversed
the order of those two sequences on the kernel question. I warmed S,
F and V once per layer and rotated SFV, FVS and VSF for the isolated
measurements. Rates count useful work once and include host correction.
