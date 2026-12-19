# T5.23 · Paired Rocket sums and Mali scheduling

I cut the partial output size in half and kept the logits identical.
The isolated projection fell from 8.99 ms with staging to 7.21 ms
with paired sums. This saved 19.8% in that test. On the full model
the best hybrid mean was 8.66 ms slower than the same-boot CPU control.
I kept CPU inference as the default.

## Resident model at 32 rows

C runs on CPU. T, S and F use panels, staging and paired sums with
concurrent Mali. A, B and D run the matching methods sequentially,
Rocket first. Provider and exposed wait times cover all three layers.

| Mode | Mean ms | Range ms | vs. C | vs. stock | Prefill ms | Provider ms | Exposed wait ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,713.79 | 1,646.72–1,780.59 | +0.00% | +2.48% | 1,292.22 | — | — |
| T | 1,724.62 | 1,650.46–1,790.30 | +0.63% | +3.13% | 1,307.67 | 76.85 | 5.23 |
| S | 1,722.44 | 1,662.11–1,789.02 | +0.51% | +3.00% | 1,305.52 | 75.86 | 3.40 |
| F | 1,728.05 | 1,654.28–1,786.25 | +0.83% | +3.33% | 1,308.95 | 72.93 | 1.80 |
| A | 1,725.97 | 1,660.35–1,791.88 | +0.71% | +3.21% | 1,313.88 | 41.53 | 10.29 |
| B | 1,731.20 | 1,666.81–1,789.06 | +1.02% | +3.52% | 1,311.71 | 39.78 | 9.14 |
| D | 1,725.62 | 1,653.78–1,786.24 | +0.69% | +3.19% | 1,306.57 | 37.38 | 5.80 |

I used C as the same-boot control. Unmodified llama.cpp averaged
1,672.33 ms on the ordinary boot with the same warm prefix and A76
affinity. That run supplied the reference logits. Boot and thermal
history differ. I used two questions with two runs each for every
mode on the experimental boot. The range covers both questions.

## Isolated projections

| Mode | Mean ms | Median ms | Fence ms | Reduction ms | GMAC/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| T | 9.10 | 9.10 | 4.38 | 4.04 | 24.88 |
| S | 8.99 | 8.90 | 4.56 | 3.84 | 25.21 |
| F | 7.21 | 7.28 | 2.53 | 4.39 | 31.43 |

I checked 224 token IDs and 34,033,664 float32 logits bit for bit
against the stock reference. All 5,308,416 intermediate outputs
from 36 isolated projections matched GGML, including warmup.
The 72 mixed and 36 isolated projections accounted for 324 submissions,
12,960 tasks and the same interrupt delta after excluding 141,054
qualification jobs. I recorded 354 guard checks and 52 independent
samples with both A76 clusters at 2.4 GHz and Mali and Rocket at 1 GHz.
Inference ran on CPUs 4 through 7.

## What the overlap costs

Deferring Mali cut the paired provider time from 72.93 to 37.38 ms.
Mean worker fence wait across three layers fell from 42.83 to 8.27 ms.
But the full response saved only 2.43 ms. In the staged path, deferral
added 8.76 ms to the response. All 8,640 full-request commands hit
the cache. Submission took under 0.2 ms per worker across three layers.

I would next start Mali after the last Rocket fence and overlap it
with the A76 reduction. This would test a narrower overlap interval
without changing the original weights or the split. I have no hardware
busy counter or direct measurement of DRAM bandwidth for this run.

## How I combined two groups

I kept the [T5.22](TILES.md) split across the up projections in blocks
0, 13 and 26. Rocket handles 4,608 columns and Mali handles 4,352.
Both compute 32 rows of the 64 fresh prompt tokens. The A76s handle
gate, the other rows and single-token decoding.

For each pair of 32-lane integer dots x and y, Rocket returns x+y
in one 64-lane dot. I recompute y with SDOT on the A76s, subtract
it from the device sum and apply the original two Q4_K scales.
The largest absolute sum is bounded by 64 × 15 × 128 = 122,880,
so the subtraction is exact in signed 32-bit arithmetic. I keep
the minimum correction and order of floating-point operations.

This cuts each worker's task count from 48 to 24 in one submission.
At 32 rows the three workers produce 13.5 MiB of partials instead
of 27 MiB per projection. These are output sizes, not measured DRAM
traffic. The correction duplicates half the dot products on CPU
and uses 3.375 MiB of extra CPU weights per layer. The benchmark
keeps both device layouts resident for comparison.

I used the existing INT8 dot product. I did not replay vendor
commands. The group sizes and scale rules in Rockchip's Gemma 3
W8A8 programs differ from lxask. I did not implement their chained
post-processing.

## Reproduction

Follow the [resident procedure](README.md) with
`LX_SPLIT=fold bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
I used the original libraries for write, then the private backend
for host and rocket. The packaged build passed host on the ROCK
with Mali and simulated integer output. I ran the hardware test
before formatting the packaged source.

C uses llama.cpp with the hook disabled. T reads in panels and S
stages each panel in 8 KiB. F combines pairs. In T/S/F I launch
Mali first and allow Rocket to overlap. A/B/D apply the same three
methods but submit Mali after Rocket finishes host reduction.
The A76 gate can run during either schedule. The delay changes both
overlap and launch timing, so it cannot isolate DRAM contention.

I used CTSFABD then DBAFSTC on the date question and reversed those
two sequences on the kernel question. The [log](fold/measurements.json)
uses the [T5.22 fields](TILES.md). I warmed each isolated method
once per layer, then ran TSF, SFT and FTS. Rates count useful
model operations once, excluding duplicate CPU dots. Provider
times include CPU reduction. They cannot establish NPU utilization.
