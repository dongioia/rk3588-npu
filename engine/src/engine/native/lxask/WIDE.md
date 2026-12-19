# T5.20 — Wider INT8 tasks for resident lxask

I reduced the number of Rocket submissions per intermediate projection
from 15 to 3. Each submission now covers five times as many useful
integer multiply-accumulates on average. The Rocket call took 2.70 ms,
down from 6.55 ms in T5.19. The hybrid path still took longer than
llama.cpp on the full workload. I kept the four A76 cores as the default.

| Resident test | llama.cpp | Wide split | Latency change |
| --- | ---: | ---: | ---: |
| Five serial requests, mean first token | 284.87 ms | 297.54 ms | +4.45% |
| Five serial requests, mean completion | 953.45 ms | 960.30 ms | +0.72% |
| Four grouped requests, last completion | 2,072.21 ms | 2,173.54 ms | +4.89% |

I measured 1.93 requests/s on grouped CPU and 1.84 on grouped hybrid.
Compared with running the same four requests serially, grouping improved
throughput by 43.6% on CPU and 38.9% on hybrid. The CPU grouping gain
was larger. I ran two passes per mode in C, H, H, C order. Small
differences may reflect run variation.

## Time per projection

| Phase, ms | T5.19 serial | T5.20 serial | T5.20 group |
| --- | ---: | ---: | ---: |
| Prepare and launch | 0.139 | 0.137 | 0.131 |
| Rocket provider, asynchronous | 6.554 | 2.699 | 2.617 |
| Wait for both devices after CPU work | 4.639 | 0.910 | 2.125 |
| Combine partials on A76 | 2.951 | 3.095 | 3.121 |

The serial comparison uses separate boots. I changed the tile width
and command reuse together, so I cannot isolate their individual
effects. The asynchronous call overlaps CPU and GPU work. Its span
includes packing, scheduling, waits and readback. The provider covered
0.84% of measured serial time and 2.53% of grouped time. These are
upper bounds on the share of request time spent on this synchronous
Rocket work. I have no per-core hardware busy counter for this run.

Each projection produces 6,881,280 bytes of integer partials across
Mali and Rocket before the ARM reduction. That is a logical buffer
size, not a DRAM measurement. Recombining 48 planes now takes longer
than the provider call. The next experiment should reduce partials
while they are still local to the producer, preserving each pair of
group scales and the ARM accumulation order.

## Checks on the ROCK 5B+

All 416 predictions and 63,205,376 float32 logits matched their
respective stock llama.cpp references bit for bit, including warmup.
The three workers reported 10,368 register command cache hits and
zero misses during measured requests. Including warmup I counted 78
mixed projections, 234 submissions and 11,232 tasks. The interrupt
delta matched after removing 141,054 qualification interrupts.

The guard checked affinity and clocks 265 times. All 38 independent
samples reported 2.4 GHz on both Cortex-A76 clusters and 1 GHz on
Mali and Rocket. Only CPUs 4 through 7 were eligible for inference.
I used the T5.17 experimental boot and returned to the ordinary one.

## Why the previous split issued so many tasks

I traced the resident Q4_K projection to the RK3588 planner in the
pinned rocket-userspace provider. It plans small grouped INT8 tiles
with a default width of 256. The three workers each handle 1,536
channels. Each 32-element group has its own scale and minimum, so
1,536 input elements require 48 independent partials. The previous
layout cut each worker's output into six pieces.

| Per projection | T5.19 | Wide |
| --- | ---: | ---: |
| Rows × input elements × channels per task | 4 × 32 × 256 | 4 × 32 × 1,536 |
| Integer multiply-accumulates per task | 32,768 | 196,608 |
| Tasks per worker | 288 | 48 |
| Tasks per submission | 64, 64, 64, 64, 32 | 48 |
| Total submissions | 15 | 3 |
| Total tasks | 864 | 144 |
| Useful integer multiply-accumulates per submission, mean | 1,887,437 | 9,437,184 |

The 64-task cap belongs to the provider's submission buffer. T5.19
already averaged 57.6 tasks per submission. I had changed the input
rows and left the provider's output width unchanged. In a planner
probe I measured 288, 144, 96 and 48 tasks per worker at widths 256,
512, 768 and 1,536. This adapter selects the last width and checks
the actual plan before running. I kept individual task completion,
the original quantization groups and the existing interrupt checks.
The provider's results for chained INT8 jobs depend on the layout.
I did not enable chaining or change the driver.

I used Pufan Jin's [Mesa MR 47275](https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/47275)
as a reference for moving repeated work out of submission. My
implementation caches register words separately for each worker,
group and resident weight address. A hit also requires the same
input and output addresses and fixed geometry. It still performs
buffer synchronization, repacks descriptors and checks completion.
The cache assumes one model and one invocation in flight.

## Reproduction and limits

I used [the existing resident comparison](MIDDLE.md) and selected
`LX_SPLIT=wide bash build.sh "$PROMPT_RS" "$WORK"` in a fresh
directory. Use the same binary for write, host and rocket. The new
reference contains the original 68 predictions followed by 36 grouped
predictions. I compared the first 68 to the earlier reference file.
The group uses four independent sequence IDs, their common cached
prefix and separate greedy samplers. I branch from the prefix after
the serial requests. Completed sequences drop out. Fewer than four
active rows fall back to GGML during decode. This is a fixed workload
for testing the engine, not a multi-client serving interface.

In the [raw log](middle/wide.json), group rows give mode, prediction
count including end markers, mixed projection opportunities, time
to the first set of sampled tokens, elapsed time for all four and
individual completion times in milliseconds. Each profile covers the
preceding serial or grouped workload. The worker phases follow the
T5.19 order. Reuse rows give worker, cache hits and misses.

I compare the grouped run with an equally grouped llama.cpp control.
The serial comparison uses the same four questions in the original
five-question pass, which has a different cache history. The grouped
reference uses its own batch order. I checked the answer strings
against the serial suggestions, without assuming that two different
batch shapes must have identical intermediate floating-point results.

I measured the device path before folding the code into the optional
wide build. I rebuilt the packaged variant on the ROCK and verified
all 104 predictions against the same reference using Mali and the
host substitute for Rocket. I did not repeat the hardware cycle after
the build integration.
