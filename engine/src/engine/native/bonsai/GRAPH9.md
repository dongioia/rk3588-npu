# Giving Mali half the columns saved 0.67 seconds per 9B request

I tested the [new split](BALANCE.md) in the full 32-layer Bonsai 9B
graph. H beat the previous split G on all four timed pairs. It saved
0.672 s on Porto and 0.669 s on Queue on average. I would use H
for the next latency tests. M used the least process CPU time but
took 2.63 s longer than H. I kept the service defaults unchanged.

| Policy | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Original CPU dot | 16.647 | 5.252 | 21.899 | 21.893–21.907 | 66.060 | 20.302 | 86.362 |
| P · Packed CPU | 9.950 | 4.870 | 14.820 | 14.798–14.845 | 39.376 | 18.782 | 58.158 |
| G · Mali ⅓, one row | 9.035 | 4.877 | 13.912 | 13.900–13.920 | 33.297 | 18.786 | 52.084 |
| H · Mali ½, four rows | 8.367 | 4.874 | 13.242 | 13.233–13.250 | 30.571 | 18.788 | 49.358 |
| M · Mali full width, four rows | 11.006 | 4.870 | 15.876 | 15.872–15.878 | 22.369 | 18.783 | 41.152 |

Each row gives arithmetic means over four warm requests, except
for the range. Totals use unrounded times.

| ID | Prefill range s | Decode range s | CPU total range s | CPU cores prefill | CPU cores decode | Decode steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | 16.642–16.651 | 5.246–5.256 | 86.350–86.372 | 3.97 | 3.87 | 3.046 |
| P | 9.933–9.976 | 4.865–4.873 | 58.153–58.161 | 3.96 | 3.86 | 3.286 |
| G | 9.030–9.047 | 4.871–4.885 | 52.075–52.104 | 3.69 | 3.85 | 3.281 |
| H | 8.361–8.373 | 4.867–4.877 | 49.333–49.384 | 3.65 | 3.85 | 3.283 |
| M | 11.004–11.007 | 4.868–4.872 | 41.140–41.166 | 2.03 | 3.86 | 3.285 |

## Where the savings came from

Changing from G to H cut prefill time by 7.39%, combined time by
4.82% and combined CPU time by 5.23%. The combined savings ranged
from 0.650 to 0.687 s. H used 8.19% fewer CPU seconds during prefill.
The average number of busy cores changed only from 3.69 to 3.65.
Most of the CPU saving came from finishing sooner. Both GPU width
and row reuse changed together. I cannot assign separate shares
of the gain to those changes.

Against packed CPU alone, H cut elapsed time by 15.90% in prefill
and 10.65% overall. It cut process CPU time by 22.36% in prefill
and 15.13% overall. The [isolated gate](BALANCE.md) had a larger
benefit. The split touches only part of the full graph. The packed
paths all decoded 16 steps in about 4.87 s.

For a workload that needs CPU capacity during prefill, M averaged
2.03 busy cores in that phase. Against H, it used 26.83% less CPU
time in prefill and 16.63% less overall. Combined latency rose by
19.89%. I did not run a competing workload.

## Setup and measurement checks

Model open took 0.638 s. The first packed CPU prefill took 10.973 s
including 0.953 s of panel preparation. The 201 CPU panels used
2,230,124,544 bytes. Preparing the G, H and M weight banks took
2.124, 1.054 and 5.461 s once in that order. These figures exclude
queue creation. I would not infer a setup cost per column from
one pass. The three banks used 310, 465 and 930 MiB respectively.
All stayed resident together. Peak process RSS was 6,606.43 MiB
for the shared process. I did not measure separate peaks per policy.

I discarded a first series because two clock samples were 6.221 s
apart during warm-up. I moved the sample log to tmpfs and repeated
the comparison with identical executable, backend, shader and
input hashes. I checked the same two-second interval limit.
All 999 samples showed 2.4 GHz on the A76s and 1 GHz on Mali.
The longest gap was 0.5043 s or less. Peak temperature was 71.153 °C
across 505 guard samples. I verified the boot, clocks, power
settings and empty boot selector after removing the temporary model.

All 30 requests in the accepted run matched the reference, including
warmups. I compared 126,643,200 logits and 510 greedy choices.
The S path calls the original dot inside the same test backend.
The independent reference came from the unmodified build.

## What ran on the board

I used one immutable Bonsai 9B Q2_0 model, one context and four
Cortex-A76 cores on the ROCK 5B+ (RK3588, S104-P, patched v7.4-rc4).
I used the [same inputs and pinned GGML build](README.md#reproduction).
The context held 2,048 tokens. I disabled flash attention and extra
weight buffers. I cleared model memory between requests. The process
stayed on CPUs 4–7 with passive OpenMP waiting. Rocket was unloaded.

| ID | Prefill policy | GPU width per eligible matrix | Rows per invocation | Decode |
| --- | --- | ---: | ---: | --- |
| S | Original GGML dot through the test wrapper | 0 | – | Original dot |
| P | Packed A76 | 0 | – | Packed A76 |
| G | Previous A76 and Mali split | 4,096 | 1 | Packed A76 |
| H | Half of the columns on Mali | 6,144 | 4 | Packed A76 |
| M | All eligible columns on Mali | 12,288 | 4 | Packed A76 |

For G, H and M I checked 62 Vulkan calls per prefill. Each handles
the prefix of one eligible feed-forward gate or up matrix, M64
K4096 N12288. The CPU handles the remaining columns, quantization
and the rest of the graph. I checked for zero Vulkan calls during
decode and on both CPU controls. M still uses the CPU for much of
the model.

I reused the [four-row shader](BALANCE.md) with the column stride
set from the dispatch width. I validated both SPIR-V modules, the
local size of 64, NoContraction and the device limits. Each policy
keeps one reusable set of coherent Vulkan buffers. On every call
the first worker copies the prepared weight prefix and activations
into the input buffers, submits the work, computes its share of
the CPU suffix, waits for the fence and copies the result. A host
read barrier precedes the copy. The workers synchronize before
continuing. The [isolated gate](BALANCE.md) kept its GPU weights
in place between calls.

## Timing and identity

I ran Porto and Queue. Each request used 64 prompt tokens and 16
single-token forward calls. I checked the prompt IDs, all 17 greedy
choices and all 17 vectors of 248,320 finite FP32 logits against
the original GGML reference byte for byte. The check covers the
last prompt position and each generation step. I did not compare
hidden states or every prompt position.

I alternated SPGHM and MHGPS, starting Queue in reverse. I excluded
the first round per input and kept both orders on each input.
The four paired observations per policy are a small sample. I
report the combined time as the sum of prefill and decode within
each request. I excluded loading, context clearing, tokenization,
greedy selection and reference checks. This measures the model
forward calls without HTTP or streaming overhead.

I sampled CLOCK_PROCESS_CPUTIME_ID around the same calls, summing
the 16 separate decode intervals. CPU seconds sum work across
process threads. Dividing by elapsed seconds gives the average
number of busy cores charged to this process. This includes CPU
work in the Vulkan runtime. It excludes other processes and
separate kernel threads. I did not measure energy or GPU occupancy.

## Replay

Under the [board guard and build setup](PANELS.md#reproduction),
use a new private root, the pinned 9B model and the original GGML
build. From this directory run

    taskset -c 4-7 bash replay.sh oracle "$model" "$root"
    taskset -c 4-7 bash replay.sh graph9 "$model" "$root"

Run `python3 analyze_graph9.py` and `python3 test_graph9.py` to
check the [records](graph9-share.txt). Each verified row gives
input, policy, prefill and decode ms, cumulative peak RSS in KiB,
round, prefill CPU ns and decode CPU ns. Bank rows give column
count, matrix count and preparation ms. The private oracle and
model stay outside the repository.
