# Inkling 2 Mini · split the fourth expert across two waves

I would take C (288 + 288 columns per worker) into a full graph test.
It beat four A76 cores in all 32 rounds and cut process CPU time by
19.79%. B had a slightly lower median time. I favor C for its lower
observed p95 and consistent wins over CPU. The data do not establish
a latency winner between the two splits. I keep A76 as the default.

## What ran

I replayed [the same four resident Inkling 2 Mini experts](TAIL8.md)
on one ROCK 5B+. The first visit to physical layer 11 of a 128-token
prompt routed 109, 50, 48 and 47 rows to experts 44, 3, 37 and 111.
Each gate/up projection uses IQ3_XXS weights with K = N = 2304.
Four A76 cores at 2.4 GHz quantize all 254 rows. A runs all four
projections on CPU. T, B and C run expert 44 on three Rocket cores at
1 GHz with [S9](TIME8.md). The caller and provider share CPUs 4–7
with the four workers. I used no Mali compute.

All four workers finish their assigned columns of experts 3 and 37
before starting 111. Each owns 576 columns of 111. T starts right away.
In B and C, the three Rocket workers each set one bit when their
second-wave submit call returns successfully. Once all three bits are
set, the CPU workers may compute their first 192 or 288 columns.
They wait for the corresponding third-wave signals before computing
the remaining 384 or 288 columns. I kept each column's arithmetic
order and scales intact. The gates track submission, not completion.

In the previous deferred run the median gap from the third submit
return in wave two to the first BO wait return in that wave was
0.974 ms. Expert 111 took 2.196 ms on A76. Simple proportional
estimates put 192 and 288 columns on either side of that gap.
I checked the actual boundaries on each worker.

I repeated ATCB, TBAC, BCTA and CABT eight times. The 32 calls per
path include quantization, scheduling, products, synchronization and
reduction. I excluded one-time packs, output poisoning and comparison.
I kept CPU weights resident. I report medians, ranges and nearest-rank
p95. Process CPU time sums all threads. CPU load is the median of
100 × CPU time / wall time per call. This is an isolated prefill
group. I measured neither generation nor a full request.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · four A76 | 12.329 | 12.120–18.782 | 15.388 | 47.983 | 47.878–48.185 | 389.0 |
| T · early start | 12.442 | 11.085–17.955 | 13.935 | 37.427 | 36.362–38.220 | 304.3 |
| B · 192 + 384 | 11.129 | 10.713–15.239 | 13.285 | 38.381 | 37.621–38.968 | 344.7 |
| C · 288 + 288 | 11.143 | 10.500–13.250 | 12.334 | 38.502 | 37.881–39.051 | 345.7 |

## Paired results

I calculated the change inside each round before taking the median.
This explains why the ordering of separate medians can differ from
the ordering by paired ratios. For the 95% intervals I resampled
eight whole four-round cycles 2,000 times with seed 3588. Positive
time savings favor the first path. CPU change is signed.

| Pair | Wall time saved | Bootstrap interval | Wins | CPU change |
| --- | ---: | ---: | ---: | ---: |
| T vs A | 2.67% | −1.89 to 6.92% | 19/32 | −21.96% |
| B vs A | 9.76% | 9.13 to 12.97% | 31/32 | −20.02% |
| C vs A | 10.81% | 9.64 to 12.60% | 32/32 | −19.79% |
| B vs T | 9.33% | 6.57 to 13.75% | 29/32 | +2.57% |
| C vs T | 7.67% | 6.48 to 11.87% | 29/32 | +2.72% |
| C vs B | 0.52% | −3.89 to 3.18% | 19/32 | <0.01% absolute |

B and C saved CPU time against A in every round. Both used more
CPU time than T by paired median. The upper bootstrap bounds for
the p95 time ratio to A were 1.028 for B and 0.947 for C. These
are single-group estimates on one route and one boot. The
[deployment checks](decision.md) still require independent prompts,
other shapes, full requests and decode checks.

## Where the time moved

| Median ms | T | B | C |
| --- | ---: | ---: | ---: |
| Start spread across the three submits in wave 2 | 0.515 | 0.169 | 0.183 |
| Wave 2 | 3.726 | 2.273 | 2.678 |
| Start spread in wave 3 | 0.037 | 0.041 | 0.031 |
| Wave 3 | 2.208 | 2.847 | 2.475 |
| Entire S9 call | 12.014 | 10.752 | 10.687 |
| First CPU portion of expert 111 | — | 1.062 | 1.435 |
| Second CPU portion | — | 1.812 | 1.437 |

Each CPU portion spans the earliest start to the latest finish.
I checked the start and resume boundaries on every worker. All four
workers finished the first portion before wave three began in 29/32
B rounds and 28/32 C rounds. Only 11 and 3 rounds respectively
finished it by the first BO wait return in wave two. Expert 111
finished by the end of S9 in 30 B rounds, 29 C rounds and all T rounds.

The second wave got shorter, while some work moved into the third.
C reduced the S9 call by 0.961 ms and the group by 0.949 ms against
T in paired medians. These host timings cannot tell how much of
the change came from scheduling or memory contention. I would test
C on real routes with a wider range of expert sizes and count how
often the last CPU portion delays the next operator.

## Checks and reproduction

I used Codex for the [column scheduler](columns8.inc), the
[benchmark](parallel8.cpp) and [analysis](analyze_columns8.py).
Before timing I checked A, T, B and C against GGML. I checked C again
on a separate instance, injected a NaN and disabled S9 on mismatch.
I verified the CPU recomputation and the following CPU call without
further submissions. This tests output rejection. It does not cover
hardware hangs. All 79,004,160 FP32 values in 135 groups matched
GGML byte for byte, including warmup and recovery.

I counted 900 completions for 100 S9 groups with 5,400 tasks plus
151 interrupts for [qualification](../../../../../kernel/diagnostics/qualification.csv)
and the layer check. I verified the return to S104-P.

With the same private INPUTS and build variables as in [TAIL8](TAIL8.md),
the first command runs CPU emulation. Emulation releases workers
after each simulated wave. Only the guarded hardware run checks
submit order. The Python commands use the [samples](columns8.txt).
They follow the TAIL8 format. B and C append the first portion width,
then four sets of start, pause, resume and finish offsets in ms,
one per worker.

```sh
INK_COLUMNS8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY
python3 -B analyze_columns8.py
python3 -B -m unittest test_columns8
```
