# Three Inkling experts on Rocket and A76

I kept this group on A76. The fastest concurrent variant F took
10.555 ms, 8.77% longer than the 9.704 ms packed CPU control C by
ratio of medians. F beat C once in 30 trials. Its p95 was 11.957 ms
against 10.147 ms. This result applies to a single group on a ROCK
5B+. It gives no full-model speed or decode rate.

## Where the time went

Running the two branches together helped every hybrid schedule.
P beat L in 30 of 30 rounds, T beat S in 29 and F beat E in 30.
Median paired reductions were 15.46%, 12.43% and 24.86%. Each pair
also improved in both trial orders.

With four CPU workers, P started the Rocket branch 2.821 ms after
quantization, compared with 0.027 ms in L. The branch itself took
about 7.8 ms in both cases. In P the CPU waited another 5.136 ms
at the end. In F, using three workers reduced the start delay to
0.727 ms and the final wait to 0.546 ms. Yet the two smaller experts
took 9.618 ms against 5.945 ms with the same team in E. These timings
cannot separate scheduling delays from shared memory contention.

I would next have the calling thread start Rocket directly while a
persistent team handles the two smaller experts. That would test the
cost of waking the dispatch worker. The decision still depends on
total time against C, including the cost of preparing weights.

| Mode | Blocks × CPU workers | Median ms | p95 ms | Prep ms | CPU ms | Rocket ms | Overlap ms | Join ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | A76 per expert | 9.739 | 10.745 | 0.357 | 9.383 | 0.000 | 0.000 | 0.000 |
| C | A76 fixed columns | 9.704 | 10.147 | 0.354 | 9.350 | 0.000 | 0.000 | 0.000 |
| L | Serial 9 × 4 | 12.877 | 13.606 | 0.351 | 4.493 | 7.866 | 0.000 | 0.000 |
| P | Concurrent 9 × 4 | 10.840 | 12.212 | 0.340 | 5.249 | 7.835 | 2.490 | 5.136 |
| S | Serial 3 × 4 | 12.753 | 16.390 | 0.361 | 4.500 | 7.773 | 0.000 | 0.000 |
| T | Concurrent 3 × 4 | 11.200 | 11.940 | 0.351 | 5.551 | 7.988 | 2.658 | 5.230 |
| E | Serial 9 × 3 | 14.393 | 15.391 | 0.362 | 5.945 | 7.942 | 0.000 | 0.000 |
| F | Concurrent 9 × 3 | 10.555 | 11.957 | 0.396 | 9.618 | 8.683 | 8.493 | 0.546 |

## Weight cost

The common expansion of all three IQ3_XXS tensors took 46.256 ms.
Packing the CPU copies took another 28.832 ms, including 10.811 ms
for the 109-row expert. For that expert I measured setup once per
layout, including context creation and packing. Both layouts use
10,616,832 signed bytes for the two K256 components before padding.
The provider reports resident weight buffers. I added 82,944 bytes
for 9 × 2,304 FP32 block scales on the CPU and kept the two smaller
CPU packs in each estimate.

| Layout | Large expert setup ms | Large weight buffer bytes | Group weights and scales in bytes | Estimated first group ms |
| --- | ---: | ---: | ---: | ---: |
| C, CPU | 10.811 | 6,054,912 | 18,164,736 | 84.79 |
| F, nine blocks | 41.542 | 10,715,136 | 22,907,904 | 116.37 |
| T, three blocks | 31.773 | 10,911,744 | 23,104,512 | 107.25 |

I estimated first use by adding common expansion, the three selected
setup times and resident median latency. This excludes file I/O and
thread startup. These are alternative weight footprints. For comparison
the benchmark holds all layouts at once. The figures exclude scratch,
intermediate buffers and original GGUF tensors. They cannot predict
process RSS or DRAM bandwidth. Neither hybrid recovers its extra setup
time at these resident medians.

## Hardware checks

All 248 groups, including the first round, matched the three GGML
fixtures byte for byte. The 186 hybrid groups issued 930 submissions
and 10,044 tasks. The three interrupt counters advanced by 3,474,
3,330 and 3,240 after qualification. The sum matches the task ledger.
Equal column ranges per worker did not produce equal interrupt counts
on the three physical cores.

All 15 joint samples showed 2.4 GHz on both A76 clusters and 1 GHz
on Rocket and Mali. The guard checked clocks and CPU affinity 22 times.
Inference ran on CPUs 4–7. Mali ran no inference. Sampling cannot establish
continuous clock residency. Across 905 service samples including
qualification, Rocket read 1 GHz and temperature peaked at 66.54 °C.
I verified the return to the regular kernel.

[Timing records](concurrent.txt) · [Analysis](analyze_concurrent.py)

## What I timed

I used the [same three routed experts](SAME.md) and their stored GGML
outputs. Each trial starts with the original activations. Four A76
threads quantize all 207 rows together. The timer stops when all three
gate/up outputs are ready. I check every valid float byte for byte
outside the timer, after filling each output with NaNs before the trial.
This covers one prefill group. It leaves out the following activation
function, the other layers and decoding.

A uses the packed CPU loop on each expert in turn. C gives each of
four threads a fixed range of columns across all three experts.
For the remaining modes I send the 109-row expert to the
[K256 provider](ACCUMULATE.md) on all three NPU cores. The A76 team
handles the 50 and 48 rows in fixed column ranges. Three or four refers
to this team alone. The dispatch thread and provider workers share
the same four A76 cores. No thread has a dedicated fifth core.

L, S and E wait for Rocket before starting the smaller experts.
P, T and F start them immediately and wait at the end. In both cases
the same persistent worker drives one request at a time. L/P and E/F
submit nine blocks per call, S/T three. Each projection needs 54 tasks.
There are three submissions per nine-block projection and nine per
three-block projection.

I reversed the order on alternate rounds and discarded the first
round from the statistics. Each p95 is the 29th lowest of 30 samples.
All branch intervals use one monotonic clock. CPU covers the packed
loop after quantization. Rocket covers input duplication, dispatch
inside the provider, waits and reduction on A76. Overlap is the
intersection of these host intervals. It cannot measure NPU occupancy.
Join measures time remaining after the CPU team finishes. I report
each median separately, so the columns need not add up.

## Reproduction

Use the [pinned sources, inputs and guards](BUNDLED.md). Run
`bash build_concurrent.sh INPUTS NEW_OUTPUT` under the CPU guard.
The two host rounds simulate integer products and verify the outputs.
For the hardware pass use OMP_NUM_THREADS=4, OMP_THREAD_LIMIT=4,
ROCKET_CPU_AFFINITY=4-7 and MESA_SHADER_CACHE_DISABLE=true. The
host simulation additionally sets explicit OpenMP places. In the
qualified Rocket session run `taskset -c 4-7 ./bundled rocket INPUTS`
from the output directory using an absolute input path. Keep the
expand_ms, pack_cpu, setup, match and ledger records in order.

Run `python3 -B analyze_concurrent.py concurrent.txt` and
`python3 -B test_concurrent.py`. Each match gives round, mode,
elapsed time, preparation end, CPU start and end, Rocket start and end,
and final wait in milliseconds. The replay checks order, intervals and
counts. Only the executable compares the output bytes.
