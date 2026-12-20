# How much of the gate should I give Mali?

I would start with **1,152 of 2,304 columns** for the next graph
test. At four rows per invocation, this split averaged 8.820 ms
and 31.126 ms of process CPU time. Against my previous one-row
768-column split in this run, it saved 17.54% of elapsed time and
24.58% of CPU time. It won all 24 pairs on both measures.

The lowest mean latency came at 1,088 columns. The difference was
only 0.034 ms and the order reversed in nine pairs. At 1,152 columns
I saved another 1.687 ms of CPU time on average. At 1,280 columns
I saved 54.83% of CPU time against the packed CPU control but saw
one projection take 12.113 ms. I kept it in the sample.

When I gave Mali the entire gate, the four-row shader took 15.594 ms
against 15.540 ms for A76. The GPU won three of 24 pairs. It used
0.654 ms of process CPU time, down 98.94% against A76. That path
makes sense to test when other work needs the CPU. I have yet to
measure the effect on another workload.

| ID | Rows per invocation | Mali columns | Mean wall ms | Median wall ms | Wall range ms | Mean process CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | A76 only | 0 | 15.540 | 15.503 | 15.464–16.126 | 61.445 |
| 1 | 1 | 768 | 10.696 | 10.660 | 10.628–11.319 | 41.268 |
| 2 | 2 | 768 | 10.732 | 10.709 | 10.629–11.671 | 41.263 |
| 3 | 2 | 896 | 9.892 | 9.870 | 9.783–10.950 | 37.876 |
| 4 | 2 | 960 | 9.485 | 9.471 | 9.364–10.186 | 36.186 |
| 5 | 2 | 1024 | 9.036 | 9.051 | 8.945–9.234 | 34.497 |
| 6 | 2 | 1088 | 9.740 | 9.725 | 9.441–10.631 | 32.818 |
| 7 | 2 | 1152 | 9.818 | 9.815 | 9.624–10.096 | 31.134 |
| 8 | 2 | 1280 | 11.037 | 11.011 | 10.916–11.377 | 27.760 |
| 9 | 2 | 2304 | 19.220 | 19.194 | 19.075–19.913 | 0.648 |
| 10 | 4 | 960 | 9.508 | 9.480 | 9.447–10.124 | 36.193 |
| 11 | 4 | 1024 | 9.091 | 9.062 | 9.043–9.699 | 34.496 |
| 12 | 4 | 1088 | 8.786 | 8.800 | 8.634–9.584 | 32.813 |
| 13 | 4 | 1152 | 8.820 | 8.807 | 8.631–9.021 | 31.126 |
| 14 | 4 | 1280 | 9.130 | 8.955 | 8.854–12.113 | 27.754 |
| 15 | 4 | 2304 | 15.594 | 15.570 | 15.509–15.933 | 0.654 |

## Why more columns fit

I extended the [two-row shader](pair_rows.comp) to four rows in
[the build generator](balance.py). Each invocation decodes a weight
once for four rows. It keeps four separate integer dot lanes for
each row, applies the scales in order and uses the same FP32 pairwise
sum. No intermediate dot products cross to the CPU. On the full
gate, the four-row version saved 18.87% of wall time over two rows.

At 1,152 columns, the mean time from completion of the CPU portion
to the final result fell from 1.870 ms with two rows to 0.886 ms
with four. That interval includes the fence wait and the copy. It
does not measure GPU execution in isolation. I kept the same full
weight buffer and changed dispatch width. The GPU always computes
the prefix. The four CPU workers handle the suffix.

## Scope and checks

I used the same [Porto and Queue gate snapshots](PANELS.md#reproduction),
M64 K4096 N2304, Q2_0 by Q8_0 and the packed CPU reference. I used
the ROCK 5B+ with S104-P, Rocket unloaded, passive OpenMP waiting
and CPUs 4–7. I checked A76 at 2.4 GHz and Mali at 1 GHz in ten
samples. Peak guard temperature was 60.076 °C. I checked boot,
fixture hashes, clock settings and the boot selector before and
after the run. I validated all three shaders and checked the local
size of 64, NoContraction, dispatch limits and host visibility.

I alternated ascending and descending path IDs, starting Queue
in reverse. After excluding round zero on each input I kept twelve
observations per input and path. The fastest mean saved 6.702 ms
on Porto and 6.805 ms on Queue against A76. Each projection matched
all 147,456 GGML FP32 values byte for byte, including warmups.

Wall time covers activation staging, queue submission, concurrent
CPU work, waiting and copying the GPU columns. I sampled process
CPU time around that interval. It sums threads and excludes other
processes and separate kernel threads. I excluded NaN initialization,
comparison, shader setup and packing resident weights. CPU packing
took 14.96 ms and GPU packing 3.59 ms once. These numbers cover one
projection on two snapshots. I have no new full prefill, generation,
request or energy measurements.

## Replay

From a fresh build directory under the same board guard, export K
for the pinned GGML source and set src to this benchmark directory.
Run the following with the same snapshot directory as the gate test.

    taskset -c 4-7 bash "$src/balance.sh" "$root/snapshot"

I kept the [comparison records](balance.txt). Each row lists input,
round, ID, wall ms, process CPU ns, ms to submission, ms to the end
of CPU work and mismatch count. The two intermediate timestamps
are relative to the start, even for empty portions. From this
directory run `python3 analyze_balance.py` and `python3 test_balance.py`.
