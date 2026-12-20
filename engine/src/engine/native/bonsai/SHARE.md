# How much CPU time can I save on the resident gate?

I got the shortest latency by giving 768 columns to Mali and 1,536
to the four A76s. This cut wall time by **29.35%** and process CPU
time by **32.76%** against the packed CPU control. It won all eight
timed pairs. I would test a wider GPU slice with the two-row shader.

| Path | Mali columns | Rocket columns | Rocket partials | Mean wall ms | Wall range ms | Mean CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · packed A76 | 0 | 0 | 0 | 15.74 | 15.65–16.11 | 61.74 |
| V · Mali, one row | 2304 | 0 | 0 | 28.81 | 28.17–29.45 | 0.67 |
| D · Mali, two rows | 2304 | 0 | 0 | 19.19 | 19.14–19.24 | 0.66 |
| C · Mali and A76 | 768 | 0 | 0 | 11.12 | 10.70–11.69 | 41.51 |
| R · Rocket chains | 0 | 2304 | 288 MiB | 110.13 | 105.83–114.55 | 165.09 |
| S · Mali then Rocket | 1728 | 576 | 72 MiB | 50.87 | 46.84–55.91 | 42.18 |
| P · Mali with Rocket | 1728 | 576 | 72 MiB | 37.23 | 34.63–39.19 | 42.97 |
| X · Mali with Rocket | 2112 | 192 | 24 MiB | 19.83 | 17.95–22.71 | 24.36 |

Mali uses two rows per invocation except in V. On the full slice
the two-row shader saved 33.41% of wall time over V. It left just
0.66 ms of process CPU time per call but took 3.45 ms longer than A.

At 576 Rocket columns, overlapping devices saved 13.65 ms on average
against serial execution. At 192 columns I cut Rocket partials by
11/12 against R. X took 85.25% less CPU time than R. It beat D in
four of eight pairs, with a slightly lower median (19.13 vs 19.18 ms)
but a higher mean and much more CPU work. I see no reason to add
Rocket to this model path yet. These timings cover one prefill
projection. I have no new generation or full request measurements.

## How I split the work

I kept the [same resident first feed-forward gate](CHAIN.md) from
Bonsai 9B on my ROCK 5B+. Each call produces 64 × 2,304 FP32 values
with K4096, Q2_0 weights and Q8_0 inputs. I split the output columns.
Each device computes the entire dot product for its columns, including
both scales and all four lanes in the [original order](BOUNDARY.md).
I avoided a cross-device sum. Mali writes final floats directly in
its coherent output buffer. I copy its prefix after the host barrier
and fence. The CPU or the Rocket workers write the remaining columns.

I changed the Mali shader to reuse each decoded weight across two
rows. The same 64-thread workgroup now handles twice as many outputs.
I halved the number of workgroups in Y, from 64 to 32. I kept the
integer products, per-half FP32 updates and final pairwise sum.
The number of mathematical products stays fixed. I validated both
SPIR-V modules and checked NoContraction and the workgroup limits.

For Rocket I used three workers, eight linked
programs per submit and 64 blocks. Each worker handles 768, 192
or 64 columns. The eight programs produce two halves times four
lanes of INT32 partials. I count 64 × 8 × 64 × 4 bytes per Rocket
column. Narrowing the slice cuts the work in each program and the
number of partials that the A76s reduce. It leaves 192 submissions,
1,536 tasks and 192 IRQs per projection. I checked the per-core
counts against the guard. These are logical bytes. I did not measure
DRAM traffic or GPU occupancy.

## What the timers cover

I alternated A V D C R S P X and its reverse, starting Queue in
reverse. I discarded round zero on each input and kept four rounds
each on Porto and Queue. I compared all outputs to GGML outside
the timers, including warmups. I timed input preparation through
the final result, including submission, waits, CPU work and copying
the GPU prefix. Weight packs, pipelines and command buffers were
already resident. I excluded NaN initialization and IRQ accounting.

I used CLOCK_PROCESS_CPUTIME_ID around the wall timer with passive
OpenMP waiting. CPU time sums the benchmark threads including
driver work charged to them. It can exceed wall time. It excludes
other processes and separate kernel threads. I did not measure
system-wide CPU utilization, energy or full model latency.

## Replay

Follow the [gate build instructions](PANELS.md#reproduction) and
run the host check in a fresh directory with
`BONSAI_SHARE=1 bash build_gate.sh "$root/snapshot" "$root/share"`.
The host check uses real Mali and emulates the Rocket dots on CPU.
The device test requires the [same guarded setup](CHAIN.md#replay)
with batch support. Set OMP_WAIT_POLICY=PASSIVE for both passes.
Use the same guarded runner with the new binary and its matching
ledger counts. Keep the CPU reference and compare every output.

Run `python3 analyze_share.py` and `python3 test_share.py` for the
[records](share.txt). Compare rows contain the input, round, path,
wall ms, mismatch count and process CPU ns. Chain rows follow the
[chain format](CHAIN.md#replay) with worker clocks off. The final
ledger counts jobs and tasks including warmups.

## Board and checks

I ran patched v7.4-rc4 on CPUs 4–7. All 15 joint samples showed
both A76 clusters at 2.4 GHz and Mali and Rocket at 1 GHz. Peak
temperature across 870 guard samples including qualification was
67.461 °C. All 80 projections matched GGML byte for byte. I counted
7,680 IRQs across the three cores (2,578, 2,558 and 2,544).
I verified the return to S104-P with Rocket unloaded.

Setup took 15.23 ms for CPU panels, 3.88 ms for GPU weight packing
and 123.12 ms for Rocket including context and all three pack sizes.
The respective packed weight counts were 2,654,208, 2,949,120 and
69,206,016 bytes. These counts exclude scratch and allocator overhead.
