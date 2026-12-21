# Inkling 2 Mini · three resident gate/up experts

I kept four A76 cores as the default. Running [S9](TIME8.md) alongside
four CPU workers saved process CPU time in all 32 rounds. It won on
latency in 21. The paired median gain of 1.62% falls short of my
[5% criterion](decision.md).

## Work and controls

I replayed the [same three IQ3_XXS experts](CONCURRENT.md) on a ROCK 5B+
with A76 cores 4–7 at 2.4 GHz and three Rocket cores at 1 GHz.
Each projection has K = N = 2304. I used 109 rows for the largest
expert (112 with Rocket padding), 50 and 48 for the other two.
No work went to Mali. These are isolated prefill projections.
I measured neither generation nor a complete request.

All four A76 workers quantize the 207 rows first. A runs all three
experts on those workers. S runs S9 on the largest expert, then uses
four workers for the other two. T and F start those two experts in
parallel with S9, splitting columns across three or four persistent
workers. The caller and provider share the same four A76 cores.
S9 runs 54 product tasks in nine submissions and combines base-8
digits on A76 with the original scales. I left DPU accumulation off.

I repeated ASFT, STAF, TFSA, FATS eight times. Each row summarizes
32 calls. Times include quantization, dispatch, waits and reduction.
I excluded setup, output poisoning and comparison. Process CPU time
sums all threads. CPU % is the median of 100 × CPU time / elapsed time
per call. One busy core counts as 100%.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · four A76 | 10.243 | 9.986–11.397 | 11.253 | 39.609 | 39.551–39.706 | 387.1 |
| S · S9 then four A76 | 11.423 | 10.657–14.227 | 12.843 | 27.377 | 27.002–27.981 | 239.3 |
| T · S9 and three A76 | 10.941 | 10.260–11.843 | 11.653 | 27.810 | 27.146–28.409 | 253.1 |
| F · S9 and four A76 | 10.099 | 9.193–11.487 | 11.178 | 27.833 | 27.153–28.484 | 274.3 |

Relative to A, the median paired changes in elapsed time and CPU time
were +11.05% and −30.90% for S, +5.77% and −29.79% for T, and −1.62%
and −29.74% for F. F saved 11.79 CPU ms per group and beat S on
elapsed time in 31 rounds. Against A, F took 2.30% longer in ASFT
and saved 1.65%, 3.70% and 2.39% in the other orders respectively.
Each order has just eight rounds. The extra S9 setup alone took
32.60 ms once. I kept all CPU weights ready for recovery.

## Where the time went

| Median ms | Quantization | CPU expert span | S9 call | Overlap | S9 time after CPU experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.282 | 9.772 | — | — | — |
| S | 0.297 | 4.490 | 6.373 | 0 | — |
| T | 0.281 | 7.657 | 10.553 | 7.657 | 2.965 |
| F | 0.282 | 5.741 | 9.762 | 5.741 | 4.023 |

I measured overlap between the first worker start to last worker
finish and the synchronous S9 call. That call includes CPU work and
waits. These intervals cannot establish device utilization. In both
parallel runs S9 finished last in every round. Before changing the
scheduler I would split the exposed 4.02 ms in F into submission,
buffer waits and CPU reduction, then check how often other experts
can use that time on real routes.

## Checks and replay

Before timing I checked A, S, T and F against GGML. On a separate
instance I checked T, injected a NaN into its output, rejected it
and disabled offload. I checked the CPU recomputation and the next
CPU call without further submissions. This exercises result rejection.
A device hang remains untested. All 135 groups matched GGML byte
for byte across 64,385,280 FP32 values, including warmup and recovery.
I counted 900 Rocket completions for 100 S9 calls, plus 151 for
[qualification](../../../../../kernel/diagnostics/qualification.csv)
and the layer check. I verified the return to S104-P.

I used Codex to implement and check the [benchmark](parallel8.cpp).
With INKLING_GGML and ROCKET_OBJECTS set as in the
[build script](build_accumulate.sh), the first command builds and
runs CPU emulation on the board. INPUTS holds the private npu.routed,
gpu.routed and cpu.routed files. I ran hardware only under the board
guard. The last two commands check the [recorded samples](parallel8.txt)
without weights or hardware.

```sh
INK_PARALLEL8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY
python3 -B analyze_parallel8.py
python3 -B -m unittest test_parallel8
```
