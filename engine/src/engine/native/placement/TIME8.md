# Inkling base 8 on three Rocket cores

I keep packed A76 for latency. The fastest Rocket path used nine
submissions and combined the product planes on the CPU. I would test
that path first when another expert can use the spare CPU time.

| Path | Submits | Tasks | IRQs | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 0 | 0 | 0 | 5.450 | 5.405–9.753 | 9.395 | 20.589 | 18.878–24.772 | 363.1 |
| S9 products | 9 | 54 | 9 | 6.303 | 5.704–7.765 | 7.541 | 9.546 | 9.098–12.623 | 153.7 |
| C3 products | 3 | 54 | 3 | 7.404 | 7.121–8.228 | 8.053 | 14.277 | 13.677–16.849 | 194.5 |
| D9 products + DPU | 9 | 162 | 9 | 9.808 | 9.249–11.718 | 11.706 | 8.289 | 7.712–10.469 | 83.9 |

Each row shows medians and ranges over 32 calls. S9, C3 and D9
are S, C and D in the log. I also compared paths within each round.
The percentages below are medians of paired ratios.

* D9 saved 13.15% CPU time against S9 but took 56.77% longer.
  It used less CPU time in 28 rounds and lost on elapsed time in
  all 32. The median paired trade was 1.249 CPU ms saved for
  3.516 ms of extra elapsed time.
* S9 beat C3 on elapsed time in 30 rounds and CPU time in all 32.
  Issuing six fewer submissions saved no work on the 54 products.
  The two paths also change batch size, buffer size and when
  reduction starts. I cannot isolate the effect of queueing.
* S9 used 53.65% less CPU time than A76 and took 13.63% longer.
  It finished first in seven of those pairs. I kept all five A76
  calls above 7 ms, which occurred in the first ten rounds.
  S9 had a lower sample p95. I would repeat the tail comparison
  on a full graph before using it for placement.
* D9 used the least CPU time. Against A76 it saved 59.31% CPU
  time and added 77.55% elapsed time.

D9 moves reconstruction onto the DPU. It halves the number of
planes read by the CPU, but adds 108 commands across the workers.
The [logical operand count](../../../../../docs/decisions/placement.md)
rises from 36 to 135 plane equivalents including intermediate
writes. That is consistent with the latency cost. I have no DRAM
counter measurement or event breakdown for this run.

## What I timed

I used one resident Inkling IQ3_XXS gate/up projection with 109
valid prefill rows padded to 112, K=2,304 and N=2,304. I kept the
same input, weights and nine K256 scales. On the NPU I used the
[same signed base-8 digits](../../../../../kernel/diagnostics/BASE8.md)
in all three paths. The [earlier product benchmark](DIGITS.md)
used base 16. I did not pool the runs.

Each worker owns 768 columns. S and D both issue three chains
per worker. Each begins with six products covering three blocks.
S reads six product planes and combines the digits on A76. D adds
twelve elementwise commands and reads the three final planes at
zero-based slots 9, 13 and 17. C issues one 18-product chain per
worker. All three apply the scales on A76 in the original order.

The clock covers activation preparation, command construction,
submission, waits, CPU reduction and output. A uses the packed ARM
path. I excluded loading, packing resident weights, clearing output
and checking results. Process CPU time sums threads and excludes
kernel work outside the process. Utilization is the median of
100 × CPU time / elapsed time for each call. One full core is 100%.

I used a ROCK 5B+ with the regular patched 7.4.0-rc4 Rocket module,
the NPU at 1 GHz, A76 workers on CPUs 4–7 at 2.4 GHz and IRQs on
CPU 7. I used no Mali compute or register tracing. This measures a
single projection. It excludes the rest of prefill, token generation
and the HTTP request.

## Checks and reproduction

I used the [same input and pinned provider](DIGITS.md) with
INKLING_GGML and ROCKET_OBJECTS set. I built the separate
[benchmark](time8.py) on the board and checked CPU emulation with
`INK_TIME8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY`.
It reuses the [balanced chain builder](mixed.h) with six resident
product descriptors per batch. Only D needs 18 output slots per
three-block batch. The CPU check alone submits no hardware work.

I ran the device phase under the board guard after integer and
layer-zero qualification. I used the [same timer boundaries](time8.inc)
for all paths. The first six calls include two consecutive D runs
and one D run in a separate context. I verified the latter, damaged
one value, rejected it and checked that CPU recomputation and the
next CPU call matched without further submissions. I excluded all
six calls and the recovery checks from the summary.

I rotated ASDC, SCAD, CDSA and DACS eight times. Each path occupied
each position eight times. I compared all 251,136 FP32 values with
GGML after every call. The [transcript](time8.txt) includes round
zero. Run `python3 -B analyze_time8.py` for the medians, ranges,
nearest-rank p95 and paired ratios and `python3 -B test_time8.py`
for validation. The p95 is the second slowest observation out of 32.

I counted 711 IRQs for the probe, including qualification calls in
round zero, and 151 for the separate [integer and layer-zero checks](../../../../../kernel/diagnostics/qualification.csv).
The probe issued 9,234 commands with 237 IRQs on each NPU core.
I verified 76 NPU clock samples at 1 GHz and 51 A76 frequency checks
during the probe. Peak temperature over the guarded run was 50.85 °C.
I verified the 200 MHz park and the return to S104-P.

Two earlier boots stopped before module load on audit message
suppression. I discarded another run after my checker incorrectly
required 237 IRQs per core. It saw 238, 237 and 236. The
[provider](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/src/rocket_prepacked_int8.c#L148-L165)
opens a file per worker. It does not request fixed NPU core placement
there. On a fresh boot I checked the exact aggregate against the
submission ledger, activity on all three cores and routing to CPU 7.
