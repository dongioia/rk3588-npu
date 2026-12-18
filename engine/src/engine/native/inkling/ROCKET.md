# Inkling W8 hardware microbenchmark

I compared int32 accumulators on a ROCK 5B+ running the repository
kernel and Rocket. I kept this experiment outside the production
engine. The [float replay](EXPERTS.md) already ruled out replacing
the original projection in the model.

I used the two layer 11 fixtures produced by `verify_experts.sh`.
These are separate projections with their original GGML inputs.
I padded 109 activation rows to 112 for Rocket. I used four A76
threads and NEON SDOT on the CPU for 109 rows and checked sample
entries with a scalar dot product. I compared the complete Rocket
result, including zero padding, to the CPU after every call.
The two matrices each have 2,304 output columns.

I timed one warm-up and five pairs per matrix, always CPU first.
Rocket times include the call with resident weights, activation
submission, wait and output readback. The interface does not isolate
DMA time. Both paths exclude the original conversion to W8 A8,
floating-point rescaling and routing. CPU timing includes its OpenMP
loop. One fixed shape and run order limit how far the results apply.

| Projection | K | CPU ms | Rocket ms | CPU / Rocket | Pack ms | Resident bytes | Submissions | Tasks = IRQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gate_up | 2304 | 17.432 | 1.458 | 11.96 | 6.337 | 5,406,720 | 18 | 36 |
| down | 1152 | 6.136 | 0.932 | 6.58 | 3.189 | 2,752,512 | 18 | 18 |

I verified the unchained task count against interrupts separately for
each projection and checked the total with the hardware monitor.
[Raw pairs and counters](rocket_results.json) exclude the separate
service qualification requests.

## Build and reproduction

I used the prefixed provider and submission counter from the project
build. Set OUT to the build output directory of engine/build.sh.

```bash
g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp rocket_probe.cpp \
  "$OUT/w8-ledger.o" "$OUT/libw8-provider.a" \
  -Wl,--wrap=g1w8_rocket_submit_tasks_pre -o inkprobe
```

For each of gate.bin and down.bin, use `taskset -c 4-7 ./inkprobe cpu FILE`
to check the CPU fixture. Only under an approved Rocket monitor, run
`taskset -c 4-7 ./inkprobe rocket FILE` with the same file. The probe
does not configure clocks, load modules or enforce hardware limits.

## Accounting and reuse

I excluded an earlier attempt because my check assumed one interrupt
per submission. The W8 ledger rejects nonzero flags. In this unchained
mode each task completes separately, as described in gregordinary's
[kernel patch 0011](../../../../../kernel/patches/0011-rocket-per-job-batched-submit-run-a-job-s-tasks-in-o.patch).
I required 18 submissions per projection (three workers and six calls),
one interrupt per task on the assigned CPU and no change on other CPUs.
I counted 54 W8 interrupts on top of 141,054 qualification interrupts.
I verified the total against the first and last samples and checked
the return to 200 MHz and the default kernel.

For the exported expert, CPU weight conversion took 24.55 ms for gate/up
and 12.25 ms for down. Adding packing and context creation raises
the one-time costs to 31.14 and 15.63 ms. At the observed medians it
would take about two and four identical uses respectively to recover
these costs against CPU SDOT if the CPU already had converted weights.
These are estimates for this large group. Neither the unconverted
GGML path nor batch-one generation was timed in this comparison.

I recorded 867 samples at 1 GHz with a peak of 66.538 °C in the accepted run.
