# Eight commands per hardware start saved 16.03 ms on the 9B gate

I kept 192 submissions and 1,536 tasks per projection. With hardware
chains, I counted **192 interrupts instead of 1,536**. The chains
won all eight timed pairs, including four in each order. Mean latency
fell by 13.30%. The packed CPU control was still 6.74 times as fast
as the chained projection. I would use chains for this experimental
Rocket gate and keep the current model routes.

| Projection | Mean ms | Median ms | Range ms | IRQs |
| --- | ---: | ---: | ---: | ---: |
| A · packed A76 | 15.51 | 15.50 | 15.45–15.58 | 0 |
| g · grouped | 120.50 | 119.96 | 109.75–130.90 | 1,536 |
| h · chained | 104.47 | 104.38 | 99.62–108.98 | 192 |
| G · grouped with clocks | 120.88 | 123.34 | 108.76–128.82 | 1,536 |
| H · chained with clocks | 108.35 | 108.66 | 101.56–113.25 | 192 |

Without the worker clocks the paired savings ranged from 3.11 to
24.74 ms, with a median of 16.69 ms. They averaged 18.32 ms on
Porto and 13.73 ms on Queue. When grouped ran first, chains saved
15.31 ms on average. When chained ran first, they saved 16.75 ms.

## Where the difference showed up

| Worker interval | Grouped mean ms | Chained mean ms |
| --- | ---: | ---: |
| Submit | 0.818 | 0.827 |
| Wait for output | 65.60 | 49.83 |

The wait shrank in every instrumented pair. I cannot attribute the
whole change to interrupt handling. The command layout, hardware
starts and completion count changed together. Adding worker clocks
shifted the grouped mean by +0.38 ms and the chained mean by +3.88 ms.
I use the uninstrumented pairs for the headline comparison.

## What I held fixed

I used the first 2,304 columns of the first Bonsai 9B feed-forward
gate on the ROCK 5B+. M64 K4096 N2304, Q2_0 weights and Q8_0 inputs,
the same [Porto and Queue snapshots](PANELS.md#reproduction), the same
resident packs and the same [contiguous A76 reduction](LANES.md).
I kept three workers with 768 columns each. The scheduler picked
the physical NPU cores. I checked the IRQs per core separately.

Each projection processes 64 blocks. Each worker submits one job
per block. Each job holds eight equal-length commands. Both paths
produce 288 MiB of logical INT32 partials per projection. I changed
how the provider lays out and links those commands and whether it
sets DRM_ROCKET_JOB_BATCHED. I included packing the command stream
and verifying the chain before each handoff in the projection time.
I kept the normal service ledger unchanged. The test links a separate
ledger that accepts exactly eight tasks and checks the requested flag.

The grouped path issues one ioctl for eight hardware starts. In the
chain path I use the same ioctl count and link the eight programs
for a single start under [patch 11](../../../../../kernel/README.md).
I require the batch parameter to be enabled in the board guard.
I read the three device interrupt counters around each projection,
outside the timer, and check the totals against the independent
guard log. I wait for each output buffer before consuming or reusing it.

## Timing and checks

I alternate A g h G H with its reverse, starting the second input
in reverse. A is the complete packed CPU control. Lowercase g and h
time grouped and chained projections without worker timers.
Uppercase G and H add clocks around submission and the output wait.
I exclude round zero on each input and retain eight runs per path.
The CPU emulation checks the arithmetic only. I compare all 147,456
FP32 values against GGML outside each projection timer on the board.

The submit interval covers the userspace submit call. The wait
interval runs from submit return through buffer preparation and
includes any descheduling. I sum each worker's 64 intervals and
average the three workers per projection. These intervals overlap.
I cannot separate queue, interrupt, fence and wakeup times on this
kernel. The [T13(a) trace](../../../../../kernel/TILE-TRACE.md)
used a different kernel and serialized INT4 jobs.

## Replay

Follow the [gate build instructions](PANELS.md#reproduction) with
a fresh output directory and use
`BONSAI_CHAIN=1 bash build_gate.sh "$root/snapshot" "$root/chain"`.
This builds and runs the CPU check. Run the device test only under
the board guard on the matching patched kernel with the batch
parameter enabled. Keep the hardware IRQ check active.

Run `python3 -B analyze_chain.py` and `python3 -B test_chain.py`
to check [the records](chain.txt). Each compare row gives input,
round, mode, elapsed ms and mismatch count. Each chain row gives
input, round, mode, submissions, tasks, three IRQ counts and three
pairs of submit and wait totals in ns. Zero pairs mean clocks off.
The ledger includes warmups and counts submissions and tasks.

## Board checks

I ran Linux v7.4-rc4 with the local patch series and restricted the
benchmark to CPUs 4–7. All 23 joint samples showed both CPU clusters
at 2.4 GHz and the NPU and Mali at 1 GHz. Mali did no inference.
I recorded a peak of 66.538 °C in 883 guard samples including service
qualification. All 50 projections matched GGML, including warmups.

Across the 40 Rocket projections I counted 7,680 submissions and
61,440 tasks. Grouped jobs accounted for 10,288, 10,232 and 10,200
IRQs across the three cores. Chained jobs accounted for 1,284,
1,280 and 1,276. The guard independently confirmed 34,560 IRQs
and the totals on each core. I verified the return to S104-P.
