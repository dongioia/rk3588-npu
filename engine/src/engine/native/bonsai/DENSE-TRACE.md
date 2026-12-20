# Where the hardware chains saved time

I matched all 7,680 traced Rocket jobs on the [resident Bonsai 9B
gate](CHAIN.md). The largest change came between the first kick and
the last hard IRQ. That interval fell by **413 µs per job** on average.
Seven intermediate IRQs and restarts accounted for 120 µs of the
grouped interval. The other 293 µs came from shorter combined kick
to IRQ intervals. Those intervals include interrupt delivery. I cannot
separate device execution from delivery latency with these events.

## From queue to caller

I measured microseconds per job with tracing on and worker clocks off.
Each column covers 1,536 jobs across eight projections. The three
workers overlap, so adding their times would overstate wall time.

| Interval | Grouped mean | Chained mean | Grouped median | Chained median |
| --- | ---: | ---: | ---: | ---: |
| Queue to scheduler run | 126.28 | 123.16 | 123 | 122 |
| Run to first kick | 15.20 | 14.34 | 8 | 9 |
| First kick to last hard IRQ | 988.07 | 575.16 | 1074 | 579 |
| Last hard IRQ to IRQ thread | 12.11 | 22.52 | 7 | 24 |
| IRQ thread to hardware fence | 1.21 | 1.29 | 1 | 1 |
| Hardware to finished fence | 1.22 | 1.10 | 1 | 1 |
| Finished fence to sched_waking | 0.53 | 0.51 | 1 | 0 |
| Waking to switch into caller | 6.86 | 6.41 | 3 | 3 |
| Switch to fence wait end | 1.26 | 1.11 | 1 | 1 |

The grouped kick interval includes 867.77 µs from eight kicks to
their IRQs, 99.08 µs to enter seven intermediate IRQ threads and
21.23 µs from those threads to the next kicks. The chain uses one
kick. Its final IRQ to finished fence took longer, 24.92 µs against
14.54 µs. Queue to finished fence averaged 737.57 versus 1,144.09 µs.

From finished fence to switch I measured a median of 4 µs and a
90th percentile of 5 µs on both paths. The maxima reached 2,832 µs
grouped and 1,886 µs chained. With worker clocks the same median and
p90 held, but the means rose to 10.71 and 22.24 µs. I kept those
outliers. The switch marks the caller running again in the kernel.
The wait end still precedes return to userspace. Tracefs prints
whole microseconds, so a zero does not establish zero latency.

## How much the measurement changed

I ran the same binary twice on the tracing kernel, first with events
off, then on. I alternated the order within each pass as in the
[original comparison](CHAIN.md#timing-and-checks). Each cell gives
mean projection time in ms and the range across four retained rounds
each on Porto and Queue. I excluded round zero for each input.

| Path | Events off | Events on |
| --- | ---: | ---: |
| A · packed A76 | 15.81 (15.28–18.95) | 15.45 (15.38–15.52) |
| g · grouped | 149.06 (141.52–157.33) | 152.44 (144.46–163.15) |
| h · chained | 123.80 (119.18–128.78) | 131.40 (126.36–136.89) |
| G · grouped with worker clocks | 149.29 (137.84–158.93) | 149.18 (141.56–163.63) |
| H · chained with worker clocks | 123.85 (119.02–127.79) | 129.90 (125.83–134.77) |

Chains won all eight g/h pairs in each pass. The mean paired saving
fell from 25.27 to 21.04 ms. Fixed pass order leaves the cost of
tracing confounded with drift. I keep the earlier build's timings
separate. I would target the work between kicks and IRQs before
changing wakeup policy. The packed CPU path still wins.

## Checks and replay

I used the ROCK 5B+ and the [T13(a) tracing build](../../../../../kernel/TILE-TRACE.md)
with tracefs alone. I kept CPUs 4–7 at 2.4 GHz, stock state1 and
Rocket IRQs on CPU 7. All 35 and 37 samples showed the NPU and
Mali at 1 GHz. Mali did no inference. Peak sampled temperature
was 52.692 °C. I checked CPU emulation before loading Rocket.
All 100 projections including warmups matched GGML byte for byte
on 147,456 FP32 values each. I checked the guard's restore record,
booted S104-P and verified removal of the temporary slot and modules.

I used the [same build and inputs](CHAIN.md) as commit 2c40fa0,
192 submits of eight tasks each, M64 K4096 N2304 and resident packs.
Each pass had 61,440 tasks and 34,560 IRQs. I checked the per-core
counts against the board counters. Tracefs reported no drops or
overruns. I used the mono clock, DRM scheduler queue, run and done,
DMA fence signal and wait start/end, Rocket kick, hard and threaded
IRQ, sched_waking for loop and sched_switch to or from loop.

The [reader](analyze_dense_trace.py) joins scheduler fences by context
and sequence, then checks core order, dispatch thread, task index,
hardware fence and IRQ order. It matches the caller and signaling
thread inside each fence wait. I excluded nine unrelated scheduler
jobs by ring. The [aggregates](dense-trace.json) include both worker
clock settings and nearest-rank p90. The event counts include all
devices. I keep the system trace private.

For a new capture, put the tracefs text in trace.txt and the chain,
compare and ledger lines from each pass in off.txt and on.txt in
one directory. Run this from the benchmark directory.

    python3 analyze_dense_trace.py CAPTURE_DIRECTORY
