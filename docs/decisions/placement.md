# Where to spend the next inference step

My [generation plan](generation.md) supersedes the earlier [request priorities](performance.md) and the work order below.

21 December 2026. I reviewed the [board results](../../README.md#models-and-performance)
through f0b90b9 on one ROCK 5B+. I ran an integer check offline.
All timings below come from earlier runs. I kept the service, kernel
and model defaults unchanged.

## 1. Inkling correctness

I completed the [two-projection check](../../kernel/diagnostics/BASE8.md)
after this review. I kept the original rationale below. I then [compared all four paths](../../engine/src/engine/native/placement/TIME8.md).
I keep A76 for latency. At nine submissions, combining the digits
on A76 beat the DPU in 32 of 32 rounds. I then [ran S9 alongside two other experts](../../engine/src/engine/native/placement/PARALLEL8.md).
With four workers I saved 29.74% CPU time and 1.62% elapsed time
in paired rounds. I keep this split experimental.

I [started a fourth expert early](../../engine/src/engine/native/placement/TAIL8.md).
It finished within S9 every time, but S9 itself took 1.80 ms longer
by paired median. I [split expert 111 by column](../../engine/src/engine/native/placement/COLUMNS8.md).
With 288 columns per worker after each of waves two and three
submitted all their jobs, I saved 10.81% group time and 19.79% CPU
time against A76 in paired rounds. I then [ran the full graph](../../engine/src/engine/native/placement/GRAPH8.md).
The three groups occupied less than 0.2% of prefill on both texts.
I saw no consistent savings. My [prefill profile](../../engine/src/engine/native/inkling/PROFILE8.md)
puts 5.83–5.84 s in IQ2_S gate/up. I would test grouped rows there
before adding IQ3_XXS banks.
Four A76 cores remain the default.

The [last mixed probe](../../kernel/diagnostics/MIXED.md) split
CNA and CORE from DPU and RDMA on all three cores after 13 products
and five adds. It returned the right values. I stopped before the
next start. That leaves the cause of the two earlier timeouts open.

I can fit the ninth block without a special tail. The
[IQ3_XXS packer](../../engine/src/engine/native/placement/accumulate.inc)
forms z = (v / 2) × odd, with |v| ≤ 62 and odd ≤ 31. So |z| ≤ 961.
Dividing by 8 toward zero gives two signed bytes, |high| ≤ 120
and |low| ≤ 7. Three doublings and one add recover 8 × high + low.
A K256 block stays within 256 × 128 × (8 × 120 + 7) = 31,686,656
in magnitude, including intermediate bounds. I would keep the
[original conversion and scale order](../../engine/src/engine/native/placement/ACCUMULATE.md#why-the-change-can-be-exact)
after the integer sum. This reasoning is specific to this projection.

I checked 63 even codes × 16 odd multipliers × 256 signed inputs
and synthetic K256 extremes and cancellations. Run
`python3 -B engine/src/engine/native/placement/test_radix.py`
from the repository root. This checks integer arithmetic and counts.
It does not execute the packer, check FP32 rounding or run Rocket.

| Proposed work per core | Products | DPU adds | Commands |
| --- | ---: | ---: | ---: |
| One block | 2 | 4 | 6 |
| Three blocks, products first | 6 | 12 | 18 |
| Nine blocks in three chains | 18 | 36 | 54 |

With the tested enables, each chain would activate CNA and CORE
six times and DPU and RDMA eighteen times. Two consecutive projections
fit the [six-chain diagnostic](../../kernel/diagnostics/README.md).
I would keep separate outputs and check successor addresses, lengths
and termination before any submission. I would compare both digit
planes and each sum against independent A76 and INT64 results.
I need all nine blocks, byte-identical GGML outputs twice, all 36
register samples including the last IRQ, and CPU recovery on rejection
and on the following call. Stop at the first discrepancy. Keep the
63-command path off. I have no evidence that the vendor uses base 8.

### What would justify timing it?

One plane across three cores is 112 × 2,304 × 4 bytes, or 0.984375 MiB.
I count logical output writes and operand reads, excluding weights,
inputs, validation and cache effects. I count a doubling as two source
operands even when both refer to the same address.

| Nine K256 blocks | Device writes | Add operands | CPU plane reads | Total plane equivalents |
| --- | ---: | ---: | ---: | ---: |
| Two products per block, ARM combines | 18 | 0 | 18 | 36 |
| Proposed base 8, DPU combines | 54 | 72 | 9 | 135 |

The proposed path halves the CPU planes but needs nine submissions
across three cores versus three for the [product chain](../../engine/src/engine/native/placement/DIGITS.md).
I would first compare it with six products per core per submission
at the same nine submissions, then with the three-submit control
and packed A76. Keep validation outside the timer. Measure exposed
wait, reduction, CPU seconds and wall time. The previous product
chain needs a 29.4% cut from 7.161 ms to tie A76 at 5.059 ms.
If both elapsed time and CPU cost lose to an existing path, stop
before a graph port. I would only test a CPU saving in the graph
when another operation can use the released workers.

## 2. Shorten the request that users actually run

| Workload | Evidence | Next decision |
| --- | --- | --- |
| lxask Q4_K_M | [91 cached IDs](../../engine/src/engine/native/placement/graph/PREFIX.md) took mean request time from 3.585 to 0.715 s. Decode barely moved. | Combine exact prefix reuse with [packed ARM](../../engine/src/engine/native/placement/graph/ARM.md). Compare all four cache and packing combinations. Include first fill, changed system text, eviction and independent sessions. Measure the hit rate that repays setup. |
| Bonsai 9B Q2_0 | [Interleaving](../../engine/src/engine/native/bonsai/runtime/LAYOUT.md) cut 16-step decode from 3.8811 to 3.1583 s. CPU rose from 10.8661 to 11.1497 s. Original order ran first. | Reverse and balance order first. With the layout fixed, measure worker arrival at the [pair barriers](../../engine/src/engine/native/bonsai/runtime/pair.inc) and fence completion. Assign fewer columns to the submitting worker only if it arrives late. |
| Bonsai 27B | The same change saved 0.1818 s over 16 steps on only two texts. | Retain a separate decision. Check resident memory and first upload before expanding the sample. Keep the existing shape selector for prefill. |
| Gemma 3 and Qwen3.5 4B Q8_0 | [Two A76 workers alongside Mali](../../engine/src/engine/native/placement/graph/STREAM.md) saved 19.75% and 21.86% of decode CPU time versus ARM. Elapsed time rose 1.93% and 2.67%. | Test three workers on the CPU suffix while the submitting thread waits. Keep the [same half split](../../engine/src/engine/native/placement/graph/split.inc), recorded commands and compact weights. Compare with two, four and ARM. Separate latency from CPU savings. |
| Inkling Unsloth and ISTA | [Routed products](../../engine/src/engine/native/placement/graph/STREAM.md) cost about 173 and 170 ms per ARM step. The mixed test covers one prefill projection. | Count expert cache hits, bytes repacked and the last worker to finish. Test the 256-row chunk with the existing cache on each file. Include misses. |
| SmolLM2 135M and 360M, Qwen2.5 0.5B | [ARM profiles](../../engine/src/engine/native/placement/graph/STREAM.md) put gate/up plus down at 4.38, 12.49 and 16.54 ms per step. The small tile regressed. | Keep one stream on ARM. First isolate scheduler cost from arithmetic by holding the chunk fixed. For independent streams, test one weight read for two rows while preserving each row's sum order. Report per-stream latency and aggregate throughput separately. |
| Qwen3.5 W4A8 service | [Shared preparation](../../engine/src/kernels/rocket_t1/W4-PLAN.md) saved under 1% on warm HTTP. T3 took longer. | Keep the standard adapter. Separate first binding, [post-cache prompt tail](../../results/auto-tail.md), W4, W8 and output head before changing programs. Require the same W4A8 reference. Q8_0 is a different model representation. |

For a single interactive request I would prioritize lxask reuse and
the 9B layout replication after the bounded DPU check. For spare CPU
capacity I would start with the three-worker split. I would use
the same two-stream test on Gemma and Qwen only for concurrent demand.
I would not delay a lone request to fill a batch.

## 3. Conditions for changing defaults

I use [paired placement checks](../../engine/src/engine/native/placement/decision.md)
per shape, cache state and model against both stock and optimized CPU.
That means at least 30 pairs in balanced blocks, a 5% phase improvement
with a positive lower bound and at most 2% regression in the other
phase and total p95, including its upper bound. CPU-saving options
stay separate. I require identical finite logits, IDs and text,
failure recovery and a verified return to the original board state.
Measure setup, prefill, decode, complete request, CPU seconds and
peak memory separately. A forward pass excludes parts of a request.

I would revisit driver scheduling only if a trace of the target
workload shows an exposed delay. On [dense Bonsai](../../engine/src/engine/native/bonsai/DENSE-TRACE.md)
the finished-fence to caller switch median was 4 µs on both paths.
The larger change came between the first kick and last hard IRQ.
That trace cannot explain Inkling timeouts. I keep
[dynamic clock protection](../../kernel/PENDING.md), teardown and
second-board qualification separate from fixed-clock performance work.
