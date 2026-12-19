# Where should the next tensor live?

19 December 2026 · Design review before T5.29. The last validated lxask run is T5.28.

I will compare whole branches of the model before changing another NPU tile.
I consider Rocket first for dense work with many useful rows, Mali for independent
work that can keep intermediate values on the GPU, and the four A76s for short
tails, state and ordered reductions. A branch can stay on one device throughout.

## What the timings rule out

In [lxask T5.28](../../engine/src/engine/native/lxask/PAIRED.md), CPU took
1,708.80 ms and Rocket during decode took 1,792.90 ms. Even if I removed
all 84.71 ms of exposed provider time and held everything else fixed,
the request would take 1,708.19 ms. That saves 0.61 ms. A 5% reduction
would still require another 84.83 ms elsewhere.

For each of three projections, the selected 4,608 by 1,536 weights occupy
3.797 MiB in Q4_K, 6.75 MiB in the K64 INT8 bank and 54 MiB in K512.
The three K512 banks need 36 submissions per step. One useful row padded
to four returns 1.6875 MiB of partials for 18 KiB of final values per
projection. The ratio falls from 96 to 24 for 32 useful rows. These
are logical buffer sizes. Sharing the pages would still leave the A76s
to read the partials and apply the ordered scale and minimum corrections.

[Changing the Mali launch point](../../engine/src/engine/native/lxask/FENCE.md)
cut the Rocket window from 47.55 to 9.86 ms while worker reduction rose
from 15.57 to 48.37 ms. Those intervals overlap. I need separate controls
for memory contention, worker availability and time spent waiting.

| Inkling on four A76s | CPU ms/step | With Vulkan | With Vulkan and Rocket |
| --- | ---: | ---: | ---: |
| [Porto, 192 steps](../../engine/src/engine/native/inkling/A76.md) | 333.476 | 333.286 | — |
| [Queue, 192 steps](../../engine/src/engine/native/inkling/A76.md) | 337.809 | 337.181 | — |
| [Porto, 12 steps, different gate placement](../../engine/src/engine/native/inkling/JOINT.md) | 325.284 | 325.954 | 333.494 |

The two long runs saved 36 and 121 ms before roughly 202 ms of setup.
I will time cold setup and warm reuse separately. Experts accounted for
about 190 ms per step. To cut 333 ms by 5% through experts alone I need
to save about 17 ms there, including scheduling and the final reduction.

The [resident Qwen service](../../results/paired-service.md) is a useful
positive control. Rocket won all twelve pairs, but W4A8 and Q8_0 differ.
On three distinct inputs the median fell from 14.251 to 5.740 seconds
and none of the three texts matched. This comparison cannot certify
an exact device substitution.

## Memory boundaries

The [Mali queue](../../engine/src/engine/native/inkling/integer_queue.inc)
uses separate host-visible, coherent Vulkan allocations with a shader-to-host
barrier and a fence wait. Rocket maps GEM buffers through the IOMMU.
Its CPU access path synchronizes caches. A CPU pointer alone cannot
transfer ownership. I will keep the [private wait](../../kernel/README.md)
out of any shared buffer path.

I took three ideas from Apple. [MLX](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)
lets CPU and GPU use the same arrays. [Core ML states](https://developer.apple.com/videos/play/wwdc2024/10161/)
let a model keep its KV cache between calls. [Apple's ANE layout study](https://machinelearning.apple.com/research/neural-engine-transformers)
shows how a poor choice of axis can waste most of a buffer. I will keep
state with its consumer, plan around useful rows and measure every device
boundary. Apple alignment rules do not describe RK3588.

If eliminating a measured copy could change the winner, I will compare
persistent separate buffers against a one-way Rocket-to-Mali transfer
with identical layout. Check PRIME export, actual [Vulkan DMA-BUF](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_external_memory_dma_buf.html)
import support, allocation constraints, ownership and [synchronization](https://docs.kernel.org/driver-api/dma-buf.html)
independently. Require a single writer, completion of all readers before
reuse and a generation number per slot. Commit state once on success.
Keep the copy if compatibility, correctness or timing fails.

## Order of work

1. Reconstruct the dependency graph from existing records. Mark missing
   timestamps. Instrument only the gaps and check overhead against an
   uninstrumented run. Keep host wait and actual device activity separate.
2. For each branch, start at the later of device availability and the last
   required input including transfer. Add service time measured under the
   intended concurrent load. Charge each conversion once. Compare the last
   required completion for isolated, serial and concurrent paths, matching
   CPU worker counts. Add a third device only for independent work.
3. First candidate if the trace supports it is one resident Inkling expert
   on Vulkan, from gate and up through activation and down. Preserve expert
   reduction order on A76. Reject any bit mismatch. If only integer stages
   match, recalculate the cost of returning partials before proceeding.
4. Evaluate Bonsai 9B then 27B against a compatible CPU reference. Budget
   packed weights, scratch, KV and system headroom before loading. Avoid
   a full INT8 copy. Measure single-sequence decode separately from batching.
5. Compare against both resident llama.cpp and the A76 engine at verified
   maximum clocks with no A55s. Check every logit and generated token.
   Alternate ABBA and BAAB on held-out texts with fresh and reused prefixes.
   For finalists collect at least 30 pairs per scenario and report median,
   p95, paired block bootstrap intervals, peak memory and actual clocks.

My proposed default requires at least 5% lower time on the declared metric
against both controls, a 95% interval excluding zero improvement, and no
more than 2% regression in total p95 or the other phase. If uncertain I
keep the current placement. Report useful work alongside occupancy.
