# How I choose a kernel for RK3588 inference

I compared archived runtime observations with the work I can reproduce
on Rocket. I use these observations to choose tests. The measurements
below belong to different models and software versions.

## Follow the operation

In the version of RKLLM 1.2.1 I examined, a graph assigned to the CPU
backend can still send matrix products to the NPU. I found separate
paths for linear layers and attention products. The linear path selects
a prepared operation by shape and partition. Each participating host
thread prepares its input, updates quantization parameters, launches
work and returns its own slice. I found a conditional wait. I cannot
infer the duration of a wait or the number of simultaneous submissions
from the call sites.

I keep a separate record for the RKNPU2 library used with Invisi.
A timing from that library cannot explain a particular RKLLM request.
I also distinguish the shape programs stored in a model from the jobs
actually executed for one prompt.

## Check the arithmetic before choosing K

In three archived program inventories I counted 357 INT8 chains with
K256 in the small model, 6,783 with K2048 in the 1B model and 12,138
with K128 in Gemma 4B. The Gemma K128 chains showed one separate DPU
program per convolution. I found no separate DPU program in the other
two groups above. Some registers persist across tasks, so absence of
a separate program cannot establish that the DPU is idle.

For [Inkling](../engine/src/engine/native/placement/ACCUMULATE.md)
I could combine eight subgroups and recover the original rounding.
For [Bonsai](../engine/src/engine/native/bonsai/PANELS.md) each block
of 64 codes meets two activation scales. The GGML reference updates
four independent FP32 lanes. Returning one integer for the whole
block loses information. I test the exact accumulator first.

## Measure the boundary

1. Measure expansion and packing separately. Count resident weight
   buffers, scales and temporary output. Report how many requests
   repay setup at the observed resident latency.
2. Measure the complete operation and the time when the last branch
   finishes. Include activation preparation, device submission, waits,
   reduction and copying. Measure prefill and decode separately.
3. Check outputs against the same reference on every branch. Test the
   actual model before promoting a projection result.
4. Distinguish submissions, hardware tasks and interrupts. In the
   [three-expert experiment](../engine/src/engine/native/placement/CONCURRENT.md)
   equal column ranges produced different counts per physical core.
   Host interval overlap cannot establish device utilization.

## Decide whether Linux needs a change

[Patch 11](README.md) already supports a chain of tasks with a single
hardware start in the local series. The pinned INT8 provider groups
tasks into a submission but disables chaining. Its ordinary path
expects one interrupt per task. The Bonsai slice used 192 submissions
and 1,536 tasks. A chain per submission could reduce completions to
192. It would still leave 288 MiB of logical partial outputs.

Before proposing another driver interface I would compare both layouts
on identical data with separate accounting for each completion mode.
I would time submission, queue delay, fence completion and the host
reduction, and verify recovery and buffer lifetime. A change to the
arithmetic or layout belongs in the inference engine. The
[driver review](STATUS.md) and [upstream review](PENDING.md) track
the remaining kernel work.

## What the BSP can tell me

I checked the [BSP job code](https://github.com/beryllium-org/linux-beryllium/blob/c0e4abe3bfdd4df1327a82b280e2ca2af39a1b5f/drivers/rknpu/rknpu_job.c).
It accepts per-core task ranges, programs a task count and can submit
another group at completion. Its elapsed time starts in software before
commit and ends in the completion path. I cannot use it as an arithmetic
unit timer. I used this source to interpret the mechanism. I have not
verified a binary match with the historical BSP module.

I recomputed two earlier single-core comparisons on the same board.
I kept the NPU program fixed within each row, used core 0 at 1 GHz,
ran the caller on CPU 4 and routed interrupts to CPU 7. The probes
differed across kernels. I did not lock CPU and DDR clocks in that
experiment. Times are means in microseconds per job.

| Program | Jobs per stack | BSP | Patched mainline | Extra time up to IRQ | Extra time after IRQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| W4-o3 | 288 | 735.365 | 849.380 | 52.260 | 61.756 |
| Prefill W4-o33 | 1440 | 253.983 | 267.709 | 5.971 | 7.755 |

The post-interrupt interval explains just over half the gap in each
row. It includes waking the caller and scheduling. I cannot transfer
these W4 costs to each INT8 task in [the Bonsai timing study](../engine/src/engine/native/bonsai/PROFILE.md).
