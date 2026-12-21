# Rocket command buffers on RK3588

I found a reproducible difference between the first and second
[Inkling mixed chains](DIGITS.md#why-i-disabled-mixed-chains).
After other work used the same command space, 20 of the 45 padding
words contained earlier data. All 63 active command streams and
all 62 links still matched. I now clear the unused word at the end
of each odd-length command in the offline builder.

I ran the emitter on the ROCK 5B+ A76 cores under S104-P with Rocket
unloaded. I used synthetic addresses. I did not submit these commands.
I cannot tell whether the NPU interpreted any padding in the two
earlier timeouts. I keep mixed submission disabled and retain the
packed CPU path. No inference performance figures change here.

## Three different ways to prepare work

| Source | Scheduling and links | DPU arithmetic |
| --- | --- | --- |
| Mesa Rocket | One job with several tasks for CBUF weight reuse, otherwise one job per task. Multiple jobs share a submit ioctl. | The standalone add path accepts unsigned byte inputs and uses fixed-point rescaling. |
| Gemma 4B model for the vendor runtime | 12,138 stored sequences alternate convolution and DPU commands. All 667,590 forward link values in that subset are multiples of 64 bytes. | Separate DPU enables follow each convolution. This does not identify a particular reduction or its rounding. |
| Inkling fixture | Three chained jobs, one per worker, each with 18 products. The offline mixed version adds 45 elementwise operations per chain. | I reconstruct each integer block with four doublings and one addition. A76 applies the original FP32 scales. |

I checked Mesa at 9232a22c366f. Its [task splitter](https://gitlab.freedesktop.org/mesa/mesa/-/blob/9232a22c366f483f35239a3284b7daaa4e63b2d6/src/gallium/drivers/rocket/rkt_task.c#L162-185)
chooses when to reuse weights. Its [submit loop](https://gitlab.freedesktop.org/mesa/mesa/-/blob/9232a22c366f483f35239a3284b7daaa4e63b2d6/src/gallium/drivers/rocket/rkt_ml.c#L451-525)
does not request the local batched flag. The [upstream job path](https://github.com/torvalds/linux/blob/64d0b2eb8742862beb59c400a33fafcf924f1165/drivers/accel/rocket/rocket_job.c#L155-L175)
starts one task at a time. My [local patch 11](../../../../../kernel/README.md)
can start a whole chain. Counting ioctls alone misses that distinction.

Mesa [checks the add inputs](https://gitlab.freedesktop.org/mesa/mesa/-/blob/9232a22c366f483f35239a3284b7daaa4e63b2d6/src/gallium/drivers/rocket/rkt_ml.c#L269-285)
and [converts the scales](https://gitlab.freedesktop.org/mesa/mesa/-/blob/9232a22c366f483f35239a3284b7daaa4e63b2d6/src/gallium/drivers/rocket/rkt_regcmd.c#L521-621).
Using that operator directly would change the contract of the INT32
reference. I did not benchmark Mesa or compare its speed with mine.

I counted command tails in the same private Gemma W8A8 group-128
model used for the [runtime review](../../../../../kernel/RUNTIME.md).
The alternating sequences contain 32, 40 or 160 commands. Their
convolution enable is 0x0d and the DPU enable is 0x18. My emitter
uses 0x1d and 0x18 respectively. Many stored commands omit settings
written by an earlier command. I cannot infer live addresses or
a reset between invocations from these tables. I copied no vendor
programs into the emitter.

## What differs in the layout

The [Mesa builder](https://gitlab.freedesktop.org/mesa/mesa/-/blob/9232a22c366f483f35239a3284b7daaa4e63b2d6/src/gallium/drivers/rocket/rkt_ml.c#L114-153)
aligns successive starts to 64 bytes. The [pinned Rocket library](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/src/rocket_chain.c#L68-L76)
aligns to 16. I evaluated both length formulas on my own command
sizes. These are counts of 64-bit words and encoded values for the
next command, separate from the first hardware launch.

| Next command | Words | Mesa formula | Local formula | Local links to this type in mixed chain |
| --- | ---: | ---: | ---: | ---: |
| Product | 126 | 62 | 62 | 17 |
| Elementwise addition | 61 | 28 | 30 | 45 |

I did not substitute Mesa's count. The two emitters need not lay
out the same payload. Of the 62 mixed links, 47 miss 64-byte
alignment. So do 13 of the 17 product-only links on the path
that ran successfully. Alignment alone cannot distinguish the two
outcomes. Both local command types set the DPU and RDMA pointers
to 14. This tells me what the emitter writes, not the hardware
state on entry.

## Regression test

I generated the mixed chain, overwrote its buffer with grouped
and then chained products, and generated the mixed chain again.
I also filled the entire buffer with nonzero bytes before building.
The old header came from 3cae277. I compared the declared command
words and then the full pairs.

| Initial storage | Nonzero padding before | After |
| --- | ---: | ---: |
| Zeroed | 0 | 0 |
| Reused | 20 | 0 |
| Filled with 0xa5 | 45 | 0 |

I changed a single padding word after the check. The link verifier
accepted the chain and the padding check detected the change.
I also reran eight CPU comparisons against GGML, the elementwise
reference and CPU recovery with zero device submissions.

With the [same provider objects](ACCUMULATE.md), run these commands
from this directory on the A76 cluster under the board guard.
ROCKET_OBJECTS points to the pinned archive and symbol map.

    taskset -c 4-7 bash audit_commands.sh NEW_DIRECTORY
    INK_DIGIT_CHAIN=1 bash build_accumulate.sh INPUTS ANOTHER_DIRECTORY

[Audit output](command_audit.txt) · [Test source](command_audit.c)

Before another mixed submission I would check the active register
groups across consecutive calls and distinguish a stalled command
from a lost completion. I have no hardware evidence that clearing
the padding resolves either failure.
