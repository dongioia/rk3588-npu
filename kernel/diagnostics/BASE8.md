# Two balanced Inkling projections on Rocket

On one ROCK 5B+ I ran the same projection twice on the same three
NPU cores without resetting the device between projections. Both
matched GGML byte for byte. At all 18 completion IRQs, CNA, CORE,
DPU and DPU RDMA agreed on bank zero. All eight register values
matched at the 15 same-core boundaries, including the three between
projections. I saw no generation change.

| Work per core | Products | INT32 adds | Submissions | IRQs |
| --- | ---: | ---: | ---: | ---: |
| Blocks 1–3 | 6 | 12 | 1 | 1 |
| Blocks 4–6 | 6 | 12 | 1 | 1 |
| Blocks 7–9 | 6 | 12 | 1 | 1 |
| Both projections | 36 | 72 | 6 | 6 |

Across the three cores I checked 27,869,184 INT32 values including
padding. I compared the 108 products with A76 dot products and
the 216 adds with 64-bit arithmetic. I filled every output slot
with 0xa5 before submission. For each projection I reset the block
mask and the saved planes. I reduced only the nine final device
planes per core. All 251,136 FP32 values matched on each pass.

After checking the second result I replaced one value with NaN.
I rejected that result, recomputed on CPU, cleared the output and
ran again on CPU. Both calls matched. The [probe log](base8-run.txt)
ends at 18 submissions and 324 commands. Each mask shows which
blocks passed on all three cores. The [register log](base8.txt)
uses nanoseconds relative to the first read.

I used 7.4.0-rc4-npu-repo, Rocket at 1 GHz, A76 workers on CPUs
4–7 and IRQs on CPU 7. [Qualification](qualification.csv) and
layer zero accounted for another 151 IRQs. I discarded two earlier
boots when the guard stopped on kernel audit message suppression,
once during integer qualification and once before module load.
Neither reached Inkling. I kept the checks in place for the new boot.

## How I checked the projection

I used the same resident Inkling IQ3_XXS gate/up input and weights
twice. Each of three Rocket cores handles 768 columns, with 109
valid rows padded to 112. Each product covers K256. I kept all nine
block scales and the original FP32 accumulation order.

I split the scaled code z into signed bytes with C++ division
toward zero. The low digit is z % 8 and the high digit is z / 8.
After six products I double each high result three times and add
its low result. The [bounds and traffic estimate](../../docs/decisions/placement.md)
explain why this fits three blocks into 18 commands. I used the
[existing INT32 emitter](../../engine/src/engine/native/placement/digit_chain.h)
and [gregordinary's Rocket command library](../../engine/src/engine/native/placement/COMMANDS.md).
The vendor model tables inspired the mixed test. I have no evidence
that the vendor uses these digits.

I built the [probe](../../engine/src/engine/native/placement/mixed.py)
from the placement directory with INKLING_GGML and ROCKET_OBJECTS
set as in the [product test](../../engine/src/engine/native/placement/DIGITS.md).
I ran the following command on the A76s for the CPU checks.

    INK_BASE8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY

I checked PC links, the A76 dot products and the host reconstruction
against GGML. I also changed one intermediate sum and required the
checker to reject it. This build switch only affects a fresh diagnostic
directory. I left inference defaults and the suspended 63-command
sequence unchanged.

For device use I kept the [same reviewed module](README.md) and
the board guard. The probe waits for one release byte per step.
The controller checks the preceding step's coverage, three IRQ
increments, kernel log, temperature and NPU clock before releasing
the next step. It passes the cumulative log delta to
`decode(lines, balanced_steps=n)`. This requires two samples per
core per step, consecutive kicks, stable generation, zero status,
clear POINTER and EXECUTER bits and unchanged registers from each
IRQ to the next start. The final IRQ is checked after the last step.

## What remains open

This was a guarded replay with pauses for validation. It does not
measure continuous throughput or demonstrate recovery from a kernel
fault. The [previous split](MIXED.md) did not recur here. I changed
both the digit representation and the command sequence. I cannot
attribute the earlier 63-command timeouts to bank selection alone.

I would next compare the six-product control and the balanced chain
at nine submissions per projection, then compare both with the
[three-submit product chain and packed A76](../../engine/src/engine/native/placement/DIGITS.md).
I would keep each path's numerical checks outside the timer.
