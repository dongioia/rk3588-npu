# Inkling command layout and register banks

I kept mixed DPU submission disabled. I can reproduce the layout
differences independently. I still lack a DPU register sample at
the start of the second submission.

## One change at a time

I rebuilt the same 18 products and 45 elementwise operations on
the ROCK 5B+ A76 cores, with Rocket unloaded under S104-P. I used
the [pinned emitter and count formulas](COMMANDS.md#what-differs-in-the-layout).
Each product has 126 words. I changed the alignment of command
starts and the position of one zero word in each elementwise command.

| Start alignment | Elementwise words | Bytes including final padding | Links off 64 bytes out of 62 | Local / Mesa amount for elementwise | Short spans under the local rule |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 61 | 40,464 | 47 | 30 / 28 | 45 |
| 16 | 62 | 40,464 | 47 | 30 / 30 | 0 |
| 64 | 61 | 41,472 | 0 | 30 / 28 | 45 |
| 64 | 62 | 41,472 | 0 | 30 / 30 | 0 |

I checked every payload against the original, every forward link,
the final seal and the gaps. A 64-byte start costs 1,008 bytes per
chain here. It leaves the encoded lengths unchanged. The product-only
control has 13 of 17 links off 64 bytes and no length disagreement.
Its [hardware counterpart C](DIGITS.md) completed successfully.

In the 62-word control I moved the trailing zero before the four
tail words. Both layouts occupy 31 pairs. The local count stays at
30. Under the local decoder, 28 would cover only 58 words and miss
the last three words of the 61-word command. I never submitted that
count or the inserted zero. I have no evidence that the hardware
would ignore a zero in that position. This test says nothing about
the correctness of Mesa's own streams.

## What the emitter writes

Each command writes 0x0e once to each of DPU and RDMA S_POINTER.
Neither clear bit is set. I found no explicit CNA or CORE pointer
write. The only DPU or RDMA offsets present exclusively in one
operation are the twelve LUT registers at 0x4100 through 0x412c.
Only products write them. Every elementwise command sets
EW_LUT_BYPASS in the [Mesa register map](https://gitlab.freedesktop.org/mesa/mesa/-/blob/dbcd637462b136eeab45e6d8b9e3afab267637ff/src/gallium/drivers/rocket/registers.xml#L623).

I simulated one bank change per pointer write, starting each unit
in either bank. Under that assumption 56 commands preserve the phase,
63 reverse it and 126 restore it. The first product writes identical
values to all common data offsets on both passes. This tests the
programmed values only. It cannot establish when a bank becomes free.
The [stored Gemma sequences](COMMANDS.md#three-different-ways-to-prepare-work)
have even lengths and different enables. I cannot transfer their
bank transitions to Inkling.

## What the hardware recorded

I decoded the [six timeout samples](timeouts.txt) from the two
[earlier boots](DIGITS.md#why-i-disabled-mixed-chains) using the
[CNA](https://gitlab.freedesktop.org/mesa/mesa/-/blob/dbcd637462b136eeab45e6d8b9e3afab267637ff/src/gallium/drivers/rocket/registers.xml#L153-168)
and [CORE](https://gitlab.freedesktop.org/mesa/mesa/-/blob/dbcd637462b136eeab45e6d8b9e3afab267637ff/src/gallium/drivers/rocket/registers.xml#L405-420)
fields. CNA and CORE agreed on each core.

| Run | Cores | POINTER bit 0 | EXECUTER bit 16 | Raw S_STATUS |
| --- | --- | ---: | ---: | ---: |
| d | 0, 1, 2 | 0 | 0 | 0 |
| e | 0, 1 | 0 | 1 | 0x0c |
| e | 2 | 0 | 0 | 0 |

Bits 2–3 of S_STATUS are reserved in that map. Both defined status
fields read zero throughout. All six TASK_STATUS samples read
0x30002. I cannot assign this value to a failing command.
[Patch 13](../../../../../kernel/patches/0013-accel-rocket-dump-the-NPU-registers-when-a-job-times.patch)
samples CNA and CORE at timeout. It omits DPU and RDMA. The two
runs also differ in destination reuse.

Before trying mixed work again, I need paired S_STATUS and S_POINTER
samples for all four units on the same core at completion and before
the next start. I would first use consecutive product-only chains,
record the job and IRQ sequence and discard pairs spanning a reset
or power transition. A fence alone cannot establish completion.

## Reproduction

Run the [guarded CPU audit](COMMANDS.md) with the same provider.
I used [this test](isolation.inc) for fresh, reused and deliberately
dirty storage. [Audit output](isolation.txt) includes the executable
digest. I repeated eight CPU comparisons with GGML, checked the
elementwise reference and exercised CPU recovery. The device ledger
stayed at zero. I collected no new inference timings.
