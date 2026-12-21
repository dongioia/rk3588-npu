# Mixed chains on RK3588

I saw the four units finish on different register banks on all three
cores. The last chain returned the right numbers. I stopped at its
IRQ, so I have no measurement of a subsequent start from that state.

I kept the length at 18 commands per core. Each product used enable
0x1d. Each elementwise INT32 add used 0x18. The table shows bit 16
(EXECUTER) of S_POINTER at the threaded IRQ.

| Products then adds | Chains per core | IRQ samples | CNA | CORE | DPU | DPU RDMA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 + 0 | 1 | 3 | 0 | 0 | 0 | 0 |
| 8 + 10 | 4 | 12 | 0 | 0 | 0 | 0 |
| 13 + 5 | 1 | 3 | 1 | 1 | 0 | 0 |

All four bits were clear at every start. The eight register reads
matched across all 15 IRQ-to-next-start pairs on the same core.
At the final IRQ, raw S_STATUS was 0x0c for CNA and CORE and zero
for DPU and RDMA. I leave reserved bits uninterpreted.

The [product control](PARITY.md) switched all four units together
after 17 products. The mixed readings fit a switch per enabled unit.
An even command count alone does not ensure the banks agree.
I changed the product count and add count together. These samples
cannot identify which command switched a bank or explain the
[earlier timeouts](../../engine/src/engine/native/placement/ISOLATION.md).
Those chains interleaved two products and five adds nine times.
I kept that 63-command path disabled. For repeated projections I
would first pair the five-add groups and check the last block separately.

## Correctness

I tested one resident Inkling IQ3_XXS gate/up projection on a ROCK
5B+ with the [reviewed diagnostic](README.md), 7.4.0-rc4-npu-repo,
NPU at 1 GHz, workers on CPUs 4–7 and interrupts on CPU 7.
[Qualification](qualification.csv) and layer zero accounted for
151 IRQs. I counted six more on each core.

Each product used M=112, K=256 and N=768. I filled the output slots
with 0xa5 and gave each command its own destination. The first
four mixed chains each reconstructed two blocks. The last handled
block nine. Four doublings and one add give 16 × high + low.
I included extra products to hold the length fixed.

I checked 27,869,184 INT32 values including padding from 189 products
and 135 adds against A76 products and 64-bit arithmetic. I reduced
the nine device results per core with the original scales. All
251,136 FP32 values (109 × 2,304) matched GGML byte for byte.
I then disabled device use, cleared the result and verified the CPU
fallback. The ledger stayed at 18 submissions and 324 commands.
This is a correctness test. I collected no inference timings.

## Reproduction

I used the [same provider and input setup](../../engine/src/engine/native/placement/DIGITS.md)
and [gregordinary's Rocket library](../../engine/src/engine/native/placement/COMMANDS.md).
The [probe](../../engine/src/engine/native/placement/mixed.py)
reuses the existing INT32 emitter. The vendor command sequences
use a different product enable. I drew no conclusions about their
execution on this board.

From the placement directory, with INKLING_GGML and ROCKET_OBJECTS
set, I built and ran the CPU checks with
`INK_MIX_DIAG=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY`.
They include a corrupted add result that the checker must reject.
I ran the device phase only under the board guard and returned to
the regular kernel immediately afterwards.

I saved [all 36 reads](mixed.txt) with time relative to the first
read. From this directory I ran `python3 -B banks.py mixed.txt`
and `python3 -B -m unittest test_banks test_mixed`. The latter
also checks the final IRQ, which has no following start.
