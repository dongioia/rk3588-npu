# Odd product chains on RK3588

I reproduced the CNA and CORE register pattern from two of the
[timeout samples](../../engine/src/engine/native/placement/timeouts.txt)
during successful product chains. A single intervening chain of 17
products changed EXECUTER on all three cores. Two consecutive chains
of 17 brought it back to its starting value.

| Intervening 17-product chains | Same-core comparisons | EXECUTER changes | Direction |
| ---: | ---: | ---: | --- |
| 0 | 6 | 0 | 0 to 0 |
| 1 | 6 | 6 | Three each way |
| 2 | 3 | 0 | 1 to 1 |

CNA, CORE, DPU and DPU RDMA agreed on each transition. With EXECUTER
clear, raw S_STATUS was zero. With EXECUTER set, it was 0x0c.
Bits 2–3 are reserved in the [register map](https://gitlab.freedesktop.org/mesa/mesa/-/blob/cc8898bac5ce2b0b91cb58635e05c43dcb57d155/src/gallium/drivers/rocket/registers.xml#L455-470).
Both defined status fields and POINTER bit 0 stayed zero. I saw
DPU and RDMA S_POINTER alternate between 0x0e and 0x1000e.

## What I measured

I used the [same reviewed module](README.md) on a ROCK 5B+ running
7.4.0-rc4-npu-repo at 1 GHz NPU, CPU workers 4–7 and IRQs on CPU 7.
I repeated the [integer checks](qualification.csv) and layer 0
qualification before testing Inkling IQ3_XXS. I counted 151 IRQs
for qualification and another 30 for products.

Each core ran 18, 18, 17, 18, 17, 17, 18, 17, 18 and 18 products
in that order. The last chain tested CPU recovery. The module
samples only 18-task chains. I compared their threaded IRQ samples
with the next recorded starts on that core. I required kick deltas
of 1, 2, 3, 2 and 1 and a constant reset and power generation.
I have no direct sample of an odd chain's IRQ.

I used M=112, K=256 and N=768 per product. The
[fixture](../../engine/src/engine/native/placement/parity.py) fills
all output slots with 0xa5 before each submission. It checks every
returned INT32 against an A76 reference and verifies the omitted slot
stays untouched. For the shorter chain only, I supplied the missing
high digit from the CPU reference before reduction. All 45,416,448
INT32 values from 528 products matched, including padding. Nine
projections matched GGML byte for byte. I deliberately discarded
the final result and verified CPU recovery and the subsequent CPU call.

The [36 samples](parity.txt) use time relative to the first read.
I ran the following checks from this directory. The default decoder
still rejects intervening kicks.

    python3 -B test_banks.py
    python3 -B banks.py --parity parity.txt

To build the CPU control with the [existing inputs](../../engine/src/engine/native/placement/ACCUMULATE.md),
run this in the placement directory under the board guard.

    INK_PARITY=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY

## Limits

This tests products on one board. In the failing mixed stream, 18
products and 45 elementwise operations use different unit enables.
A relative phase difference between units remains possible. I would
check the enable sequence and the last confirmed completion before
changing any pointer clear bits. I kept mixed work disabled.

The raw times below include output poisoning, full validation and
logging for a gate/up projection with 109 valid prefill rows. The
shorter path also copies the reference plane. I did not measure
decode or a complete request. I kept these times out of the
performance comparison.

| Round | Products per core | Wall ms | Process CPU ms |
| ---: | ---: | ---: | ---: |
| 0 | 18 | 16.7037 | 29.1882 |
| 1 | 18 | 10.2256 | 22.68 |
| 2 | 17 | 10.974 | 25.9376 |
| 3 | 18 | 9.92193 | 22.0617 |
| 4 | 17 | 12.008 | 26.2033 |
| 5 | 17 | 12.6368 | 27.1667 |
| 6 | 18 | 10.633 | 23.8986 |
| 7 | 17 | 12.5149 | 26.7727 |
| 8 | 18 | 10.099 | 22.4738 |
