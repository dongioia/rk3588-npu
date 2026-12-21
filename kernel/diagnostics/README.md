# RK3588 register bank diagnostic

I built [this optional patch](banks.patch) to investigate the
[second mixed submission](../../engine/src/engine/native/placement/ISOLATION.md).
I have only checked the build, CPU references and log processing.
I have no DPU or RDMA samples from this module yet. I keep it
outside the [18 patches](../README.md) I normally apply.

## Where I sample

I added two reads per unit for CNA, CORE, DPU and DPU RDMA.
I read S_STATUS followed by S_POINTER before programming the PC
and again in the IRQ thread before stopping the block. The primary
IRQ handler has already masked interrupts at that point. The job
lock and runtime power reference cover both sets of reads.

The RK3588 device tree in my build describes only PC, CNA and CORE.
With bank_diag enabled at module load, I reserve a separate 8 KiB
region at PC + 0x4000 on each core. I check the compatible string,
PC base, resource size and 4 KiB page size. A mapping conflict fails
the probe. I use the register definitions in Tomeu Vizoso's Rocket
driver and checked the [Mesa register map](https://gitlab.freedesktop.org/mesa/mesa/-/blob/dbcd637462b136eeab45e6d8b9e3afab267637ff/src/gallium/drivers/rocket/registers.xml#L744-760).
I do not write either new page.

The module logs at most six 18-task batches per core. The filter
checks length and batching only. I restrict the workload separately
to integer products. The per-core kick number includes other starts.
A reset or runtime resume changes the generation. The span covers
the reads, excluding the log write. Logging can delay submission
and fence delivery. I would not use this build for timing.

## Reproduce the offline checks

I used the [recorded kernel build](../../docs/guide/kernel-build.md)
and its matching Module.symvers. From a clean copy of the
[patched tree](../../results/kernel-series.txt), with PATCH pointing
to banks.patch and OUT to the absolute kernel object directory, I ran
the equivalent of the following commands.

    git apply --check --whitespace=error-all "$PATCH"
    git apply "$PATCH"
    work=$(mktemp -d)
    cp -R drivers/accel/rocket/. "$work/"
    make -C "$OUT" M="$work" -j4 modules

My ARM64 module for 7.4.0-rc4-npu-repo has SHA-256
56ded9c4abae8d6427786cf92f88cccf68828877184a11c590b4bd947d3c9918.
The kernel style checker reported no errors or warnings with
--no-signoff. I used Codex to prepare the diagnostic and tests.

I reran the twelve T1 CPU references for INT8 and INT4 and checked
all ten layer 0 artifacts against the archived digests. On the
ROCK 5B+ running S104-P with Rocket unloaded, I used the
[Inkling build inputs](../../engine/src/engine/native/placement/ACCUMULATE.md)
and ran the following command from the placement directory.

    INK_PRODUCT_DIAG=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY

I checked two CPU passes against GGML and exercised CPU recovery.
The device ledger stayed at zero. The [specialization](../../engine/src/engine/native/placement/products.py)
selects five product rounds and one recovery round for a future
guarded run. Each round uses three chains of 18 products with
M=112, K=256 and N=768. Mixed work remains disabled.

## Acceptance on the board

I require independent module review and a guarded qualification
before collecting product samples. The qualification checks 148 IRQs
across the twelve integer cases and three more on layer 0, with
exact partials, sums and scaled outputs. I require 18 further IRQs,
324 tasks and exact output on the product test, including fallback.

From this directory I run the decoder tests with
`python3 -B test_banks.py`. For one complete kernel log delta I use
`python3 -B banks.py LOG`. The [decoder](banks.py) requires 36 samples
and reports 15 same-core boundaries. It rejects missing edges, extra
starts, overlapping samples and generation changes. Its fixtures
are synthetic. I still need physical evidence before drawing any
conclusion about register reuse.
