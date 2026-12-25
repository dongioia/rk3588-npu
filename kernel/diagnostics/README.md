# RK3588 register bank diagnostic

I found the same DPU and RDMA register values at the completion
of one product chain and the start of the next in all 15 same-core
pairs. I used [this optional patch](banks.patch) on one ROCK 5B+.
It stays outside my [regular patches](../README.md).

This narrows the [second submission investigation](../../engine/src/engine/native/placement/ISOLATION.md).
In a separate [mixed test](MIXED.md), I observed a bank split on
all three cores after 13 products and five adds. I still keep
the 63-command path disabled.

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
checks length and batching only. I select the workload separately. I tested products alone,
then mixed chains and [two balanced projections](BASE8.md). The per-core kick number includes other starts.
A reset or runtime resume changes the generation. The span covers
the reads, excluding the log write. Logging can delay submission
and fence delivery. I would not use this build for timing.

## Reproduce the offline checks

I used the [recorded v7.4-rc4 build](../../results/v7.4-rc4/kernel-build.txt)
and its matching Module.symvers. From a clean copy of the
[patched tree](../../results/v7.4-rc4/kernel-series.txt), with PATCH pointing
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
selects five product rounds and one recovery round. Each round uses
three chains of 18 products with M=112, K=256 and N=768.

## Board qualification

After independent review I loaded the temporary module on the
7.4.0-rc4-npu-repo test kernel. I checked the loaded build ID against
the candidate and held all three cores at 1 GHz with IRQs on CPU 7.
The CPU workers ran on cores 4–7.

| Check | Result | IRQs |
| --- | --- | ---: |
| INT8, six cases | 186 task records, zero wrong or unwritten | 74 |
| INT4, six cases | 186 task records, zero wrong or unwritten | 74 |
| Layer 0 | Partials, sums and scaled output matched CPU digests | 3 |
| Inkling products | 18 submissions, 324 tasks, six IRQs per core | 18 |

The integer probes used 1, 1, 4, 8, 21 and 27 tasks per case.
I checked the separate and both chained layouts for each length.
[Case results](qualification.csv) give dimensions and IRQ counts.
Five Inkling rounds matched GGML byte for byte. I deliberately
discarded the next result, verified CPU recovery and checked that a
further call stayed on the CPU. I checked the 200 MHz park and the
return to S104-P with Rocket unloaded.

## What persisted between jobs

I captured six starts and six threaded IRQs per core. All four units
reported S_STATUS zero at every sample. These are the raw S_POINTER
values at both ends of each IRQ-to-next-start pair.

| Core | Paired boundaries | CNA and CORE | DPU | DPU RDMA |
| --- | ---: | --- | --- | --- |
| 0 | 5 | 0x0000000e | 0x0e | 0x0e |
| 1 | 5 | 0x1000000e | 0x0e | 0x0e |
| 2 | 5 | 0x2000000e | 0x0e | 0x0e |

The first start on core 2 was kick 1. DPU and RDMA both read zero
then and 0x0e at the first IRQ. Cores 0 and 1 already had previous
work and started the test at kicks 140 and 13. I excluded all three
initial starts from the boundary comparison. Reading 0x0e leaves
POINTER and EXECUTER at zero with both ping-pong enables set.
It does not reveal the intermediate states within a chain.

I kept the [36 records](products.txt) in log order, subtracting
the first sample time from each timestamp. The eight reads took
1,750–8,459 ns per snapshot, excluding logging. I collected no
inference performance estimate from this diagnostic.

For completeness, these are the raw times for one gate/up projection
with 109 valid prefill rows. I included the first pass. The CPU column
uses the process clock. These figures include instrumentation and
exclude the recovery check. This test did not run decode or a full
request.

| Pass | Wall ms | CPU ms |
| ---: | ---: | ---: |
| 0 | 8.94062 | 17.0523 |
| 1 | 7.60593 | 13.5695 |
| 2 | 7.82176 | 14.4258 |
| 3 | 7.89818 | 14.4124 |
| 4 | 7.94631 | 14.0528 |

Run these commands in this directory to check the synthetic negative
cases and print the 60 per-unit comparisons from the board.

    python3 -B test_banks.py
    python3 -B banks.py products.txt

The [decoder](banks.py) rejects missing edges, extra starts,
overlapping samples and generation changes. See the [odd-chain test](PARITY.md) for the separate run with known intervening kicks.

## Force a job timeout

[force-timeout.c](force-timeout.c) submits jobs that enable no unit, so no completion interrupt comes. Use it to see what the driver does with a stuck job. Stop every other NPU user first.

```sh
gcc -O2 -Wall -D__user= -I /path/to/linux/include/uapi/drm kernel/diagnostics/force-timeout.c -o force-timeout
sudo modprobe rocket && ./force-timeout 4 && sudo dmesg | grep rocket
```

On 25 December, on Linux 7.4 with patches 1 to 20, each of four jobs ended after 0.5 s. The kernel log had the register dump of each and nothing else, and all three cores were powered down two seconds later. The next [service session](../../results/service-latency.md) gave the reference text. The wait on the buffer returns without an error even though the job failed. That is how the mainline interface works; patch 18 adds a wait that reports the failure.
