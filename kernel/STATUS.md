# RK3588 kernel qualification

[Separate Panthor and GPU clock experiment](GPU-SCMI.md)

I use a patched upstream kernel. Linux documents the [Rocket driver](https://docs.kernel.org/accel/rocket/index.html)
for RK3588. It powers the NPU, maps buffers and submits work. The
userspace runtime handles the model and its operations. My engine
calls Rocket directly.

[How I use runtime observations to choose between engine and driver changes](RUNTIME.md)

## Which kernel produced which result

- **Linux 7.4 with [patches 1 to 20](README.md)**: the [service measurements](../results/service-latency.md) of 25 December 2026 and a [forced job timeout](diagnostics/README.md#force-a-job-timeout). [Checksums](../results/kernel-7.4.txt)
- **v7.4-rc4 with the older 18 patches**: the service and quality measurements of 24 and 25 December 2026 and most
  results before them. [Series](../results/v7.4-rc4/kernel-series.txt) · [build](../results/v7.4-rc4/kernel-build.txt) ·
  [first service check](../results/service-native.txt)
- **An older base with 42 extra commits and a debug patch**: measurements before 12 December.
  [Commits](../results/v7.4-rc4/kernel-base.txt)

## Work before I can claim portable support

| Priority | Area | Acceptance test |
| --- | --- | --- |
| 1 | Core lifetime, patches 06 and 17 | Show how a pinned scheduler stays valid through file release and concurrent core removal. The [static review](../results/v7.4-rc4/kernel-lifetime-review.txt) leaves this open. |
| 2 | Recovery, patches 01, 10, 13–16, 19 and 20 | A job that never completes: [done](diagnostics/README.md#force-a-job-timeout). Still open: a page fault, a bus error and a fault while other cores work. |
| 3 | Standard interface, patches 11, 12, 17 and 18 | Exercise submission and synchronization without private pin or wait calls. Compare outputs and latency to the patched path. |
| 4 | Power and board integration, patches 02–09, 15, 16 and 21 | Separate SoC changes from board settings. Repeat sustained load and idle transitions on another RK3588 board. |

The W8 provider uses unchained tasks. I count interrupts per hardware
task on that path. Before proposing a driver change I would measure
time in submission, waiting, transfer and host reduction separately.
A slower expert projection alone cannot identify the driver as the cause.

See the [pending series and upstream tree comparison](PENDING.md) before rebasing.
