# RK3588 kernel qualification

[Separate Panthor and GPU clock experiment](GPU-SCMI.md)

I use a patched upstream kernel. Linux documents the [Rocket driver](https://docs.kernel.org/accel/rocket/index.html)
for RK3588. It powers the NPU, maps buffers and submits work. The
userspace runtime handles the model and its operations. My engine
calls Rocket directly.

[How I use runtime observations to choose between engine and driver changes](RUNTIME.md)

## Which kernel produced which result

- I applied [18 patches](README.md) to v7.4-rc4. The resulting
  [tree](../results/kernel-series.txt) and the [build](../results/kernel-build.txt)
  both identify e4fb13924f1d768c4736117bd1b5ed33966814c1. I ran the
  [service check](../results/service-native.txt) on the rebuilt kernel.
- I also have [earlier measurements](../results/kernel-base.txt)
  from a separate base with 42 extra commits and a board debug patch.
  I keep those separate from the reproducible build.
- The [Inkling experiment](../engine/src/engine/native/inkling/STREAM.md)
  checked individual projections and graph replay. I have yet to
  qualify this workload on an unmodified kernel or a second board.

## Work before I can claim portable support

| Priority | Area | Acceptance test |
| --- | --- | --- |
| 1 | Core lifetime, patches 05 and 17 | Show how a pinned scheduler stays valid through file release and concurrent core removal. The [static review](../results/kernel-lifetime-review.txt) leaves this open. |
| 2 | Recovery, patches 09 and 12–16 | After a controlled fault, verify reset, IOMMU state, buffer completion, the next request and clock restoration. |
| 3 | Standard interface, patches 10, 11, 17 and 18 | Exercise submission and synchronization without private pin or wait calls. Compare outputs and latency to the patched path. |
| 4 | Power and board integration, patches 01–08, 15 and 16 | Separate SoC changes from board settings. Repeat sustained load and idle transitions on another RK3588 board. |

The W8 provider uses unchained tasks. I count interrupts per hardware
task on that path. Before proposing a driver change I would measure
time in submission, waiting, transfer and host reduction separately.
A slower expert projection alone cannot identify the driver as the cause.

See the [pending series and upstream tree comparison](PENDING.md) before rebasing.
