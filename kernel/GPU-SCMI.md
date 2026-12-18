# RK3588 Mali clock experiment on ROCK 5B+

I isolated the frequency discrepancy between the normal and NPU
boots. The original NPU device tree used CLK_GPU as the core clock.
The clock reported 850 MHz twice despite a 1 GHz devfreq request.
The ordinary device tree used SCMI for the GPU core, with the CRU
clock retained as the bus clock.

## Source and credit

I used Jonas Karlman's four RFC changes already present in the
local 7.4-beryllium history. They add the bus clock binding, enable
the bus in Panthor, handle clock changes during suspend and switch
the device tree to SCMI. The original commit IDs on Kwiboo's
[linux-rockchip](https://github.com/Kwiboo/linux-rockchip) are

- 6a6a7d6cb129c59caafeaaf4d9bd0288c7450521
- 7700b6960600b5bd1cff5843bdbe8c9eeec373b7
- b8b495f63977f7acae0045a3a3e12646abb793a0
- 6ac2bb3d2a6bec79cc7bc0736d7bff51f986e7f8

The [tree check](check_gpu_series.sh) uses the four local backport
IDs in order and verifies both tree hashes. Run it from a Linux git
repository with those objects. The 18-patch base is unchanged.
The experimental tree is ccdb35a34697e1f3699f56b94387d466e8cdfced.
I checked the seven changed files against the sources on the board.
The [pending review](PENDING.md) records upstream coverage and gaps.

## Scope of the test

I kept the existing kernel Image and Rocket module. I built the
headless rk3588-rock-5b-plus-npu.dtb with symbols and the Panthor
module on the board. The device tree diff covered GPU clocks and
the 200 MHz suspend point. I checked that only panthor.ko changed
inside the initial RAM filesystem. The driver and tree must be
tested together. Booting with the clock change alone can stall GPU
access because the bus gate must also be enabled.

I used GCC 16.1.1 and the existing configuration. Rust compiler
metadata and pahole detection differed. Module versioning was disabled.
For the external module build I used the archived 7.4 board symbol
table. Both new undefined symbols are already imported by the
installed Rocket module. The module dependencies and vermagic matched.
The build skipped module BTF because vmlinux was unavailable.
This was a targeted component test, not a clean rebuild of the entire
kernel. Rebuild the complete kernel and matching modules before
considering distribution.

The one-shot boot loaded Panthor build ID
1b90dde7fc91548b75f9b39be6e32b41e7d1e3a4. I checked the live clock
names and restored the original experimental boot directory before
starting the workload. The ordinary boot selection stayed unchanged.

## Result

On the corrected boot the device reported the 200 MHz suspend point
and reached 1 GHz under the performance profile. Both devfreq and
SCMI reported 1 GHz for Mali and Rocket together during the
[Inkling test](../engine/src/engine/native/inkling/JOINT.md).
I restored GPU runtime power management, the governor and the minimum
frequency. The Rocket restoration record reports 200 MHz and no errors.
This qualifies the temporary configuration on one ROCK 5B+ only.

The full qualification recorded 1,700 guard samples and a peak
temperature of 71.153 °C. The monitor checked SCMI periodically and
reused readings between checks. The final counter delta was 151,422.
The ordinary boot passed its checks and the original boot files
matched their recorded hashes on return.
