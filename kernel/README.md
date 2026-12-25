# Kernel patches

The 21 patches in `patches/` go on top of Linux 7.4. With them the NPU works well enough for an LLM: frequency scaling and thermal limits for the `rocket` driver, an IOMMU domain that stays attached between jobs, batched submission, and fixes around faults and the shared clock.

Most of this is other people's work. I ported it to 7.4 and added the rest.

| Patches | Author | Where it comes from |
|---|---|---|
| 01 | Lucas Tanure | IOMMU page-table fix, merged upstream for the release after 7.4 ([b62f460](https://github.com/torvalds/linux/commit/b62f4603b0d5415d92fec14200e46fdc8ad0c65c)) |
| 02–04, 06–09 | Igor Paunovic | His DVFS series for `rocket`, v2 on the list, not merged |
| 10, 14 | gregordinary | Backports of Midgy Balon's RFC patches |
| 11, 12 | gregordinary | His extensible uAPI and batched submit, never sent to a list |
| 13, 19, 20 | me | Register dump on job timeout, and power handling during reset and detach |
| 05, 15, 16, 21 | me | Headless device tree for the ROCK 5B+, SCMI clock verification and parking |
| 17, 18 | me | Two private test ioctls the engine uses: pin a file to one core, wait on a buffer |

Seven of their patches (06, 07, 08, 10, 11, 12, 14) are not what the authors signed: I changed them to fit 7.4. A bracketed note at the end of each commit message says what changed. If you want the originals, take them from the list or from their repositories. The authors' own tags are left as they wrote them.

[Apply, build and boot them](../docs/guide/kernel-build.md) · [What I tested and what is open](STATUS.md) · [What upstream is doing](PENDING.md)

## Changes from the v7.4-rc4 series

- Patch 01 replaces my own page-table guard.
- Patches 19 and 20 are new. A timeout that fires just as the job completes no longer reads the registers of a core without power, and the core keeps its power until reset and detach are finished.
- Patch 21 is new. Patch 15 wanted the firmware to report exactly the clock it was asked for. TF-A v2.15 and later report the measured clock, so on those boards the NPU fell back to 200 MHz. My board has older firmware. I tested the fix by making the driver see a measured value: 200 MHz before, 1 GHz after. The looser check has a cost: above 200 MHz the driver no longer notices when the firmware refuses a change, because Linux drops that error and the driver can only read the clock back. A refused step down would then lower the voltage with the clock still high. I have not seen a refusal, but the comment in patch 15 promises more than the driver now checks.
- The board-debug patch is gone. No measurement needs it anymore.

The [old series](https://github.com/dongioia/rk3588-npu/tree/ea04c74/kernel/patches) and [its records](../results/v7.4-rc4) stay available, because many older results name it.

## Things to know before using them

- Patches 11 and 12 change the driver's uAPI in a way that upstream has not seen or agreed to. The engine in this repository depends on it. Anything built against mainline `rocket` will not match.
- Patches 17 and 18 add private ioctls for testing. They are not a uAPI proposal either. Patch 17 uses ioctl number 0x04, which a series on the list wants for `GET_PARAM`, so do not run programs built for that series on this kernel.
- Do not unload the `rocket` module. After a reload the first core does not come back until you reboot. This is a bug in Linux 7.4 itself: the driver frees its core array while the clocks and resets in it are still in use. [Details](PENDING.md#25-december-2026--the-series-on-linux-74)
- Patches 05, 15 and 16 are written for the ROCK 5B+ and its clock setup. I have not tested them on any other board.
- The RK3588 EVB1 and the QuartzPro64 feed the NPU memory from a separate regulator. The driver raises only the main one, so keep the NPU at 700 MHz or less there until somebody has checked it.

## License

GPL-2.0, like the kernel. Each file touched carries its own SPDX line.

## Rebuild the test initramfs offline

For the v7.4-rc4 kernel I reproduced the 13,163,319-byte image for the ROCK 5B+ with seven
modules. The [build record](../results/initramfs-rebuild.json) gives
the hashes of the template and output. I compared the result byte for
byte with the reference image. This command does not install or boot it.

From the repository root, use Bash, Python 3.10 or later and zstd.
Set TEMPLATE to a trusted early-newc plus zstd image matching the
recorded hash. Check that hash yourself before running the script.
Set BUNDLE to a directory with Image, board.dtb, config,
modules-manifest.sha256, modules-full.dep and the reduced module tree
with depmod indexes under lib/modules/7.4.0-rc4-npu-repo/.
The source repository excludes these binary inputs.

    ./consolidate.sh kernel "$TEMPLATE" "$BUNDLE" ./initramfs-repo.img

Choose a new output path. The script checks the build pins against
results/v7.4-rc4/kernel-build.txt and compares the full and reduced dependency
graphs before repacking. To build both engine executables separately
from the image, follow the [engine prerequisites](../docs/guide/engine-build.md)
and run the following command on AArch64 with the submodule initialized.

    ./consolidate.sh engine ./build
