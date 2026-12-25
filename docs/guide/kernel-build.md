# Kernel build

This guide reconstructs the kernel configuration that was verified for
the recorded tree, checks it against the record, and then builds the
Image, the NPU DTB and the modules from it, tying every artifact back
to the record. The last part installs it next to your current kernel.

## What is recorded

Two records hold the expected values:

- `results/kernel-config.txt`: the configuration. The configuration was
  measured on the running Rock 5B+ (`/proc/config.gz`, kernel release
  checked before reading) and reduced to a fragment:

      kernel/config/rock-5b-plus.fragment

  The fragment (4846 lines) is `scripts/diffconfig -m` between the tree
  arm64 defconfig and the measured config after `olddefconfig`, with the
  normalization the record lists: `CONFIG_LOCALVERSION="-npu-repo"`,
  which was empty in the measured config, and `CONFIG_LOCALVERSION_AUTO`
  left not set.

  The record also holds the verification result:

  - `config_sha256`: the sha256 of the reconstructed `.config`.
  - `release`: `make -s kernelrelease` of the reconstructed config.
  - `tree`: the git tree object the fragment applies to, the same tree
    as `results/kernel-series.txt`.
  - `measured_raw_sha256`: the sha256 of the raw measured config file.

  The recorded verification: defconfig base plus the fragment in an empty
  output directory, then `olddefconfig`, with `ARCH=arm64` and an empty
  `LOCALVERSION` in the make environment. The reconstructed `.config`
  was found byte-identical (sha256) to the measured config after
  `olddefconfig`. Toolchain: gcc (GCC) 16.1.1 20260430, GNU Make 4.4.1,
  an aarch64 host.

- `results/kernel-build.txt`: the build. It holds the tree, the release,
  the sha256 of the config, of `arch/arm64/boot/Image`, of the NPU DTB
  and of the module manifest, the module count (`modules_count=3547`,
  all plain `.ko`, `modules_compressed_count=0`), the artifact sizes and
  the toolchain.

## Reconstruct the configuration

You need the tree from `docs/guide/kernel-source.md` (it must match
the recorded `tree=`), a checkout of this repository, and an output
directory that is empty before you start:

    NPU_REPO=/absolute/path/to/this/repository
    KERNEL_SRC=/absolute/path/to/your/kernel/tree
    OUT=/absolute/path/to/an/empty/output/directory
    mkdir -p "$OUT"

The make environment, as in the recorded verification:

    export ARCH=arm64
    export LOCALVERSION=

`LOCALVERSION` stays empty: the configuration itself carries
`CONFIG_LOCALVERSION="-npu-repo"`, and nothing external should touch
the release string.

From the kernel tree: the defconfig base, the fragment merged over it,
then the result resolved.

    cd "$KERNEL_SRC"
    make O="$OUT" defconfig
    scripts/kconfig/merge_config.sh -m -O "$OUT" "$OUT/.config" "$NPU_REPO/kernel/config/rock-5b-plus.fragment"
    make O="$OUT" olddefconfig

The merge script is part of the kernel tree.

## Check the configuration

The hash of the reconstructed configuration must match the record:

    sha256sum "$OUT/.config"

It must print
`af13901258315fbd012e592982b3c59ca119856a80ea6ceb19b7214ecac43476`,
the `config_sha256=` line of `results/kernel-config.txt`. On macOS the
same digest is `shasum -a 256`.

The release must match:

    make O="$OUT" -s kernelrelease

It must print `7.4.0-rc4-npu-repo`, the `release=` line of
`results/kernel-config.txt`.

If a check fails, stop: what you produced is not the recorded
configuration.

Another compiler version changes the digest, because the configuration
records it. Compare the two files then: only lines about the toolchain, such as
`CONFIG_CC_VERSION_TEXT`, `CONFIG_GCC_VERSION`, `CONFIG_AS_VERSION`,
`CONFIG_LD_VERSION` and the `CONFIG_CC_HAS_...` probes, may differ.

## Build Image and modules

The build needs two more directories: a job directory, which keeps the
build logs, the DTB command files and the module manifest, and a
staging root, which receives the installed modules:

    JOB=/absolute/path/to/a/job/directory
    STAGING=/absolute/path/to/a/staging/root
    mkdir -p "$JOB" "$STAGING"

The recorded commands, carrying the same `ARCH=arm64` and empty
`LOCALVERSION` as the configuration steps:

    make -C "$KERNEL_SRC" O="$OUT" ARCH=arm64 LOCALVERSION= -j8 Image modules
    make -C "$KERNEL_SRC" O="$OUT" ARCH=arm64 LOCALVERSION= modules_install INSTALL_MOD_PATH="$STAGING"

`modules_install` writes `$STAGING/lib/modules/7.4.0-rc4-npu-repo`;
exactly one release directory must appear there. In the recorded job the
build log ends with the BTF step and a clean make exit, and the install
log ends with DEPMOD of the staging release directory.

## Build the NPU DTB

The NPU DTB is not a make target in this tree. The recorded command was
taken from a `V=1` build of the sibling base target
(`rk3588-rock-5b-plus.dtb`) and re-applied to
`rk3588-rock-5b-plus-npu.dts` with only the names substituted.

In an empty output directory the host `dtc` does not exist yet, so
after the modules build, prepare the sibling target first. Run the
whole DTB sequence in a dedicated shell that stops at the first error:

    (
    set -e
    make -C "$KERNEL_SRC" O="$OUT" ARCH=arm64 LOCALVERSION= V=1 rockchip/rk3588-rock-5b-plus.dtb
    test -x "$OUT/scripts/dtc/dtc"
    cd "$OUT"
    gcc -E -Wp,-MMD,arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.d.pre.tmp -nostdinc -I "$KERNEL_SRC"/scripts/dtc/include-prefixes -undef -D__DTS__ -x assembler-with-cpp -o arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.dts.tmp "$KERNEL_SRC"/arch/arm64/boot/dts/rockchip/rk3588-rock-5b-plus-npu.dts ; ./scripts/dtc/dtc -o arch/arm64/boot/dts/rockchip/rk3588-rock-5b-plus-npu.dtb -b 0 -i"$KERNEL_SRC"/arch/arm64/boot/dts/rockchip/ -i"$KERNEL_SRC"/scripts/dtc/include-prefixes -Wno-unique_unit_address -Wno-unit_address_vs_reg -Wno-avoid_unnecessary_addr_size -Wno-alias_paths -Wno-interrupt_map -Wno-simple_bus_reg   -@ -d arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.d.dtc.tmp arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.dts.tmp ; cat arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.d.pre.tmp arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.d.dtc.tmp > arch/arm64/boot/dts/rockchip/.rk3588-rock-5b-plus-npu.dtb.d
    )

Keep the flags: they are the ones the base target's `V=1` line carries.
The result is
`$OUT/arch/arm64/boot/dts/rockchip/rk3588-rock-5b-plus-npu.dtb`. The
recorded DTB also passed the node check: the decompiled device tree has
`status="disabled"` on `display_subsystem`, `vop` and `vop_mmu`, and
the decompiled diff against the base DTB is 10 lines with exactly three
`status okay->disabled` changes.

## Module manifest

The manifest lists every installed module file with its sha256. The
recorded procedure, run from the staging root:

    cd "$STAGING" && find lib/modules -type f \( -name '*.ko' -o -name '*.ko.*' \) -print | LC_ALL=C sort | xargs -r -d '\n' sha256sum > "$JOB"/modules-manifest.sha256

Paths are relative to the staging root and sorted in C order
(`LC_ALL=C sort`). The recorded manifest holds `modules_count=3547`
entries, all plain `.ko` (`modules_compressed_count=0`); its digest is
the `modules_manifest_sha256=` line of `results/kernel-build.txt`.

## Check the build

    sha256sum "$OUT/arch/arm64/boot/Image"
    sha256sum "$OUT/arch/arm64/boot/dts/rockchip/rk3588-rock-5b-plus-npu.dtb"
    sha256sum "$JOB"/modules-manifest.sha256
    cat "$OUT/include/config/kernel.release"

The recorded values are the `image_sha256=`, `dtb_sha256=`,
`modules_manifest_sha256=` and `release=` lines of
`results/kernel-build.txt`.

These digests identify the observed build recorded there. The
configuration check above is a reproducibility check: the reconstructed
`.config` was verified byte-identical to the measured one. The artifact
digests are not: no rebuild was run to establish that a fresh build on
your machine reproduces them byte for byte. Compare them anyway; a
difference means you did not reproduce the recorded build, and the
record does not say further what changed. This guide makes no claim
about booting or measuring.

## Slot installation preflight

`results/kernel-slot-preflight.txt` records the board-side prerequisites
for installing this build as a new GRUB slot on the ROCK 5B+, and the
return plan that keeps the default entry. The board state was read
read-only on the board; the module tree budget uses the measured size of
the staged tree on the build server, not a proxy. The record separates
measured values from reference values and caps, verifies the NPU driver
(`rocket.ko`) is present in the staged tree and the module manifest, and
keeps the persistent default untouched: the plan never changes
`GRUB_DEFAULT` and never runs `grub-set-default`. The byte budget is
provisional: the new slot's initramfs is not built yet, so the fallback's
size is a reference value and not a bound for the new one, and every
final artifact plus the fresh free space must be measured again before
copying. Installation and first boot are separate steps, each with its
own authorization. Install is "Install without reboot": it writes the
files and regenerates grub.cfg, but does not boot. The first boot waits
for the owner at the board and is decided there; trying the new slot once
uses a single `grub-reboot`, only after the return path is verified. The
record does not present a boot or a recovery as tested.

## Install it next to your current kernel and boot it once

Keep the kernel you use now as the default boot entry. On the board I give
the test kernel its own directory and its own modules:

    REL=7.4.0-rc4-npu-repo
    sudo install -d /boot/k74-npu-repo
    sudo install -m 644 "$OUT/arch/arm64/boot/Image" /boot/k74-npu-repo/
    sudo install -m 644 "$OUT/arch/arm64/boot/dts/rockchip/rk3588-rock-5b-plus-npu.dtb" /boot/k74-npu-repo/
    sudo cp -r --no-preserve=ownership "$STAGING/lib/modules/$REL" /usr/lib/modules/
    sudo depmod "$REL"

Create the initramfs with your distribution's tool, for example
`mkinitcpio -k $REL -g /boot/k74-npu-repo/initramfs.img` on Arch or
`dracut --kver $REL /boot/k74-npu-repo/initramfs.img` elsewhere. Add the
menu entry as a file in `/etc/grub.d`, because `grub-mkconfig` overwrites
everything else. Name it `/etc/grub.d/42_npu_test` and make it executable.
A name that sorts before `10_linux` would make the test kernel the first and
therefore the default entry.

Take the `search` and `linux` lines from the working entry in
`/boot/grub/grub.cfg`, keep the prefix of its paths and change only the rest.
The prefix depends on your disk: `/k74-npu-repo/` with a separate boot
partition, `/boot/k74-npu-repo/` without one, `/@/boot/k74-npu-repo/` on a
Btrfs subvolume named `@`.

    #!/bin/sh
    cat <<'GRUB'
    menuentry 'RK3588 NPU test' --id npu-test {
      search --no-floppy --fs-uuid --set=root YOUR-BOOT-UUID
      linux /boot/k74-npu-repo/Image YOUR-USUAL-ARGUMENTS
      devicetree /boot/k74-npu-repo/rk3588-rock-5b-plus-npu.dtb
      initrd /boot/k74-npu-repo/initramfs.img
    }
    GRUB

Then regenerate the menu, check that your usual kernel is still the default
and select the test entry for the next boot only:

    grep '^GRUB_DEFAULT' /etc/default/grub
    sudo grub-mkconfig -o /boot/grub/grub.cfg
    sudo grub-reboot npu-test
    sudo reboot

`grub-reboot` needs `GRUB_DEFAULT=saved` and a boot partition that GRUB can
write. GRUB cannot write to Btrfs. There the one-time choice is never
cleared and every later boot starts the test kernel again. On such a system
pick the entry by hand in the menu, or keep the GRUB environment file on
the FAT boot partition as I do.

This device tree turns the display off. Use SSH or the serial console. If
GRUB could clear the one-time choice, a normal reboot or a power cycle
returns to your default kernel. Check before you rely on it: after the test
boot, `sudo grub-editenv list` must show an empty `next_entry`.

## Notes

- The fragment applies to the recorded tree only. On another tree the
  merge result can differ.
- The record lists the measured NPU, boot and storage symbols, for
  example `CONFIG_DRM_ACCEL_ROCKET=m`.
- The slot preflight record is separate and performed no reboot.
- The engine binary is built separately, from `engine/`, not from this
  tree. The recipe for building `mtp_bench` from a clean clone on an
  aarch64 Linux host is [engine build](engine-build.md).
