# Kernel configuration

This guide reconstructs the kernel configuration that was verified for
the recorded tree, and checks the result against the record. Building
or booting the kernel is not covered here.

## What is recorded

The record is `results/kernel-config.txt`. The configuration was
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

## Reconstruct it yourself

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

## Check it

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

## Notes

- The fragment applies to the recorded tree only. On another tree the
  merge result can differ.
- The record lists the measured NPU, boot and storage symbols, for
  example `CONFIG_DRM_ACCEL_ROCKET=m`.
- This guide stops at the verified `.config`. It says nothing about
  building, booting or performance.
