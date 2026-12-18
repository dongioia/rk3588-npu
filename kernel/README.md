# Kernel patches

The 18 patches in `patches/` are what I run on top of my 7.4 kernel to
get the NPU working well enough for an LLM: frequency scaling and
thermal handling for the `rocket` driver, an IOMMU domain that stays
attached between jobs, an extensible submit ioctl with batched jobs,
and a few fixes and safety checks around the shared SCMI clock.

Most of this is other people's work. I ported it to 7.4 and added the
rest.

| Patches | Author | Where it comes from |
|---|---|---|
| 01–03, 05–08 | Igor Paunovic | His DVFS series for `rocket`, v2 on the list, not merged |
| 09, 14 | gregordinary | Backports of Midgy Balon's RFC patches |
| 10, 11 | gregordinary | His extensible uAPI and batched submit; never sent to a list |
| 12, 13 | me | IOMMU page-table guard, register dump on job timeout |
| 04, 15, 16 | me | Headless DTS for the ROCK 5B+, SCMI clock verification and parking |
| 17, 18 | me | Two private test ioctls the engine uses: pin a file to one core, wait on a buffer |

Seven of their patches (05, 06, 07, 09, 10, 11, 14) are not what the
authors signed: I changed them to fit 7.4. A bracketed note at the end
of each commit message says what changed. If you want their originals,
take them from the list or from their repositories. The authors' own
tags are left as they wrote them.

## What they apply to

See [qualification status](STATUS.md) for the tested configurations and open checks.

Two different things, recorded separately.

The recorded application result is in `results/kernel-series.txt`: the
18 patches applied to the plain `v7.4-rc4` tag, commit
`b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f`. That is the base the
series needs; it does not include my own base.

My base is the same tag plus 42 commits of my own on branch
`7.4-beryllium` (`de58dc5fc7ef0b1fd9d98c809d852cb5dfc8237f`), which I
have not published. The tag commit, my base commit and the distance
from the tag are recorded in `results/kernel-base.txt` at the root of
this repository. The kernel for the earlier measurements was my base
with the series on top, plus the board-debug patch below.

From a clean checkout at the tag:

```
git am kernel/patches/00*.patch
```

## Configuration

The board's kernel configuration is `config/rock-5b-plus.fragment`: the
difference between the tree arm64 defconfig and the config measured on
the Rock 5B+, normalized as recorded in `results/kernel-config.txt` at
the root of this repository. It applies to the recorded tree of
`results/kernel-series.txt`. The configuration record is
`results/kernel-config.txt`, and the record of the build from that tree,
covering the Image, the NPU DTB and the modules with their digests, is
`results/kernel-build.txt`. `docs/guide/kernel-build.md` covers both:
reconstructing the configuration and building the artifacts.

## Things to know before using them

- Patches 10 and 11 change the driver's uAPI in a way that upstream has
  not seen or agreed to. The engine in this repository depends on it.
  Anything built against mainline `rocket` will not match.
- Patches 17 and 18 add private ioctls for testing. They are not a
  uAPI proposal either. With patch 17, do not unbind an NPU core while
  a pinned file is open: the next submit after a rebind uses freed
  memory. The static lifetime review of that problem, the invariant a
  fix must keep and the acceptance criteria are in
  `results/kernel-lifetime-review.txt`.
- Patches 04, 15 and 16 are written for the ROCK 5B+ and its clock
  setup. I have not tested them on any other board.
- `patches/board-debug/` holds one large patch with local EFI, VOP2,
  IOMMU and MMC changes, part of it debug instrumentation. It is not
  part of the series and not meant for upstream. It is there because
  the kernel I measured had it.

## License

GPL-2.0, like the kernel. Each file touched carries its own SPDX line.

## Rebuild the test initramfs offline

I reproduced the 13,163,319-byte image for the ROCK 5B+ with seven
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
results/kernel-build.txt and compares the full and reduced dependency
graphs before repacking. To build both engine executables separately
from the image, follow the [engine prerequisites](../docs/guide/engine-build.md)
and run the following command on AArch64 with the submodule initialized.

    ./consolidate.sh engine ./build
