# Kernel source

This repository does not ship the kernel tree. It ships the 18 patches
of the kernel series, the commit references to rebuild them, and the
recorded result of applying them.

## What the recorded result covers

The recorded result is in `results/kernel-series.txt`: the 18 patches
applied to the plain `v7.4-rc4` tag, commit
`b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f`. That tag commit is the
`base_tag` of the local base recorded in `results/kernel-base.txt`.
The local base, branch `7.4-beryllium`
(`de58dc5fc7ef0b1fd9d98c809d852cb5dfc8237f`), is 42 commits further
along. The recorded result does not include them, and the kernel the
measurements were taken on did (see `kernel/README.md`): reproducing
the recorded result gives the tag plus the series, not that kernel.
Building or booting it is not covered here.

## Apply it yourself

You need two checkouts and two absolute paths. `NPU_REPO` is a checkout
of this repository. `KERNEL_SRC` is a dedicated, clean kernel checkout
that contains the `v7.4-rc4` tag: nothing else in that directory, and
`git -C "$KERNEL_SRC" status --porcelain` prints nothing before you
start. The kernel repository is not published from here
(`components.yaml` marks it unverified), so `KERNEL_SRC` must be a tree
you already have that contains the tag commit.

    NPU_REPO=/absolute/path/to/this/repository
    KERNEL_SRC=/absolute/path/to/your/kernel/tree

Verify the pin: the command must print
`b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f`, the `pin=` line of
`results/kernel-series.txt`.

    git -C "$KERNEL_SRC" rev-parse 'v7.4-rc4^{commit}'

Detach at it:

    git -C "$KERNEL_SRC" checkout --detach b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f

Apply the series from this repository into the kernel checkout:

    git -C "$KERNEL_SRC" am "$NPU_REPO"/kernel/patches/00*.patch

Compare the result with the recorded tree:

    git -C "$KERNEL_SRC" rev-parse 'HEAD^{tree}'

It must print `e4fb13924f1d768c4736117bd1b5ed33966814c1`, the `tree=`
line of `results/kernel-series.txt`. If it differs, stop: what you
produced is not the recorded result.

## Configuration and build

With the tree in place, `docs/guide/kernel-build.md` explains how to
reconstruct the verified kernel configuration from it and how to build
the Image, the NPU DTB and the modules from the result.
