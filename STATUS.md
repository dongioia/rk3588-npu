# Status

## Done

- Applying the 18 patches to the plain `v7.4-rc4` tag is recorded in
  `results/kernel-series.txt`; the patches are in `kernel/patches/`.
- The engine source is in `engine/` and builds from this repository
  with `engine/build.sh`.
- The kernel base and NPU branch commits, and the distance from the
  `v7.4-rc4` tag, are recorded in `results/kernel-base.txt`.

## In progress

Nothing.

## Blocked

- The license choice.
- The coding agent source.

## Next

Rebuild the kernel and the engine from this repository on the board and
measure again, so the numbers refer to what is published here.

## Later

A service that keeps the model loaded on the NPU, swaps it on request
and falls back to the CPU when the NPU is missing. Then the install
guide, from the kernel up.
