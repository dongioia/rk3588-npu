# Status

## Done

- The 18 patches applied to the plain `v7.4-rc4` tag are recorded in
  `results/kernel-series.txt`; the patches are in `kernel/patches/`.
- The Rock 5B+ kernel config, reconstructed from that tree and verified: `results/kernel-config.txt`.
- The kernel build from that tree: Image, NPU DTB and modules,
  `results/kernel-build.txt`; steps in `docs/guide/kernel-build.md`.
- The engine builds from this repository with `engine/build.sh`; the
  clean rebuild is in `results/engine-build.txt` (not run on board).
- Kernel base and NPU branch commits: `results/kernel-base.txt`.
- Static lifetime review of patch 17: invariant a fix must keep and
  acceptance criteria, `results/kernel-lifetime-review.txt`.

## In progress

Nothing.

## Blocked

- The license choice; the coding agent source.

## Next

Rebuild kernel and engine from this repository on the board and measure again, so the numbers refer to what is published here.

## Later

A service that keeps the model loaded on the NPU, swaps it on request and falls back to the CPU when the NPU is missing. Then the install guide, from the kernel up.
