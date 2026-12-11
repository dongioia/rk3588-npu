# Status

## Done

- The kernel patch series is in `kernel/patches/`.
- The engine source is in `engine/` and builds from this repository
  with `engine/build.sh`.

## In progress

Nothing.

## Next

Rebuild the kernel and the engine from this repository on the board and
measure again, so the numbers refer to what is published here.

## Later

A service that keeps the model loaded on the NPU, swaps it on request
and falls back to the CPU when the NPU is missing. Then the install
guide, from the kernel up.
