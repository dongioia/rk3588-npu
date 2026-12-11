# Status

## Done

- The kernel patch series is in `kernel/patches/`.
- The engine source is in `engine/`, as a snapshot of what I last built.

## In progress

Nothing.

## Next

Make the engine build from this repository alone: fix the absolute
include paths, add the `librocketnpu` source it links against, and add
the kernel side of the two extra driver ioctls it uses.

## Later

A service that keeps the model loaded on the NPU, swaps it on request
and falls back to the CPU when the NPU is missing. Then the install
guide, from the kernel up.
