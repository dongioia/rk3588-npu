# Status

## Done

- The 18 patches on `v7.4-rc4`: `results/kernel-series.txt`, `kernel/patches/`.
- The kernel config, reconstructed and verified: `results/kernel-config.txt`.
- The kernel build (Image, NPU DTB, modules): `results/kernel-build.txt`; steps in `docs/guide/kernel-build.md`.
- The engine builds: `results/engine-build.txt` (not run on board).
- Kernel base and NPU branch commits: `results/kernel-base.txt`.
- Static lifetime review of patch 17: `results/kernel-lifetime-review.txt`.
- Slot preflight and return plan: `results/kernel-slot-preflight.txt` (provisional budget; default kept; no install, no reboot).
- KittenTTS 2 Pico voice provenance, metadata only, no weights downloaded: `results/voice-source.txt`.

## In progress

Nothing.

## Blocked

- The license choice; the coding agent source.

## Next

Install the new slot per the preflight plan: "Install without reboot" (its own
authorization; writes files, regenerates grub.cfg, no boot); first boot is a separate
step that waits for the owner at the board. Then rebuild and measure from this repository.

## Later

A service that keeps the model loaded on the NPU and falls back to the CPU when the NPU is missing. Then the install guide.
