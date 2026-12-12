# Status

## Done

- The 18 patches on `v7.4-rc4`, the kernel base and NPU branch commits: `results/kernel-series.txt`, `kernel/patches/`, `results/kernel-base.txt`.
- The kernel config, reconstructed and verified: `results/kernel-config.txt`.
- The kernel build (Image, NPU DTB, modules): `results/kernel-build.txt`; steps in `docs/guide/kernel-build.md`.
- The engine builds: `results/engine-build.txt` (not run on board).
- Static lifetime review of patch 17: `results/kernel-lifetime-review.txt`.
- Slot preflight and return plan: `results/kernel-slot-preflight.txt` (provisional budget; default kept; no install, no reboot).
- KittenTTS 2 Pico voice provenance, metadata only, no weights downloaded: `results/voice-source.txt`.
- KittenTTS 2 Pico graph statically verified, local copy matches the pinned hash, no converter launched (conversion blocked): `results/voice-conversion.txt`.
- onnx2tf frontend availability in the dev container, read-only: absent from PATH and from the python3 3.14.5 module namespace; one interpreter candidate detected for an isolated environment (venv present, pip module absent); detection only, no conversion claim: `results/voice-frontend.txt`.
- lxask source provenance at the pinned revision and interface review (JSON over a socket, local llama.cpp inference, not OpenAI-compatible; catalog aligned): `results/lxask-source.txt`, `results/lxask-interface.txt`.

## In progress

Nothing.

## Blocked

- The license choice; the coding agent source; the TTS conversion: onnx2tf confirmed absent from the dev container; dependency resolution for an isolated environment is the next step (`results/voice-frontend.txt`).

## Next

Read-only reconnaissance of the slot before staging: recheck against `results/kernel-slot-preflight.txt`, no writes, no install, no reboot; the denied `grub.cfg` read was reported to the owner. Install and first boot wait for the owner.

## Later

A service that keeps the model loaded on the NPU and falls back to the CPU when the NPU is missing. Then the install guide.
