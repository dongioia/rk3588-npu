# Status

## Done

- The 18 patches on `v7.4-rc4`, the kernel base and NPU branch commits: `results/kernel-series.txt`, `kernel/patches/`, `results/kernel-base.txt`.
- The kernel config, reconstructed and verified: `results/kernel-config.txt`.
- The kernel build (Image, NPU DTB, modules): `results/kernel-build.txt`; steps in `docs/guide/kernel-build.md`.
- The engine builds: `results/engine-build.txt` (neither run on the board); the server build (`TARGET=server`) is recorded too, covering the AArch64 build and `serve --help` in the container: `results/service-engine-build.txt`.
- Static lifetime review of patch 17: `results/kernel-lifetime-review.txt`.
- Slot preflight and return plan: `results/kernel-slot-preflight.txt` (provisional budget; default kept; no install, no reboot).
- KittenTTS 2 Pico voice provenance (metadata only, no weights) and static graph verification (local copy matches the pinned hash); no converter launched: `results/voice-source.txt`, `results/voice-conversion.txt`.
- onnx2tf frontend availability in the dev container, read-only: absent from PATH and from the python3 3.14.5 module namespace; one interpreter candidate detected for an isolated environment (venv present, pip module absent); detection only, no conversion claim: `results/voice-frontend.txt`. Binary dependency resolution of onnx2tf 2.6.9 for the container Python (CPython 3.14.5, aarch64): blocked; 5 of 18 hard pins have no cp314 wheel, first numpy==2.2.6; the single unpinned dry-run exits 0 with `Would install onnx2tf-1.28.8` only, and 1.28.8 declares no dependencies; nothing installed: `results/voice-resolver.txt`.
- Board CPU synthesis probe of the KittenTTS 2 Pico voice, read-only: blocked at the first prerequisite; the official `kittentts` package is not importable from the board system interpreter `/usr/bin/python3` (Python 3.14.10); the search for the pinned files covered the Hugging Face cache (absent) and the root filesystem to depth 5, with no copy found; the claim is scoped to that interpreter: `results/voice-cpu-probe.txt`.
- lxask source provenance at the pinned revision and interface review (JSON over a socket, local llama.cpp inference, not OpenAI-compatible; catalog aligned): `results/lxask-source.txt`, `results/lxask-interface.txt`.

## In progress

Nothing.

## Blocked

- The license choice; the coding agent source; the TTS conversion: onnx2tf 2.6.9 has no binary-only selection for the container's CPython 3.14.5; `results/voice-resolver.txt`. The board synthesis probe waits for an isolated user environment with the library and the pinned assets; `results/voice-cpu-probe.txt`.

## Next

Read-only reconnaissance of the slot before staging: recheck against `results/kernel-slot-preflight.txt`, no writes, no install, no reboot; the denied `grub.cfg` read was reported to the owner. Install and first boot wait for the owner.

## Later

A service that keeps the model loaded on the NPU and falls back to the CPU when the NPU is missing. The server build produces a binary with a `serve` command; serving a real request, the residency on the NPU and the CPU fallback are still to be verified. The CPU fallback candidate `llama-server` was looked up on the board and is not on the tested PATH (`results/service-cpu-runtime.txt`). Then the install guide.
