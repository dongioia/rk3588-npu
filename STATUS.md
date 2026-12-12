# Status

## Done

- The 18 patches on `v7.4-rc4`, the kernel base and NPU branch commits: `results/kernel-series.txt`, `kernel/patches/`, `results/kernel-base.txt`.
- The kernel config, reconstructed and verified (`results/kernel-config.txt`), and the kernel build, Image, NPU DTB and modules (`results/kernel-build.txt`); steps in `docs/guide/kernel-build.md`.
- The engine builds: `results/engine-build.txt` (neither run on the board); the server build (`TARGET=server`) is recorded too, covering the AArch64 build and `serve --help` in the container: `results/service-engine-build.txt`. The clean-clone rebuild recipe is `docs/guide/engine-build.md`, linked from the kernel build guide.
- Static lifetime review of patch 17: `results/kernel-lifetime-review.txt`; slot preflight and return plan: `results/kernel-slot-preflight.txt` (provisional budget; default kept; no install, no reboot).
- KittenTTS 2 Pico voice provenance (metadata only) and static graph verification: `results/voice-source.txt`, `results/voice-conversion.txt`. The onnx2tf frontend is absent from the dev container, read-only; the binary dependency resolution of onnx2tf 2.6.9 for the container Python is blocked; nothing installed: `results/voice-frontend.txt`, `results/voice-resolver.txt`. The read-only board CPU synthesis probe blocked at the first prerequisite (official `kittentts` not importable from the board interpreter): `results/voice-cpu-probe.txt`. I created a Python 3.11 virtual environment on the board and ran its pip offline. See `results/voice-python311.txt`. The runtime checker `engine/check_voice_runtime.py` reads a pyproject.toml manifest and compares the base dependencies with the distributions installed in the interpreter that runs it, without importing the checked packages (PEP 508 markers, PEP 440 constraints, extras separated); it prints a JSON report with the checker and manifest hashes and one row per dependency (satisfied, missing, incompatible, excluded). Local tests in `engine/test_check_voice_runtime.py`. It has not been run against the voice manifest yet.
- I verified eight English voice files in the build container. Their SHA-256 hashes are in `results/voice-assets.sha256`. The first CPU synthesis on the board is still pending.
- lxask source provenance at the pinned revision and interface review (JSON over a socket, local llama.cpp inference, not OpenAI-compatible): `results/lxask-source.txt`, `results/lxask-interface.txt`.
- The simulated router test: the HTTP API test `qwen3_coder_schema_reaches_batch_and_streaming_parsers` passes against the mock engine on `/v1/chat/completions`, transcribed from the existing dev-container run: `results/service-router-test.txt`. Simulated backend only; a real request, inference and NPU residency are still unverified.
- The stream verification client `service/check_stream.py` (standard library; `--base-url`, `--model`, positive `--count`, finite timeout) checks HTTP, SSE content type, per-chunk JSON, received text and `[DONE]`; the first error exits non-zero and reports the completed requests. Local proof only, on the Mac, against an ephemeral 127.0.0.1 server: `service/test_check_stream.py` runs two complete requests (the received JSON is checked too) and one truncated stream exiting non-zero. It has not been run against a served model yet; a real request, inference and NPU residency remain unverified.

## In progress

Nothing.

## Blocked

- The license choice; the coding agent source; the TTS conversion: onnx2tf 2.6.9 has no binary-only selection for the container's CPython 3.14.5; `results/voice-resolver.txt`. I still need to install the voice runtime and test CPU synthesis.
- The llama-server CPU build: the pinned dependency `llama-cpp-sys-2 0.1.161` (crate digest verified against the lxask Cargo.lock pin) does not carry the llama-server sources; CMake configure exits 1 at `tools/CMakeLists.txt:27` (`tools/server` has no CMakeLists.txt); no source substituted: `results/service-cpu-build.txt`.

## Next

- I traced the GRUB default to the S104-P kernel, device tree and initramfs. The GRUB environment was empty. The rebuilt kernel still needs its first boot. See `results/kernel-grub-entry.txt`.

## Later

A service that keeps the model loaded on the NPU and falls back to the CPU when the NPU is missing. The server build produces a binary with a `serve` command; serving a real request, the residency on the NPU and the CPU fallback are still to be verified. The CPU fallback candidate `llama-server` is not on the tested PATH on the board (`results/service-cpu-runtime.txt`) and its build from the pinned dependency is blocked (`results/service-cpu-build.txt`). Then the install guide.