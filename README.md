# rk3588-npu

This is where I keep my work on running a language model on the RK3588
NPU with a mainline kernel and the `rocket` driver, so without the
vendor kernel. I test on a Rock 5B+.

## Where it stands

Not ready for daily use. The model runs today, but only by hand.

| Part | State |
|---|---|
| Kernel | 18 patches in `kernel/patches/`, recorded as applied to the plain `v7.4-rc4` tag; see `results/kernel-series.txt` and `docs/guide/kernel-source.md`. The board's kernel configuration is reconstructed from that tree and verified, and the Image, the NPU DTB and the modules built from it are recorded; see `results/kernel-config.txt`, `results/kernel-build.txt` and `docs/guide/kernel-build.md`. |
| Engine | I measured prefill and decode on the RK3588 NPU with an earlier build. The source in `engine/` derives from happyme531's work (AGPL-3.0). I built `mtp_bench` from a clean checkout in an aarch64 Linux container. See `results/engine-build.txt`. I have not yet run that binary on the board. |
| Model | A 4B Qwen quantized to W4A8, public, Apache-2.0. |
| Service | There isn't one yet. The engine builds a server binary with `TARGET=server`; I checked the AArch64 build and `serve --help` in a container, but I have not served a real request, and the residency on the NPU and the CPU fallback are still to be verified. See `results/service-engine-build.txt`. The HTTP API layer is tested against a mock engine: the router test `qwen3_coder_schema_reaches_batch_and_streaming_parsers` passes on `/v1/chat/completions` (`results/service-router-test.txt`); that is a simulated backend, not a real request, and it says nothing about inference or residency. The CPU fallback candidate `llama-server` was looked up on the board and is not on the tested PATH (`results/service-cpu-runtime.txt`). Building it from the pinned `llama-cpp-sys-2` dependency is blocked: the crate does not carry the server sources (`results/service-cpu-build.txt`). For now a launcher reloads the model on every request. |
| Mesa | `rocket` with teflon for int8 convolutional networks. A separate track: the LLM does not go through it. |

The exact repositories and commits are in `components.yaml`. Where a
field says "unverified" I have not checked it yet. It does not mean the
detail is unimportant.

## Where to look

- `STATUS.md`: what is done and what comes next.
- `components.yaml`: components, commits and licenses.
- `kernel/`: the kernel patches and what they apply to.
- `engine/`: the engine source and how to build it.
- `docs/decisions/`: the basic choices, one per file.
- `results/kernel-base.txt`: the `v7.4-rc4` tag commit, the kernel base
  commit, the NPU branch commit, and the distance from the tag. Raw
  output only.
- `results/kernel-series.txt`: the recorded result of applying the patch
  series to the plain `v7.4-rc4` tag. Raw output only.
- `results/kernel-config.txt`: the Rock 5B+ kernel configuration record:
  the fragment, the hashes of the measured and the reconstructed config,
  and the release. Raw output only.
- `results/kernel-build.txt`: the kernel build record: tree, release,
  the digests of the config, of the Image, of the NPU DTB and of the
  module manifest, the module count and the toolchain. Raw output only.
- `results/engine-build.txt`: the clean engine rebuild from this
  repository: source commit, pinned rocket-userspace commit, and the
  sha256 of the binary. Raw output only.
- `results/service-engine-build.txt`: the server engine build record
  (`TARGET=server`): recipe hash, commits, binary sha256, and the
  `serve --help` check in the container. Raw output only.
- `results/service-router-test.txt`: the simulated router test record:
  the mock-backend run of the HTTP API test on `/v1/chat/completions`,
  the transcribed test result and exit code, and the source check. Raw
  output only.
- `results/service-cpu-runtime.txt`: the CPU fallback candidate check on
  the board: the `llama-server` lookup result and the scope of that
  result. Raw output only.
- `results/service-cpu-build.txt`: the CPU fallback build attempt from the
  pinned `llama-cpp-sys-2` dependency: crate source, bytes, sha256 and
  license, the CMake recipe, and the exact configure error that blocks the
  `llama-server` target. Raw output only.
- `docs/guide/kernel-source.md`: how to apply the patches yourself from
  two checkouts, and the base they need.
- `docs/guide/kernel-build.md`: how to reconstruct the verified kernel
  configuration from the recorded tree and build the Image, the NPU DTB
  and the modules from it.
- `packaging/`: empty for now. It will hold packages.

## Licenses

The MIT license in `LICENSE` covers the documents at the top level.
The components keep their own: GPL-2.0 for the kernel patches in
`kernel/`, AGPL-3.0 for the engine in `engine/`, Apache-2.0 for the
model, MIT for Mesa. Check `components.yaml` before reusing anything.
