# rk3588-npu

This is where I keep my work on running a language model on the RK3588
NPU with the `rocket` driver and a [patched upstream kernel](kernel/STATUS.md). I test on a Rock 5B+.

## Where it stands

I keep the [current evidence and open checks](STATUS.md) in one place.
For Inkling 2 Mini I checked [the CPU graph](engine/src/engine/native/inkling/README.md)
and [compared two projections](engine/src/engine/native/inkling/STREAM.md).
I tested [adaptive ARM execution on the full graph](engine/src/engine/native/inkling/ADAPTIVE.md)
with two prompt windows. Fused ARM was fastest for the sampled expert. The Rocket results cover isolated
projections and offline replay. The resident service below runs Qwen.

I keep [resident lxask](engine/src/engine/native/lxask/README.md) on four A76s.
The latest hybrid test reduced the cost of combining partial sums
by 15.2% on K64. CPU still had the lowest mean request time.

I measured [Gemma 3 weight quality](conversion/gemma-quality.md) on CPU.
The [experimental Gemma 3 loader](engine/GEMMA3.md) is separate from
the Rocket service results below.

I measured 24.48 s on Rocket and 52.50 s on CPU for a warm 512-token
prompt with 129 generated tokens. In that run the CPU was faster on all seven short
examples. See the [resident service comparison](results/resident-http.md)
for the different model formats, output checks and limits.

For local HTTP requests, set `"rocket_batch_tail": "auto"` to
[select the prefill path](results/auto-tail.md) using the tokens
remaining after cache reuse. Omitting the field preserves the original
behavior.

I then tested [partial prompt blocks](results/rocket-tail.md). With
`rocket_batch_tail` enabled, a 30-token shell prompt took 1.15 s
instead of 4.42 s (median of three pairs). I left it off by default.
In a [short-tail sweep](results/tail-sweep.md), batching first won
consistently at seven remaining tokens, including after a full block.
I also checked [live-prefix reuse](results/cache-sweep.md). A 128-token
hit saved 1,119 jobs in each of 24 paired requests.

I compared the same G1 trace with an [independent FP32 reference](results/g1-reference.md).
The top choice matched at 127 of 129 positions. The [live logits](results/live-logits.md)
matched the archived W4A8 trace byte for byte.
All 129 generated tokens [already occur in the G1 prompt](results/conditioning.md).
I use G1 as a regression check and report other workloads separately.
I compared [eight application prompts](results/auto-http.md) and ran a
[same-boot CPU and Rocket comparison](results/paired-service.md) with fixed output lengths.
On [32 fixed windows](results/window-ppl.md) I measured perplexity of
8.59291 with Rocket and a CPU output projection, versus 8.56884 on the open BSP path.

I keep the [weight conversion experiments](conversion/README.md) separate from the benchmark checkpoint.

I ran ten requests on a ROCK 5B+ with one model load. I also tested CPU fallback at startup with the accelerator absent.

| Part | State |
|---|---|
| Kernel | 18 patches in `kernel/patches/`, recorded as applied to the plain `v7.4-rc4` tag; see `results/kernel-series.txt` and `docs/guide/kernel-source.md`. The board's kernel configuration is reconstructed from that tree and verified, and the Image, the NPU DTB and the modules built from it are recorded; see `results/kernel-config.txt`, `results/kernel-build.txt` and `docs/guide/kernel-build.md`. |
| Engine | I measured prefill and decode on the RK3588 NPU with an earlier build. The source in `engine/` derives from happyme531's work (AGPL-3.0). I built `mtp_bench` from a clean checkout in an aarch64 Linux container. See `results/engine-build.txt`. On the rebuilt kernel, that binary matched 129/129 reference IDs on the ROCK 5B+. See `results/g1-board.txt`. |
| Model | A 4B Qwen quantized to W4A8, public, Apache-2.0. |
| Service | I checked streamed text, a two-turn chat, live prefix reuse and recovery after a disconnect. See [measurements](results/service-native.txt) and [CPU fallback](results/service-cpu-loopback.txt). |
| Mesa | `rocket` with teflon for int8 convolutional networks. A separate track: the LLM does not go through it. |

The exact repositories and commits are in `components.yaml`. Where a
field says "unverified" I have not checked it yet. It does not mean the
detail is unimportant.

## Where to look

- [lxask CPU request](results/lxask-cpu-request.txt) with the official v1.5.18 binary and model.

- [Rebuild the test initramfs](kernel/README.md#rebuild-the-test-initramfs-offline) and compare the [output hashes](results/initramfs-rebuild.json).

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

## Start the loopback server

See [service setup](service/README.md) for the systemd user unit and CPU fallback.

On the target, provide the AArch64 server executable and the native safetensors model directory.

    python3 -IB service/run_server.py --binary "$SERVER" --model "$MODEL" --port 8080

Pass `--tune-cache "$CACHE"` to reuse an existing tuning directory. The process runs in the foreground on 127.0.0.1. Set OPEN_RKNPU_API_KEY in the environment if authentication is needed. This command alone does not select the experimental Rocket path.
The guarded board run uses N4G_ROCKET=1 with the adapter, G1 tuning cache,
a monotonic deadline and exclusive access to the accelerator. Prefix reuse requires an explicit request. Keep RK_VALIDATE_IDS unset for user requests because this
test option writes output token IDs to stderr. See results/service-native.txt.

## Licenses

The MIT license in `LICENSE` covers the top-level documents, original service code and original use-case code.
The components keep their own: GPL-2.0 for the kernel patches in
`kernel/`, AGPL-3.0 for the engine in `engine/`, Apache-2.0 for the
model, MIT for Mesa. Check `components.yaml` before reusing anything.
