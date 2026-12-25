# Experiment log

This page lists earlier experiments and open checks, with links to each one. The current state of the project is in the [README](../README.md).

I prioritize [generation speed](decisions/generation.md) on one active stream. I keep [both single-token expert kernels](../engine/src/engine/native/inkling/TOKEN.md) opt-in on Inkling.

I kept [small Q8_0 decode](../engine/src/engine/native/placement/graph/SMALL.md) on ARM by default. Sharing one gate/up input helped SmolLM2 360M in 11 of 12 pairs. Moving both projections to Mali saves CPU time on Qwen2.5 0.5B at lower speed.

I kept [lossless Q8_0 scale packing](../engine/src/engine/native/placement/graph/TRAFFIC.md) experimental. I flagged the [IOMMU overlap](../kernel/PENDING.md) for the next rebase.

I measured [A76 cache refills](../engine/src/engine/native/placement/graph/TRAFFIC.md#a76-cache-refills). Separate scale and code arrays increased L2 refills on all three small Q8_0 files.

I kept [contiguous Q8_0 records](../engine/src/engine/native/placement/graph/TRAFFIC.md#contiguous-records) experimental. Compact records reduced the encoded bytes but still increased A76 cache refills against GGML.

## Current scope

| Path | What I verified | Open question |
| --- | --- | --- |
| [Kernel](../kernel/STATUS.md) | ROCK 5B+ running v7.4 plus 21 patches | Standard kernel and second board |
| [Qwen service](../results/resident-http.md) | Two resident services and output checks | Recovery and broader workloads |
| [Bonsai 9B and 27B](../engine/src/engine/native/bonsai/runtime/LAYOUT.md) | Joint Mali decode and interleaved weights | Repeat with balanced order and measure CPU cost |
| [Gemma 3](../engine/GEMMA3.md) | Dense loader and weight checks. I also ran a separate [Q8_0 GGUF graph](../engine/src/engine/native/placement/graph/STREAM.md) | Full dense engine qualification |
| [lxask](../engine/src/engine/native/placement/graph/PREFIX.md) | Exact prompt reuse on A76 | Combine with packed weights |
| [Inkling mixed chains](../kernel/diagnostics/MIXED.md) | I saw different register banks after 13 products and five adds. All nine blocks matched. | [Two balanced projections matched](../kernel/diagnostics/BASE8.md). [A76 led on latency. DPU used the least CPU time](../engine/src/engine/native/placement/TIME8.md) |
| [Inkling prefill](../engine/src/engine/native/inkling/PROFILE8.md) | IQ2_S gate/up took about 32% of 128-token prefill | Can one lookup serve several routed rows? |
| [Inkling full graph](../engine/src/engine/native/placement/GRAPH8.md) | Three 288 + 288 groups took under 0.2% of prefill on Chart and Garden. All logits matched | I keep A76. No consistent time or CPU saving in four pairs |
| [Inkling K256 accumulation](../engine/src/engine/native/placement/ACCUMULATE.md) | 7.66 ms on Rocket versus 26.18 ms for K32 in the same session | A76 led at 5.07 ms. Full-model benefit untested |
| [Inkling grouped submissions](../engine/src/engine/native/placement/BUNDLED.md) | 26.80 ms versus 54.06 ms on Rocket for 109 rows | Packed A76 still leads at 5.51 ms |
| [Inkling graph placement](../engine/src/engine/native/inkling/PLACEMENT.md) | Four texts with bitwise CPU reference checks. Opt-in Vulkan split | No deployment gain established. Replication on another RK3588 pending |
| [Inkling equal inputs](../engine/src/engine/native/placement/SAME.md) | Matched 109 rows on A76, Vulkan and Rocket. Packed A76 won | Reduce Rocket partial output traffic before retesting |
| [Inkling MoE on A76](../engine/src/engine/native/inkling/JOINT.md) | Single-token NVFP4 down projection and bitwise full-model checks | Measure a complete resident expert on Vulkan |
| [Inkling on four A76 cores](../engine/src/engine/native/inkling/A76.md) | 192 steps per text, identical logits and per-phase comparisons | Expert weight traffic and worker imbalance |
| [Inkling](../engine/src/engine/native/inkling/README.md) | CPU graph and long-context checks | More inputs and formats |
| [Inkling projections](../engine/src/engine/native/inkling/STREAM.md) | Two projections of one expert, exact replay | Wider coverage and setup cost |
| [Inkling generation](../engine/src/engine/native/inkling/GENERATION.md) | Two original 96-step prompts, CPU and experimental concurrent Mali gates | Setup amortization, DDR counters and wider coverage |
| [Inkling grouped projections](../engine/src/engine/native/inkling/GROUPED.md) | Matched full-model CPU controls and long context | Single-token latency and unseen workloads |
| [Inkling phase scheduling](../engine/src/engine/native/inkling/SCHEDULE.md) | 127-token tail, 2,048 positions and single-token MoE threading | More corpora and sustained generation |
| [Inkling adaptive CPU execution](../engine/src/engine/native/inkling/ADAPTIVE.md) | Two full-graph prompts, bitwise comparisons and bounded multi-expert cache | Longer workloads and device dispatch |
| [Inkling dense projection](../engine/src/engine/native/inkling/DENSE.md) | Exact Q8_0 attention gate on ARM, Mali and Rocket | Device-side reduction cost |
| [Inkling concurrent experts](../engine/src/engine/native/inkling/TRIAD.md) | Three gate/up experts on CPU, Mali and Rocket | Improving on packed ARM and scheduling a full prompt |

## lxask experiments by stage

| Test | What I verified | Follow-up at the time |
| --- | --- | --- |
| [lxask K512](../engine/src/engine/native/lxask/PAIRED.md) | Exact scaled pairs on Rocket during prefill and decode | Reuse compact weights |
| [lxask K32 and K64](../engine/src/engine/native/lxask/PLANES32.md) | Native partials and compact minima | Reduce intermediate traffic |
| [lxask worker scheduling](../engine/src/engine/native/lxask/TEAM.md) | Shared activations and measured per-layer placement | Check generalization on more prompts |
| [lxask column split](../engine/src/engine/native/lxask/COLUMNS.md) | CPU or Mali remainder and all-column Rocket | Expand after a full-layer win |
| [lxask fence timing](../engine/src/engine/native/lxask/FENCE.md) | Three Mali launch points and four-row SDOT | Measure device occupancy |
| [lxask paired sums](../engine/src/engine/native/lxask/FOLD.md) | Exact K64 partials and concurrent vs sequential Mali | Limit CPU correction work |
| [lxask tile benchmarks](../engine/src/engine/native/lxask/TILES.md) | Native weight order and three readback paths on real projections | Reduce partial output traffic |
| [lxask direct reduction](../engine/src/engine/native/lxask/STREAM.md) | Gate overlap and 4 to 64 real rows on three devices | Longer prompts and hardware utilization counters |
| [lxask wide INT8 tasks](../engine/src/engine/native/lxask/WIDE.md) | Three submissions per projection, four independent sequences, bitwise logits | Hardware busy time and longer batches |
| [lxask intermediate projections](../engine/src/engine/native/lxask/MIDDLE.md) | Three Q4_K layers, exact logits, 2.05% higher latency | Batch size and host waits |
| [Resident lxask](../engine/src/engine/native/lxask/README.md) | Five requests, bitwise logits on four A76 cores and mixed hardware | 1.45% higher hybrid latency |

## Earlier checks

- I compared the two resident services on the same board and kernel. See [measurements](../results/resident-http.md) and [samples](../results/resident-http.json).

- I served ten requests in one worker after warmup and interrupted one additional stream. The next request matched the reference. Cached and recomputed continuations agreed. I checked the native job count against all three interrupt counters. See results/service-native.txt.
- I ran the systemd user unit with no accelerator device and got a complete chat response from llama-server on CPU. See results/service-cpu-loopback.txt.

- Two loopback SSE completions on the rebuilt kernel, each with 129/129 expected IDs and 70,527 native jobs matching the IRQ delta. See results/service-native.txt.

- Native offline AArch64 server build on ROCK 5B+ from the pinned export. See results/service-native.txt.

- The 18 patches on `v7.4-rc4`, the kernel base and NPU branch commits: `results/v7.4-rc4/kernel-series.txt`, [the patches at ea04c74](https://github.com/dongioia/rk3588-npu/tree/ea04c74/kernel/patches), `results/v7.4-rc4/kernel-base.txt`.
- The kernel config, reconstructed and verified (`results/v7.4-rc4/kernel-config.txt`), and the kernel build, Image, NPU DTB and modules (`results/v7.4-rc4/kernel-build.txt`); steps in [the guide at ea04c74](https://github.com/dongioia/rk3588-npu/blob/ea04c74/docs/guide/kernel-build.md).
- The engine builds: `results/engine-build.txt` (mtp_bench verified on the board in results/g1-board.txt); the server build (`TARGET=server`) is recorded too, covering the AArch64 build and `serve --help` in the container: `results/service-engine-build.txt`. The clean-clone rebuild recipe is `docs/guide/engine-build.md`, linked from the kernel build guide.
- Static lifetime review of patch 17: `results/v7.4-rc4/kernel-lifetime-review.txt`; slot preflight and return plan: `results/v7.4-rc4/kernel-slot-preflight.txt` (historical preflight). The candidate booted and returned to the original default after G1.
- KittenTTS 2 Pico voice provenance (metadata only) and static graph verification: `results/voice-source.txt`, `results/voice-conversion.txt`. The onnx2tf frontend is absent from the dev container, read-only; the binary dependency resolution of onnx2tf 2.6.9 for the container Python is blocked; nothing installed: `results/voice-frontend.txt`, `results/voice-resolver.txt`. The read-only board CPU synthesis probe blocked at the first prerequisite (official `kittentts` not importable from the board interpreter): `results/voice-cpu-probe.txt`. I created a Python 3.11 virtual environment on the board and ran its pip offline. See `results/voice-python311.txt`. The runtime checker `engine/check_voice_runtime.py` reads a pyproject.toml manifest and compares the base dependencies with the distributions installed in the interpreter that runs it, without importing the checked packages (PEP 508 markers, PEP 440 constraints, extras separated); it prints a JSON report with the checker and manifest hashes and one row per dependency (satisfied, missing, incompatible, excluded). Local tests in `engine/test_check_voice_runtime.py`. It has not been run against the voice manifest yet.
- I verified eight English voice files in the build container. Their SHA-256 hashes are in `results/voice-assets.sha256`. The first CPU synthesis on the board is still pending.
- I tested lxask v1.5.18 with its GGUF on the CPU. It returned `date` for “show the current date”. I captured the answer without running it. See [the request and checksums](../results/lxask-cpu-request.txt).
- lxask source provenance at the pinned revision and interface review (JSON over a socket, local llama.cpp inference, not OpenAI-compatible): `results/lxask-source.txt`, `results/lxask-interface.txt`.
- The simulated router test: the HTTP API test `qwen3_coder_schema_reaches_batch_and_streaming_parsers` passes against the mock engine on `/v1/chat/completions`, transcribed from the existing dev-container run: `results/service-router-test.txt`. The separate board run used the text completions endpoint.
- The stream verification client `service/check_stream.py` (standard library; `--base-url`, `--model`, positive `--count`, finite timeout) checks HTTP, SSE content type, per-chunk JSON, received text and `[DONE]`; the first error exits non-zero and reports the completed requests. Local proof only, on the Mac, against an ephemeral 127.0.0.1 server: `service/test_check_stream.py` runs two complete requests (the received JSON is checked too) and one truncated stream exiting non-zero. The real text completion run used a separate G1 client.

## In progress

I compared [32 fixed windows](../results/window-ppl.md) and checked [G1 against an independent reference](../results/g1-reference.md). These tests leave quality on other tasks open.

## Blocked

- The coding agent source; the TTS conversion: onnx2tf 2.6.9 has no binary-only selection for the container's CPython 3.14.5; `results/voice-resolver.txt`. I still need to install the voice runtime and test CPU synthesis.
- The alternative build from the Rust dependency remains blocked. the pinned dependency `llama-cpp-sys-2 0.1.161` (crate digest verified against the lxask Cargo.lock pin) does not carry the llama-server sources; CMake configure exits 1 at `tools/CMakeLists.txt:27` (`tools/server` has no CMakeLists.txt); no source substituted: `results/service-cpu-build.txt`.

## Next

My [placement plan](decisions/placement.md) covers the next
correctness check and the decisions for each model. I use the
[paired comparison rules](../engine/src/engine/native/placement/decision.md)
before changing defaults. The [earlier shared memory plan](decisions/shared-memory.md)
records the starting point for the projection tests.

## Later

I have yet to test automatic recovery from a device fault, model switching
and unattended startup with the accelerator enabled.
