# rk3588-npu

I run language models on a ROCK 5B+ (RK3588, 24 GB) with the open Rocket driver from mainline Linux. The NPU runs Qwen3.5 4B, the four Cortex-A76 cores run the GGUF models, and the Mali-G610 takes part of the work when that pays off. The goal is a small local service that is useful for a few defined tasks, in Italian and English.

This page describes the project as of **25 December 2026**. I have tested one board.

[Where it stands](#where-it-stands) · [What to use it for](#what-to-use-it-for) · [Speed](#speed) · [Quality](#quality) · [Who does what](#who-does-what) · [Reproduce the results](#reproduce-the-results) · [Limits](#limits) · [Next steps](#next-steps) · [Repository map](#repository-map) · [Credits and licenses](#credits-and-licenses)

## Where it stands

| Part | State |
| --- | --- |
| NPU service | Works. Qwen3.5 4B with 4-bit weights on three NPU cores, behind a local OpenAI-compatible HTTP server. 512 tokens read in 4.0 s, then about 8.7 tokens/s. |
| Kernel | Linux 7.4 plus [21 patches](kernel/README.md). |
| Unmodified mainline kernel | Does not work yet. The driver has no batched submission, so the engine does not start, and the NPU stays at 200 MHz. [What is missing](kernel/PENDING.md) |
| Weights | I [recalibrated the 4-bit weights](results/w4a8-recalibration.md) of happyme531 with Italian, English and shell text. Same speed, and answers closer to the 8-bit model. [Download from Hugging Face](https://huggingface.co/dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN) |
| CPU and Mali | Exact runs of Bonsai 9B and 27B, Inkling 2 Mini, Gemma 3, Qwen and small models. Mali helps Bonsai. On most other models the A76 cores are faster. [All measurements](docs/measurements.md) |
| Unattended use | Not ready. I start each NPU session by hand. The driver [recovers from a job that never ends](kernel/diagnostics/README.md#force-a-job-timeout), but I have not tested other NPU faults. |

## What to use it for

| Task | Model | Runs on | What I measured |
| --- | --- | --- | --- |
| Summaries, extraction, questions, tool calls | Qwen3.5 4B W4A8 | NPU | 42–45 of 58 tasks correct, 12 s per request on average |
| Shell commands | lxask Round 4 | CPU | 16 of 16 correct with [the first program](results/quality-it-en.md). [A faster one](engine/src/engine/native/lxask/draft/README.md) answers in 0.9 s and is as close to the unrounded model; I have not repeated the 16 questions with it. Read each command before you run it. |
| Longer or more delicate text, when time matters less | Gemma 4 E4B Q4_K_M | CPU | 41 of 48 correct, 21 s per request |

A 4B model at 4 bits makes mistakes. Check what it writes.

## Speed

Qwen3.5 4B service on Linux 7.4, one request at a time. [Details, older numbers and other settings](results/service-latency.md)

| Request | Output tokens | First text s | Total s | Total s with `--draft 1` |
| --- | ---: | ---: | ---: | ---: |
| Short question in Italian | 124 | 0.76 | 14.5 | 13.5 |
| Summary in Italian | 128 | 3.59 | 18.1 | 16.7 |
| Shell command | 21 | 0.80 | 3.0 | 2.9 |
| JSON extraction | 55 | 0.97 | 7.0 | 5.9 |
| Python function | 128 | 0.78 | 15.0 | 12.2 |
| Fixed 512 + 129 tokens | 129 | 3.97 | 18.8 | 15.9 |

The fixed request took 24.5 s before 24 December and gives the same text. These changes account for the difference: CPU cores that wake up faster, less copying and more 8-bit work on the NPU while the prompt is read, and an output head that reads half as much memory.

`--draft 1` lets the model propose one extra token per step. It saves another 10% on six everyday requests and gave the same text in all nine test requests, but the first text comes up to 0.4 s later and the service needs 2.7 GiB more memory, so it is off by default.

In the quality test the same model took 22.6 s per request on the CPU and 12.4 s on the NPU, before the new output head. The CPU also reads long prompts much more slowly.

## Quality

89 questions in Italian and English on the NPU, one answer each, verdicts read twice. [Exams, other models and method](results/quality-it-en.md)

| Correct answers | happyme531's weights | My recalibrated weights |
| --- | ---: | ---: |
| All (89) | 53 | **61** |
| Italian (43) | 28 | 29 |
| English (46) | 25 | 32 |
| Shell commands (31) | 11 | 16 |
| Everything else (58) | 42 | 45 |

The gain is probable but not proven: 13 answers improved and 5 got worse. In Italian I see no gain.

## Who does what

- **NPU, three cores at 1 GHz.** Matrix products of Qwen3.5 4B, 4-bit and 8-bit weights with 8-bit inputs. The engine submits jobs in batches and collects the partial sums.
- **CPU, four A76 cores at 2.4 GHz.** Attention state, normalization, sampling and everything the NPU cannot do. They also run the GGUF models alone. During a request the service asks the kernel to keep idle cores easy to wake, which saves about 15%.
- **Mali-G610 through Vulkan.** Optional, for selected projections of the GGUF models. The [Bonsai worker](engine/src/engine/native/bonsai/runtime/README.md) chooses by prompt shape.
- **Memory.** All units share the same DDR, and its bandwidth limits generation. The weights stay loaded. For [Inkling](engine/src/engine/native/inkling/README.md), a mixture-of-experts model, the engine keeps recently used experts packed and reuses them.

I tested splits between NPU, Mali and CPU on many projections and keep a split only when the whole request gets faster. [Placement decisions](docs/decisions/placement.md) · [Experiment log](docs/experiments.md)

## Reproduce the results

You need a ROCK 5B+, a 64-bit Linux system on it, root access, about 12 GB of free storage (about 20 if you also build the kernel on it) and SSH from another machine. I run the NPU with nothing connected to HDMI and have not tested it while the board drives a monitor. My board has 24 GB of memory and I have not tried smaller ones. The commands run on the board unless noted. Each step links to a page with the details.

**1. Get the source.**

```sh
git clone --recurse-submodules https://github.com/dongioia/rk3588-npu.git
cd rk3588-npu
```

**2. Build and boot the kernel.** Apply the 21 patches to v7.4, use [my configuration](kernel/config/rock-5b-plus.config) and check the tree against the recorded one. Install it next to your current kernel and boot it once. [Kernel guide](docs/guide/kernel-build.md)

```sh
uname -r    # 7.4.0-npu-repo
```

**3. Build the engine.** [Tools and versions](docs/guide/engine-build.md)

```sh
TARGET=server bash engine/build.sh
```

**4. Get the weights.** Download [my recalibrated weights](https://huggingface.co/dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN) with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), 4.7 GB. Their execution plans are in `service/plans/recalibrated`.

```sh
hf download dongioia/Qwen3.5-4B-W4A8-RK3588-IT-EN \
  --revision 7eebba8174ba7fe4808b10695cd28a90141e3b87 --local-dir models/qwen35-it-en
```

For the comparison, or for Chinese, get the weights I started from, another 4.7 GB. Their plans are in `service/plans/published`. Weights and plans belong together.

```sh
hf download happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588 \
  --revision 1c568f0f49451e950ee31c1f04b39e9d0c2957d5 --local-dir models/qwen35-w4a8
```

**5. Start the service.** The session tool loads the driver, sets the clocks, starts the server as your normal user and puts the board back when you press Ctrl-C. It stops the server on heat, low memory or a kernel fault. [What it does](service/README.md)

```sh
sudo python3 service/rocket_session.py --user "$USER" \
  --binary engine/build/target/release/open_rknpu2_lm_infer \
  --model models/qwen35-it-en --tune-cache service/plans/recalibrated
```

It listens on 127.0.0.1:8080 after two to three minutes. The server runs without root rights, so your user needs access to `/dev/accel/accel0`, usually through the `render` group. To ask clients for a key, export `OPEN_RKNPU_API_KEY` and add `--preserve-env=OPEN_RKNPU_API_KEY` after `sudo`.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Spiegami la marea in due frasi."}],"max_tokens":200,"temperature":0}'
```

**6. Measure speed and quality.** From another shell. The exams need Docker, because they run the shell answers in a container without network. You can run that part on another machine. [Exams and options](evaluation/README.md)

```sh
python3 evaluation/speed.py --base-url http://127.0.0.1:8080 --out speed.json
python3 evaluation/quality.py run --base-url http://127.0.0.1:8080 --out answers.json --exam 1
docker build -t rk3588-npu-eval evaluation
python3 evaluation/quality.py grade answers.json
```

Compare with [service-7.4.json](results/service-7.4.json) and [quality-it-en.json](results/quality-it-en.json). With automatic verdicts my board answered 33 of the 48 questions of exam 1 with the recalibrated weights and 29 with happyme531's. The table above adds 41 short questions from exam 2, and [these commands](evaluation/README.md#reproduce-the-published-comparison) run both. The speed test says whether the answer to the fixed request is the reference text. It must be.

<a id="recalibrate"></a>**7. Recalibrate the weights yourself (optional).** You do not need this to use them. It needs another machine with a 32 GB GPU and about 34 GiB of free memory, and takes about 75 minutes on a Tesla V100. My second run gave the same 4-bit codes and tile geometry. The scales differ by 0.34% on average, because the last training step is not deterministic on the GPU. [Method and commands](conversion/w4a8/README.md)

**8. Go back.** Stop the session and reboot. If you set up the one-time boot as in the kernel guide, the board starts your usual kernel.

For the CPU and Mali models you can skip the kernel. [Build and run GGUF models](docs/guide/quickstart.md)

## Limits

- One board, one session at a time, one request at a time, 4,096 tokens of context.
- The quality tests have one answer per question. Differences of one to three questions mean nothing.
- A few requests pause for up to several seconds. The answers are the same and I have not found the cause.
- The engine depends on two private ioctls and on a submission interface that was never proposed upstream.
- The quality exams ran on 7.4-rc4 with the 8-bit output head. I have not repeated them on Linux 7.4 with the two-pass head. The nine requests of the speed test give the same text with both heads.
- I do not claim that Rocket is faster than Rockchip's own driver.

## Next steps

1. Drop patches as [upstream work](kernel/PENDING.md) replaces them.
2. Propose the batched submission interface upstream, or show that the engine can do without it.
3. Test recovery from a page fault and a bus error, then run the service unattended.
4. Try a mixture-of-experts model on the A76 cores before writing a general NPU backend for it.

## Repository map

| Folder | Content |
| --- | --- |
| [kernel/](kernel/README.md) | Patches, configuration, upstream review, diagnostics |
| [engine/](engine/README.md) | Inference engine and native CPU, Mali and NPU code |
| [service/](service/README.md) | Server launcher, NPU session tool, execution plans, checks |
| [evaluation/](evaluation/README.md) | Italian and English exams, speed test |
| [conversion/](conversion/w4a8/README.md) | Weight recalibration and model checksums |
| [results/](results) | Recorded measurements and build records |
| [docs/](docs/guide/quickstart.md) | Guides, decisions, [older measurements](docs/measurements.md), [experiment log](docs/experiments.md) |

## Credits and licenses

The engine derives from [happyme531's open_rknpu2_lm_infer](https://github.com/happyme531/open_rknpu2_lm_infer) and uses [gregordinary's rocket-userspace](https://github.com/gregordinary/rocket-userspace). My weights start from the 4-bit checkpoint by [happyme531](https://huggingface.co/happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588), from [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B). The register map comes from Tomeu Vizoso's Mesa Rocket driver. Kernel patches are by Igor Paunovic, Midgy Balon, gregordinary and me. [Who wrote which patch](kernel/README.md)

[MIT](LICENSE) covers the top-level documents and the service, evaluation and conversion code. The kernel patches use GPL-2.0 and the engine uses [AGPL-3.0](engine/LICENSE). Models keep their publishers' terms. [Pinned components](components.yaml)
