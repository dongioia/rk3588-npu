# rk3588-npu

I run text inference on a ROCK 5B+ (RK3588). **Qwen3.5 4B W4A8** is the model I run through Rocket for both prefill and generation. I use the four Cortex-A76 cores and optional Mali-G610 compute for the GGUF models. I have tested one board.

[Build, download and run](docs/guide/quickstart.md) · [Kernel](kernel/STATUS.md) · [Engine](engine/README.md) · [Service](service/README.md) · [Model files and licenses](components.yaml)

## Rocket and Linux

[Mainline Rocket](https://docs.kernel.org/accel/rocket/index.html) provides buffer mapping and NPU job submission. My engine uses additional interfaces. I applied [18 patches](kernel/README.md) to Linux **v7.4-rc4** and [verified the resulting tree](results/kernel-series.txt). The [rebuilt system](results/g1-board.txt) reproduced 129/129 reference token IDs. I still need to qualify unmodified Linux, core removal and fault recovery.

| Patches | Credit | Function |
| --- | --- | --- |
| 01–03, 05–08 | Igor Paunovic | Frequency scaling and thermal management |
| 09, 14 | Midgy Balon, backported by gregordinary | IOMMU domain lifetime |
| 10, 11 | gregordinary | Extensible submission interface and batches |
| 04, 12–13, 15–18 | Francesco Saverio Pavone | Board configuration, page-table checks, timeout diagnostics, SCMI clock checks, core pinning and buffer waits |

I adapted 05–07, 09–11 and 14 for this kernel. The [separate Panthor experiment](kernel/GPU-SCMI.md) uses four changes by Jonas Karlman (Kwiboo). I distinguish those builds from the S104-P board runs below. I kept the 18 patches after [checking Armbian 12004 and Midgy Balon’s v11 series](kernel/PENDING.md). Jiaxing Hu’s idle check is a candidate for dynamic clock changes. The product tests use a fixed NPU clock.

Linux now includes [Lucas Tanure’s Rockchip IOMMU fix](https://github.com/torvalds/linux/commit/b62f4603b0d5415d92fec14200e46fdc8ad0c65c). I will [review the overlap with 12](kernel/PENDING.md) before rebasing.

## Engine and Vulkan

- **NPU.** I use a Rust engine derived from [happyme531's work](https://github.com/happyme531/open_rknpu2_lm_infer) and [gregordinary's Rocket userspace library](https://github.com/gregordinary/rocket-userspace/tree/12254e48d965abe50b643109f14f9e0f318eeac6). Its RK3588 encoder uses the [register map from Tomeu Vizoso’s Mesa Rocket driver](https://github.com/gregordinary/rocket-userspace/blob/12254e48d965abe50b643109f14f9e0f318eeac6/README.md#L620-L623). I use direct submissions for block scales and INT32 partial sums. [Mesa Rocket](https://gitlab.freedesktop.org/mesa/mesa/-/blob/39fcb2d6b779a7e61067a9809f45dcbf1c9b5996/src/gallium/drivers/rocket/rkt_ml.c#L234-312) exposes convolution, addition and average pooling through Gallium. The [Qwen service](service/README.md) keeps the model loaded, submits work to three NPU cores and [selects a prompt kernel](results/auto-tail.md) after prefix reuse. I also have an optional [per-core W4 program cache](engine/src/kernels/rocket_t1/W4-PLAN.md). I keep the standard adapter enabled. The experimental W4 plans saved less than 1% on full requests against the native control.
- **CPU.** I use packed ARM kernels for Bonsai and [expert selection and reuse](engine/src/engine/native/inkling/README.md) for Inkling. The [Bonsai worker](engine/src/engine/native/bonsai/runtime/README.md) keeps weights resident, selects prefill by shape and defaults to CPU decode.
- **Mali.** My [experimental GGUF backend](engine/src/engine/native/placement/graph/REQUESTS.md) shares activations across projections and reuses packed weights and recorded Vulkan commands in shared memory. I keep a CPU fallback. Only selected projections move to Mali. I also tested [packed signed dots](engine/src/engine/native/placement/graph/DOT.md) with half the output columns on Mali and half on A76. The rest of the graph runs on CPU.

I keep CPU as the low-latency GGUF default. I prioritize [single-stream generation](docs/decisions/generation.md), starting with Inkling expert projections at one token and the small Q8 models. I track output speed and CPU time per token separately. The estimates use existing timings. For Inkling I verified [two consecutive base-8 DPU projections](kernel/diagnostics/BASE8.md) on Rocket. I keep packed A76 for latency. Nine product submissions gave the lowest Rocket latency in the [base-8 comparison](engine/src/engine/native/placement/TIME8.md).

## Models and performance

### Qwen3.5 4B service

[W4A8 safetensors for RK3588](https://huggingface.co/happyme531/Qwen3.5-4B-W4A8-Mixed-QQQ-Rot-RK3588/tree/1c568f0f49451e950ee31c1f04b39e9d0c2957d5) · [Warm HTTP measurements](results/resident-http.md) · [Short requests and cache](results/paired-service.md)

I report medians of three warm 512-input, 129-output requests. Throughput estimates use the 128 tokens after the first text fragment and include stream closure. The two quantizations produced different text. The first fragment includes more than prefill.

| Backend | First text s | Subsequent tok/s | HTTP total s | Process CPU s |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp CPU Q8_0 | 21.057 | 4.07 | 52.498 | 199.48 |
| Rocket W4A8 | 5.580 | 6.77 | 24.480 | 22.57 |

I also tested [native W4 decode chains](engine/src/kernels/rocket_t1/W4-PLAN.md#qwen35-4b-on-rocket) on three Rocket cores at 1 GHz and A76 cores 4–7 at 2.4 GHz. I used one boot per mode and three warm 512+129 requests per boot. These are medians. Off uses native chains without templates. I kept the standard adapter above as a separate historical result.

| Native chains | Prefill s | Input tok/s | Decode s | Decode tok/s | HTTP s | CPU s | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 off | 5.593 | 91.54 | 20.458 | 6.257 | 26.054 | 22.52 | 86.42 |
| T1 direct | 5.566 | 91.99 | 20.452 | 6.259 | 26.029 | 22.44 | 86.60 |
| T1 shared | 5.588 | 91.62 | 20.259 | 6.318 | 25.859 | 22.45 | 86.79 |
| T3 shared | 5.545 | 92.34 | 22.892 | 5.591 | 28.441 | 24.40 | 85.79 |

I measured 128 model decode calls. CPU usage counts 100% per core. All four modes matched the archived W4A8 logits and sampled states during qualification. Every request matched all 129 IDs. T1 shared saved 0.75% in HTTP time versus T1 off. I prefer serial submission here. [Three submission workers](engine/src/kernels/rocket_t1/W4-PLAN.md#shared-packing-with-three-submission-workers) increased HTTP time by 9.98% and CPU seconds by 8.69% over T1 shared.

### GGUF requests

For the staged and resident comparisons I measured two prompts three times each on S104-P, cores 4–7 at 2.4 GHz, Mali at 1 GHz and Rocket unloaded. I used greedy sampling, a fresh context and CPU prefill. **Staged** copies packed pairs per visit. **Resident** reuses them. Times are means in seconds. Rates divide total processed tokens by total phase time. Request time includes tokenization, sampling, logit capture and rendering. CPU time sums all threads. I exclude model loading and warm-up.

For each file I checked all FP32 logits byte for byte, token IDs, text and CPU recovery on the current and next requests. [Protocol](engine/src/engine/native/placement/graph/REQUESTS.md) · [Individual timings and ranges](engine/src/engine/native/placement/graph/MEASUREMENTS.md). **CPU gave the shortest requests** on this sample. Resident Mali cut CPU time most on Qwen and Gemma.

For the [first request on ARM](engine/src/engine/native/placement/graph/ARM.md) I used a new process per run and a warm file cache. Each candidate appears below its own control. Control numbers identify builds. Each path ran first twice. I averaged four pairs on the first prompt per file, including model and context setup in the last two time columns. Peak RSS is the mean process high-water mark. All sampled logits, IDs and text matched exactly. Stock GGML repacking changed logits on all three files, so I excluded it from timing.

I use packed Q4_K weights for the experimental lxask control and four-row activation packing for Q8_0. Copying all eligible Q8_0 weights cost more than it saved on the first request. The four cores stayed busy during inference. The savings came from running them for less time. I kept the defaults unchanged. [Individual runs](engine/src/engine/native/placement/graph/arm_runs.txt).

For the **Q8_0 decode split** I used four-row ARM prefill and ran four pairs per text with weights resident. I checked every output logit, ID, rendered byte and CPU recovery on the rejected request and the next one. CPU seconds sum all threads. I excluded setup from the resident means. The split cut decode time by 1.69% on each model. I kept it experimental. On the first request with the model loaded, setup raised Gemma time from 5.810 to 6.716 s and Qwen from 6.481 to 7.616 s. [First use, p95 and all projection tests](engine/src/engine/native/placement/graph/DOT.md) · [Individual runs](engine/src/engine/native/placement/graph/dot_runs.txt).

I also timed individual layer-zero pairs on two real inputs, 30 rounds each. These means include input packing, synchronization and output copy in ms. Extract, signed, unrolled and compact run the entire pair on Mali. The 50% column uses compact weights. I tested 25%, 50%, 75% and 100% GPU shares, two or four CPU workers for compact splits and both default and passive OpenMP waiting. The table uses default waiting and four workers.

| Pair | A76 | Extract | Signed | Unrolled | Compact | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma gate/up | 2.671 | 3.946 | 3.658 | 3.695 | 3.150 | 2.601 |
| Qwen gate/up | 2.503 | 3.799 | 3.431 | 3.388 | 2.883 | 2.438 |
| Qwen QKV/gate | 1.732 | 2.476 | 2.307 | 2.294 | 2.037 | 1.670 |

#### Qwen3.5 4B · Q8_0

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 3.171 | 13.72 | 3.780 | 4.23 | 6.967 | 27.565 |
| A76 + Mali staged | 3.171 | 13.72 | 10.166 | 1.57 | 13.353 | 26.573 |
| A76 + Mali resident | 3.172 | 13.72 | 4.722 | 3.39 | 7.909 | 21.281 |

| First request | Prefill s | In tok/s | Decode s | Out tok/s | Request s | Init + request s | CPU s incl. init | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 3.198 | 13.76 | 3.785 | 4.23 | 6.999 | 7.659 | 28.309 | 4549.9 |
| Weights | 2.669 | 16.49 | 3.722 | 4.30 | 6.406 | 7.718 | 28.520 | 8810.7 |
| Control 5 | 3.198 | 13.76 | 3.784 | 4.23 | 6.998 | 7.653 | 28.306 | 4550.1 |
| Registers | 2.998 | 14.68 | 3.779 | 4.23 | 6.792 | 7.444 | 27.493 | 4549.1 |
| Control 6 | 3.197 | 13.76 | 3.781 | 4.23 | 6.994 | 7.642 | 28.289 | 4548.8 |
| Activations | 2.659 | 16.55 | 3.778 | 4.24 | 6.452 | 7.101 | 26.137 | 4556.1 |

| Resident decode test | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 2.676 | 16.26 | 3.808 | 4.20 | 6.503 | 25.575 |
| A76 + Mali 50% | 2.677 | 16.25 | 3.743 | 4.27 | 6.440 | 25.235 |

[Model](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q8_0.gguf) · [Measurements](engine/src/engine/native/placement/graph/requests_qwen.txt) · 44/43 input tokens, 16 decode steps. 32 FFN pairs and 24 QKV/gate pairs per step.

#### Gemma 3 4B IT · Q8_0

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 2.810 | 16.55 | 3.334 | 4.80 | 6.167 | 24.381 |
| A76 + Mali staged | 2.808 | 16.56 | 8.217 | 1.95 | 11.049 | 23.417 |
| A76 + Mali resident | 2.808 | 16.56 | 4.061 | 3.94 | 6.892 | 19.482 |

| First request | Prefill s | In tok/s | Decode s | Out tok/s | Request s | Init + request s | CPU s incl. init | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 2.720 | 16.54 | 3.333 | 4.80 | 6.076 | 6.709 | 24.613 | 4319.6 |
| Weights | 2.316 | 19.43 | 3.250 | 4.92 | 5.589 | 6.855 | 25.125 | 8251.9 |
| Control 5 | 2.717 | 16.56 | 3.356 | 4.77 | 6.095 | 6.725 | 24.696 | 4319.1 |
| Registers | 2.602 | 17.29 | 3.323 | 4.82 | 5.948 | 6.576 | 24.122 | 4318.7 |
| Control 6 | 2.721 | 16.54 | 3.336 | 4.80 | 6.079 | 6.718 | 24.650 | 4321.7 |
| Activations | 2.450 | 18.37 | 3.329 | 4.81 | 5.802 | 6.434 | 23.531 | 4325.7 |

| Resident decode test | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 2.472 | 18.81 | 3.348 | 4.78 | 5.847 | 22.995 |
| A76 + Mali 50% | 2.472 | 18.81 | 3.292 | 4.86 | 5.790 | 22.708 |

[Model](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/blob/5a3566e716d80f709ed7b79817eaf7733d2a1fce/gemma-3-4b-it-Q8_0.gguf) · [Measurements](engine/src/engine/native/placement/graph/requests_gemma.txt) · 45/48 input tokens, 16 decode steps. 34 gate/up pairs per step. [W4 conversion checks](conversion/gemma-quality.md) are separate.

#### lxask Round 4 · Q4_K_M

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 3.187 | 31.53 | 0.381 | 18.39 | 3.579 | 14.216 |
| A76 + Mali staged | 3.188 | 31.53 | 3.357 | 2.09 | 6.556 | 16.607 |
| A76 + Mali resident | 3.187 | 31.53 | 2.888 | 2.42 | 6.087 | 16.139 |

With both contexts loaded I measured 2.783 s per fresh request for the earlier serial pack and 2.556 s for parallel packing with the revised SDOT loop, against 3.584 and 3.589 s respectively. [Two-prompt results and longer inputs](engine/src/engine/native/placement/graph/ARM.md#fresh-contexts-with-the-models-loaded).

I also tested [prefix reuse on the A76s](engine/src/engine/native/placement/graph/PREFIX.md) in a separate build. I ran each question four times per path in alternating order. I checked every FP32 logit, ID and rendered byte against the unsplit prompt. I kept 91 prompt IDs in the same session. Input rates count only newly evaluated rows.

| A76, same build | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh context | 3.192 | 31.48 | 0.382 | 18.33 | 3.585 | 14.242 |
| Prefix hit | 0.324 | 29.35 | 0.382 | 18.31 | 0.715 | 2.808 |

The first request still needs full prefill. With a hit I measured 0.611 s for the date and 0.819 s for disk space. This option is experimental. [Runs, misses and independent questions](engine/src/engine/native/placement/graph/prefix.txt).

| First request | Prefill s | In tok/s | Decode s | Out tok/s | Request s | Init + request s | CPU s incl. init | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 3.150 | 31.43 | 0.332 | 18.09 | 3.492 | 3.825 | 14.191 | 1168.4 |
| Weights | 2.137 | 46.34 | 0.323 | 18.56 | 2.470 | 2.942 | 10.680 | 1758.5 |

[Model](https://github.com/arxhr007/lxask/releases/download/v1.5.18/lxask-round4-Q4_K_M.gguf) · [Measurements](engine/src/engine/native/placement/graph/requests_lxask.txt) · 99/102 input tokens, 6/8 decode steps. 28 gate/up pairs per step. [Rocket still needs CPU work](engine/src/engine/native/lxask/PAIRED.md).

#### Inkling 2 Mini · Unsloth UD-IQ3_XXS

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 10.253 | 4.68 | 4.889 | 3.27 | 15.166 | 60.091 |
| A76 + Mali staged | 10.248 | 4.68 | 6.389 | 2.50 | 16.662 | 60.377 |
| A76 + Mali resident | 10.250 | 4.68 | 5.387 | 2.97 | 15.661 | 59.437 |

[Model](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf) · [Measurements](engine/src/engine/native/placement/graph/requests_unsloth.txt) · 46/50 input tokens, 16 decode steps. 30 Mali and six CPU pairs per step.

For [one resident gate/up projection](engine/src/engine/native/placement/DIGITS.md) I keep the packed A76 path. I measured 109 valid prefill rows on one ROCK 5B+ with four A76s at 2.4 GHz and three Rocket cores at 1 GHz. These are medians over 12 warm rounds with identical FP32 outputs. I verified CPU recovery. I keep the 63-command DPU path disabled after two timeouts. In a separate [18-command test](kernel/diagnostics/MIXED.md), all nine blocks matched. Eight products and ten adds left all four units on the same bank. Thirteen products and five adds left CNA and CORE on a different bank from DPU and RDMA on all three cores. I excluded diagnostic runs from the timings below.

| Mode | Work | Submits | Tasks | IRQs | Median ms | Range ms | CPU ms | CPU range ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 0 | 0 | 5.059 | 5.040–5.983 | 19.898 | 17.363–23.455 |
| S | Three blocks per call | 9 | 54 | 54 | 7.556 | 6.738–7.984 | 10.589 | 10.033–12.311 |
| L | Nine blocks per call | 3 | 54 | 54 | 8.219 | 7.154–8.693 | 13.994 | 13.683–15.002 |
| C | Nine blocks, PC chain | 3 | 54 | 3 | 7.161 | 7.064–7.803 | 14.086 | 13.877–15.521 |

In a separate [base-8 run](engine/src/engine/native/placement/TIME8.md) on the same board and projection, I measured 32 balanced rounds per path at 2.4 GHz A76 and 1 GHz Rocket. I verified every FP32 output and CPU recovery. The table shows medians and ranges. CPU usage counts 100% per core. These are isolated prefill calls. I collected no decode or complete request times in this test.

| Path | Submits | Tasks | IRQs | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 0 | 0 | 0 | 5.450 | 5.405–9.753 | 9.395 | 20.589 | 18.878–24.772 | 363.1 |
| S9 products | 9 | 54 | 9 | 6.303 | 5.704–7.765 | 7.541 | 9.546 | 9.098–12.623 | 153.7 |
| C3 products | 3 | 54 | 3 | 7.404 | 7.121–8.228 | 8.053 | 14.277 | 13.677–16.849 | 194.5 |
| D9 products + DPU | 9 | 162 | 9 | 9.808 | 9.249–11.718 | 11.706 | 8.289 | 7.712–10.469 | 83.9 |

I also ran [three resident experts](engine/src/engine/native/placement/PARALLEL8.md) on the same board and clocks. S9 handles 109 rows in nine submissions while the A76 team handles 50 and 48 rows in T and F. S runs them in sequence. I checked every FP32 value against GGML and tested CPU fallback. These are isolated prefill groups, 32 balanced rounds per path. CPU time and load are medians, with 100% per core.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · four A76 | 10.243 | 9.986–11.397 | 11.253 | 39.609 | 39.551–39.706 | 387.1 |
| S · S9 then four A76 | 11.423 | 10.657–14.227 | 12.843 | 27.377 | 27.002–27.981 | 239.3 |
| T · S9 and three A76 | 10.941 | 10.260–11.843 | 11.653 | 27.810 | 27.146–28.409 | 253.1 |
| F · S9 and four A76 | 10.099 | 9.193–11.487 | 11.178 | 27.833 | 27.153–28.484 | 274.3 |

F saved 29.74% process CPU time across paired rounds. Its median latency gain was 1.62% with 21 wins in 32 rounds. I keep four A76 cores as the default. Generation and complete requests remain unmeasured for this split.

I timed [the end of S9 and a fourth expert](engine/src/engine/native/placement/TAIL8.md) on the same board and clocks. F repeats the three-expert prefill group above with timestamps. The exposed interval had a 4.183 ms median. Of its 4.404 ms mean, 2.151 ms went to the output buffer wait, 1.430 ms to reduction and 0.032 ms to submission on the last stripe to finish each wave.

Only A, S and T below cover all four experts (109, 50, 48 and 47 rows). In S and T, S9 handles 109 rows and the four A76 workers handle the rest. I checked every FP32 output against GGML and tested CPU fallback. Each path has 32 balanced rounds. CPU time and load are medians, with 100% per core.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F · three experts, S9 | 10.143 | 9.545–13.538 | 12.244 | 27.608 | 26.939–28.108 | 270.6 |
| A · four experts, A76 | 12.120 | 11.806–13.489 | 13.105 | 46.450 | 46.399–46.620 | 383.3 |
| S · fourth after S9 | 12.516 | 11.586–13.596 | 13.516 | 36.389 | 35.981–37.351 | 289.8 |
| T · fourth as soon as ready | 12.159 | 11.037–14.900 | 13.861 | 36.678 | 35.632–37.743 | 303.0 |

Starting the fourth expert early saved 4.49% elapsed time against S. Against A it saved 21.12% CPU time and 0.32% elapsed time by median paired ratios, with a higher p95. I keep A76 as the default. These isolated projections give no generation or full-request rate.

I tested [two column splits](engine/src/engine/native/placement/COLUMNS8.md) on the same board, clocks and four resident experts. T starts the fourth expert as soon as the other CPU experts finish. B and C start each worker's first portion after all three S9 submits return in wave two, then resume after all three in wave three. I checked every FP32 value against GGML and verified CPU fallback. These are isolated prefill groups, 32 balanced rounds per path. CPU time and load are medians, with 100% per core.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · four A76 | 12.329 | 12.120–18.782 | 15.388 | 47.983 | 47.878–48.185 | 389.0 |
| T · early start | 12.442 | 11.085–17.955 | 13.935 | 37.427 | 36.362–38.220 | 304.3 |
| B · 192 + 384 | 11.129 | 10.713–15.239 | 13.285 | 38.381 | 37.621–38.968 | 344.7 |
| C · 288 + 288 | 11.143 | 10.500–13.250 | 12.334 | 38.502 | 37.881–39.051 | 345.7 |

C beat A in all 32 rounds. Median paired savings were 10.81% elapsed and 19.79% process CPU time. Against T, C saved 7.67% elapsed but used 2.72% more CPU time. B and C were close. I chose C for the full graph test because of its lower p95.

I tested [288 + 288 in the complete Inkling graph](engine/src/engine/native/placement/GRAPH8.md) on the ROCK 5B+ with four A76 cores at 2.4 GHz, a 256 MiB adaptive cache and three Rocket cores at 1 GHz. Each row averages two warm runs of 128 input tokens and eight greedy decode steps. Total covers the forward calls. CPU seconds sum all threads, with 100% per core. All 18,005,220 logits matched llama.cpp bit for bit, including both CPU recovery checks.

| Text | Path | Prefill s | tok/s | Decode s | tok/s | Total s | CPU s | CPU % pre / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chart | A76 | 18.162 | 7.048 | 2.628 | 3.044 | 20.790 | 81.743 | 393.2 / 393.1 |
| Chart | S9 + A76 | 18.171 | 7.044 | 2.624 | 3.049 | 20.795 | 81.743 | 393.1 / 392.9 |
| Garden | A76 | 18.136 | 7.058 | 2.633 | 3.038 | 20.770 | 81.653 | 393.2 / 393.0 |
| Garden | S9 + A76 | 18.143 | 7.055 | 2.650 | 3.019 | 20.793 | 81.702 | 393.0 / 392.6 |

Three hybrid groups per prompt took 33.72 ms on Chart and 35.83 ms on Garden. Initial bank setup added 396.69 and 385.03 ms respectively, outside the table. Rocket processed about 0.9% of the adaptive gate rows. Decode ran on A76. I saw no repeatable gain in request time or CPU use across four pairs. I keep the CPU default.

My [per-layer profile](engine/src/engine/native/inkling/PROFILE8.md) puts IQ2_S gate/up first at 5.83–5.84 s across 17 visits. I would reuse decoded weights across rows of each expert on A76. These are prefill-only means on the same board, CPU clocks and cache, two warm calls per text and mode, 128 tokens. I kept all 48 state copies in both modes. All states matched stock GGML and final logits matched llama.cpp bit for bit. Rocket and Mali were idle. [Verification calls and individual times](engine/src/engine/native/inkling/runs8.csv) are separate from the means. I did not repeat generation or complete requests.

| Text | A76 profiler | Prefill s | tok/s | CPU s | CPU % |
| --- | --- | ---: | ---: | ---: | ---: |
| Chart | off | 18.001 | 7.111 | 71.072 | 394.8 |
| Chart | on | 17.992 | 7.114 | 71.033 | 394.8 |
| Garden | off | 17.944 | 7.133 | 70.858 | 394.9 |
| Garden | on | 17.957 | 7.128 | 70.882 | 394.7 |

I measured [single-token expert kernels](engine/src/engine/native/inkling/TOKEN.md) on S104-P with four A76s at 2.4 GHz, a 256 MiB adaptive cache budget and no accelerator work. Each row averages two 96-step continuations from the same 128-token context per text. CPU time sums process threads, with 100% per core. All 315,691,524 logits matched llama.cpp bit for bit including checks. I verified intermediate states and the switch back to the CPU control on short continuations. I timed forward steps only. I have no new prefill or full request times.

| Text | Mode | ms/token | tok/s | CPU ms/token | CPU % | FFN ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Porto | Original | 323.71 | 3.089 | 1275.37 | 394.0 | 186.71 | 330.30 |
| Porto | Gate/up | 319.63 | 3.129 | 1256.91 | 393.2 | 183.05 | 323.58 |
| Porto | Down | 322.06 | 3.105 | 1268.92 | 394.0 | 184.84 | 328.69 |
| Porto | Both | 318.24 | 3.142 | 1251.31 | 393.2 | 181.59 | 322.31 |
| Queue | Original | 323.45 | 3.092 | 1274.66 | 394.1 | 186.61 | 329.67 |
| Queue | Gate/up | 320.04 | 3.125 | 1257.48 | 392.9 | 183.32 | 326.13 |
| Queue | Down | 322.64 | 3.099 | 1268.77 | 393.2 | 185.45 | 328.92 |
| Queue | Both | 317.79 | 3.147 | 1249.51 | 393.2 | 181.32 | 321.97 |

I measured 3.090 steps/s on the original path and 3.145 with both kernels (+1.75%). Process CPU time fell from 1,275.01 to 1,250.41 ms per step (−1.93%). Both kernels together won all four pairs, saving 1.64–1.80% elapsed time. Gate/up alone won four pairs and down alone won three. I keep both kernels opt-in. The gain falls short of my 10% planning example and leaves nearly four cores busy.

<details>
<summary>Short expert kernel trials, including slower paths</summary>

I used four A76s with no retained expert panels and two eight-step runs per mode on each text. P1 tested per-pair signs and half conversion of down scales. P2 batched the signs and moved scaling to the input. P3 paired down columns. P4 added IQ3_XXS and unrolled the down loop. I compared full logits on each path. Compare each candidate with its own original column. [Per-text samples, ranges and CPU load](engine/src/engine/native/inkling/token_runs/report.txt).

Each cell gives ms/token, tokens/s and process CPU ms/token across both texts.

| Eight-step build | Original | Gate/up | Down | Both |
| --- | ---: | ---: | ---: | ---: |
| P1 | 316.31 / 3.161 / 1250.69 | 319.05 / 3.134 / 1261.64 | 318.26 / 3.142 / 1258.21 | 320.90 / 3.116 / 1269.00 |
| P2 | 321.16 / 3.114 / 1269.00 | 314.39 / 3.181 / 1242.26 | 323.14 / 3.095 / 1277.86 | 318.90 / 3.136 / 1260.34 |
| P3 | 320.68 / 3.118 / 1267.46 | 318.03 / 3.144 / 1256.34 | 329.81 / 3.032 / 1303.46 | 324.76 / 3.079 / 1283.55 |
| P4 | 327.03 / 3.058 / 1293.00 | 314.23 / 3.182 / 1241.88 | 325.29 / 3.074 / 1286.20 | 312.85 / 3.196 / 1236.00 |

</details>

#### Inkling 2 Mini · ISTA IQ3_S

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Request s | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 11.792 | 4.07 | 5.018 | 3.19 | 16.835 | 66.728 |
| A76 + Mali staged | 11.788 | 4.07 | 8.878 | 1.80 | 20.690 | 69.058 |
| A76 + Mali resident | 11.788 | 4.07 | 7.075 | 2.26 | 18.887 | 67.284 |

[Model](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf) · [Measurements](engine/src/engine/native/placement/graph/requests_ista-mixed.txt) · 46/50 input tokens, 16 decode steps. 48 Q/gate pairs per step using Q4_K, Q5_K, Q6_K and IQ4_XS.

### Single-stream generation

I ran [these decode comparisons](engine/src/engine/native/placement/graph/STREAM.md) on the same board with empty contexts and loaded GGUF files. I used two texts and three rounds per path (four in the first Gemma run). The second Gemma run tests blocking waits. Inkling uses seven input IDs and eight decode steps. The other files use the complete prompts and 16 steps, except lxask with six or eight. I compared FP32 logits, token IDs and text byte for byte. [Individual runs](engine/src/engine/native/placement/graph/stream_runs.txt) include the slower paths and recovery checks.

I used four A76s throughout the graph except during selected Mali pairs. **Mali + 2** keeps two A76s on the CPU half of those pairs and blocks the idle workers. That saved about 20–22% of decode CPU time versus ARM on Gemma and Qwen3.5. **Mali + 4** gave the highest speed on these files. I kept the defaults. The 256 and 16 row choices change work scheduling during decode. The latter also uses a four-output kernel on eligible Q8_0 matrices.

| File | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | Decode CPU s | Total CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 | ARM | 2.499 | 18.61 | 3.352 | 4.77 | 5.873 | 13.167 | 22.956 |
| Gemma 3 | 256 rows | 2.458 | 18.92 | 3.338 | 4.79 | 5.819 | 13.112 | 22.887 |
| Gemma 3 | 16 rows + Q8 tile | 2.458 | 18.92 | 3.660 | 4.37 | 6.140 | 14.315 | 24.076 |
| Gemma 3 | Mali + 4 | 2.456 | 18.93 | 3.294 | 4.86 | 5.773 | 12.869 | 22.641 |
| Gemma 3 (park) | ARM | 2.456 | 18.93 | 3.338 | 4.79 | 5.817 | 13.128 | 22.907 |
| Gemma 3 (park) | Mali + 4 | 2.457 | 18.93 | 3.274 | 4.89 | 5.754 | 12.830 | 22.608 |
| Gemma 3 (park) | Mali + 2 | 2.458 | 18.92 | 3.402 | 4.70 | 5.883 | 10.534 | 20.307 |
| Qwen3.5 | ARM | 2.664 | 16.33 | 3.801 | 4.21 | 6.480 | 14.934 | 25.518 |
| Qwen3.5 | 256 rows | 2.663 | 16.33 | 3.796 | 4.22 | 6.475 | 14.910 | 25.495 |
| Qwen3.5 | 16 rows + Q8 tile | 2.663 | 16.33 | 4.175 | 3.83 | 6.854 | 16.332 | 26.907 |
| Qwen3.5 | Mali + 4 | 2.662 | 16.34 | 3.741 | 4.28 | 6.419 | 14.611 | 25.187 |
| Qwen3.5 | Mali + 2 | 2.662 | 16.34 | 3.902 | 4.10 | 6.580 | 11.669 | 22.255 |
| lxask | ARM | 3.200 | 31.41 | 0.389 | 18.00 | 3.600 | 1.513 | 14.262 |
| lxask | 256 rows | 3.199 | 31.41 | 0.379 | 18.46 | 3.590 | 1.477 | 14.225 |
| lxask | 16 rows + Q8 tile | 3.200 | 31.41 | 0.412 | 17.01 | 3.622 | 1.598 | 14.345 |
| Inkling Unsloth | ARM | 1.610 | 4.35 | 2.481 | 3.22 | 4.111 | 9.698 | 16.068 |
| Inkling Unsloth | 256 rows | 1.611 | 4.34 | 2.443 | 3.27 | 4.074 | 9.531 | 15.903 |
| Inkling Unsloth | 16 rows + Q8 tile | 1.611 | 4.34 | 2.613 | 3.06 | 4.245 | 10.200 | 16.573 |
| Inkling ISTA | ARM | 1.813 | 3.86 | 2.520 | 3.17 | 4.353 | 9.861 | 17.038 |
| Inkling ISTA | 256 rows | 1.810 | 3.87 | 2.479 | 3.23 | 4.309 | 9.680 | 16.851 |
| Inkling ISTA | 16 rows + Q8 tile | 1.811 | 3.87 | 2.642 | 3.03 | 4.474 | 10.322 | 17.496 |
| SmolLM2 135M | ARM | 0.129 | 422.09 | 0.142 | 112.60 | 0.276 | 0.553 | 1.069 |
| SmolLM2 135M | 256 rows | 0.129 | 422.58 | 0.141 | 113.51 | 0.274 | 0.551 | 1.066 |
| SmolLM2 135M | 16 rows + Q8 tile | 0.130 | 420.76 | 0.154 | 103.62 | 0.288 | 0.601 | 1.118 |
| SmolLM2 360M | ARM | 0.356 | 153.21 | 0.339 | 47.16 | 0.701 | 1.334 | 2.746 |
| SmolLM2 360M | 256 rows | 0.355 | 153.49 | 0.341 | 46.92 | 0.702 | 1.329 | 2.749 |
| SmolLM2 360M | 16 rows + Q8 tile | 0.356 | 153.15 | 0.371 | 43.15 | 0.732 | 1.450 | 2.869 |
| Qwen2.5 0.5B | ARM | 0.376 | 138.21 | 0.446 | 35.88 | 0.830 | 1.716 | 3.248 |
| Qwen2.5 0.5B | 256 rows | 0.376 | 138.17 | 0.447 | 35.79 | 0.831 | 1.722 | 3.254 |
| Qwen2.5 0.5B | 16 rows + Q8 tile | 0.377 | 138.01 | 0.493 | 32.46 | 0.878 | 1.899 | 3.428 |

#### Small dense Q8_0

I ran [these kernels](engine/src/engine/native/placement/graph/SMALL.md) on four A76s at 2.4 GHz and Mali at 1 GHz. Each row covers three rounds on each of two prompts, 16 decode steps per request, resident weights and fresh contexts. I checked every logit, token ID and text byte plus forced CPU recovery. CPU % counts 100 per core during decode. The Mali fraction covers gate/up columns only. I keep ARM as the default. Sharing one input won all six comparisons on 360M. [Paired results and ranges](engine/src/engine/native/placement/graph/small.csv).

| Model | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | CPU ms/token | CPU % | Request CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | ARM | 0.129 | 422.97 | 0.139 | 115.29 | 0.272 | 33.85 | 390.3 | 1.055 |
| SmolLM2 135M | Shared input | 0.129 | 423.73 | 0.139 | 114.90 | 0.272 | 33.81 | 388.5 | 1.055 |
| SmolLM2 135M | ARM tile | 0.129 | 422.38 | 0.150 | 106.93 | 0.283 | 36.40 | 389.2 | 1.099 |
| SmolLM2 135M | ARM panels | 0.129 | 423.46 | 0.141 | 113.81 | 0.274 | 34.20 | 389.2 | 1.062 |
| SmolLM2 135M | Mali 50% + 4 | 0.129 | 424.26 | 0.203 | 78.74 | 0.336 | 45.29 | 356.6 | 1.242 |
| SmolLM2 135M | Mali 50% + 3 | 0.129 | 423.10 | 0.346 | 46.20 | 0.480 | 57.69 | 266.5 | 1.439 |
| SmolLM2 135M | Mali 25% + 3 | 0.129 | 422.80 | 0.351 | 45.59 | 0.484 | 61.92 | 282.3 | 1.505 |
| SmolLM2 360M | ARM | 0.355 | 153.65 | 0.343 | 46.69 | 0.703 | 83.50 | 389.9 | 2.748 |
| SmolLM2 360M | Shared input | 0.355 | 153.49 | 0.335 | 47.79 | 0.696 | 81.87 | 391.3 | 2.723 |
| SmolLM2 360M | ARM tile | 0.354 | 153.76 | 0.368 | 43.50 | 0.728 | 89.80 | 390.7 | 2.850 |
| SmolLM2 360M | ARM panels | 0.354 | 153.83 | 0.346 | 46.25 | 0.706 | 84.60 | 391.2 | 2.764 |
| SmolLM2 360M | Mali 50% + 4 | 0.355 | 153.39 | 0.376 | 42.53 | 0.737 | 89.21 | 379.4 | 2.839 |
| SmolLM2 360M | Mali 50% + 3 | 0.358 | 152.37 | 0.453 | 35.31 | 0.817 | 89.64 | 316.5 | 2.849 |
| SmolLM2 360M | Mali 25% + 3 | 0.355 | 153.66 | 0.364 | 43.94 | 0.725 | 80.40 | 353.3 | 2.699 |
| Qwen2.5 0.5B | ARM | 0.376 | 138.19 | 0.446 | 35.92 | 0.830 | 107.22 | 385.1 | 3.244 |
| Qwen2.5 0.5B | Shared input | 0.377 | 138.10 | 0.444 | 36.06 | 0.828 | 107.03 | 386.0 | 3.241 |
| Qwen2.5 0.5B | ARM tile | 0.377 | 138.11 | 0.492 | 32.55 | 0.876 | 118.52 | 385.7 | 3.421 |
| Qwen2.5 0.5B | ARM panels | 0.377 | 137.94 | 0.454 | 35.22 | 0.839 | 109.54 | 385.8 | 3.281 |
| Qwen2.5 0.5B | Mali 50% + 4 | 0.378 | 137.75 | 0.469 | 34.13 | 0.854 | 112.24 | 383.0 | 3.323 |
| Qwen2.5 0.5B | Mali 50% + 3 | 0.377 | 137.88 | 0.520 | 30.78 | 0.905 | 106.96 | 329.2 | 3.242 |
| Qwen2.5 0.5B | Mali 25% + 3 | 0.377 | 137.98 | 0.474 | 33.76 | 0.859 | 103.63 | 349.8 | 3.186 |

I screened [Rocket at 1 GHz](engine/src/engine/native/placement/graph/rocket_small.csv) separately on 1,152 gate columns with exact INT32 and FP32 checks. The slice exceeded the average whole ARM gate/up pair on all three files. I excluded it from full requests.

| File | ARM pair µs | Rocket slice µs | Slice CPU µs |
| --- | ---: | ---: | ---: |
| 135M | 94.67 | 891.43 | 501.96 |
| 360M | 257.16 | 1637.25 | 750.28 |
| Qwen 0.5B | 452.36 | 1524.21 | 704.56 |

#### Small Q8_0 with the whole gate/up pair on Mali

I repeated the same two prompts and three rounds with a fresh ARM control. I checked the full logits, IDs, text and forced fallback again. **Mali pair** sends both projections in one dispatch per layer. **ARM static** uses GGML dots with fixed output ranges. I kept the same clocks, 16 steps and CPU accounting. [Code and method](engine/src/engine/native/placement/graph/SMALL.md#whole-pairs-and-static-scheduling) · [Paired ranges](engine/src/engine/native/placement/graph/whole/small.csv).

| Model | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | CPU ms/token | CPU % | Request CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | ARM | 0.130 | 420.98 | 0.140 | 114.51 | 0.274 | 33.80 | 387.0 | 1.058 |
| SmolLM2 135M | Shared input | 0.128 | 424.51 | 0.141 | 113.57 | 0.274 | 34.04 | 386.6 | 1.060 |
| SmolLM2 135M | Mali 50% + 4 | 0.129 | 422.81 | 0.204 | 78.41 | 0.337 | 45.71 | 358.4 | 1.247 |
| SmolLM2 135M | Mali pair | 0.129 | 422.83 | 0.405 | 39.54 | 0.538 | 59.73 | 236.2 | 1.473 |
| SmolLM2 135M | ARM static | 0.129 | 424.22 | 0.141 | 113.38 | 0.274 | 34.20 | 387.8 | 1.060 |
| SmolLM2 360M | ARM | 0.353 | 154.25 | 0.335 | 47.78 | 0.694 | 81.81 | 390.9 | 2.716 |
| SmolLM2 360M | Shared input | 0.354 | 153.75 | 0.331 | 48.33 | 0.691 | 80.98 | 391.3 | 2.704 |
| SmolLM2 360M | Mali 50% + 4 | 0.354 | 153.91 | 0.374 | 42.79 | 0.734 | 88.92 | 380.5 | 2.828 |
| SmolLM2 360M | Mali pair | 0.354 | 153.88 | 0.543 | 29.47 | 0.903 | 75.01 | 221.1 | 2.611 |
| SmolLM2 360M | ARM static | 0.354 | 153.81 | 0.333 | 48.05 | 0.693 | 81.67 | 392.4 | 2.712 |
| Qwen2.5 0.5B | ARM | 0.376 | 138.32 | 0.445 | 35.93 | 0.829 | 107.21 | 385.2 | 3.243 |
| Qwen2.5 0.5B | Shared input | 0.376 | 138.22 | 0.448 | 35.74 | 0.832 | 107.68 | 384.9 | 3.252 |
| Qwen2.5 0.5B | Mali 50% + 4 | 0.377 | 137.86 | 0.473 | 33.80 | 0.859 | 112.88 | 381.5 | 3.335 |
| Qwen2.5 0.5B | Mali pair | 0.376 | 138.15 | 0.578 | 27.67 | 0.963 | 77.54 | 214.5 | 2.766 |
| Qwen2.5 0.5B | ARM static | 0.376 | 138.23 | 0.445 | 35.94 | 0.829 | 107.39 | 385.9 | 3.244 |

I favor ARM for speed. Sharing the input won 11 of 12 comparisons on 360M across the two builds. Moving the whole pair to Mali cut Qwen CPU time per token by 27.7% and reduced output speed by 23.0%. On 135M the same change increased CPU time per token despite lower utilization. I kept both options experimental.

#### Q8_0 gate, up and down weights

I ran [these A76 layouts](engine/src/engine/native/placement/graph/TRAFFIC.md) on S104-P at 2.4 GHz with the same two prompts, three rounds and 16 steps. I checked all FP32 logits, IDs, text and CPU fallback. Delta stores eight scales in 14 bytes with an exception table. It saved 0.73–0.74% of the encoded weight bytes in those projections and lost speed against GGML on every pair. I kept ARM as the default. CPU % counts 100 per core. [Results and ranges](engine/src/engine/native/placement/graph/traffic.csv).

| Model | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | CPU ms/token | CPU % | Request CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | ARM | 0.129 | 423.21 | 0.137 | 116.66 | 0.270 | 33.33 | 388.9 | 1.049 |
| SmolLM2 135M | Shared input | 0.129 | 422.32 | 0.138 | 115.59 | 0.272 | 33.65 | 388.9 | 1.053 |
| SmolLM2 135M | Aligned | 0.128 | 424.73 | 0.144 | 111.08 | 0.277 | 34.82 | 386.8 | 1.071 |
| SmolLM2 135M | Delta | 0.128 | 424.74 | 0.142 | 112.37 | 0.275 | 34.57 | 388.5 | 1.066 |
| SmolLM2 360M | ARM | 0.354 | 153.79 | 0.336 | 47.65 | 0.696 | 82.27 | 392.0 | 2.724 |
| SmolLM2 360M | Shared input | 0.354 | 153.74 | 0.333 | 48.08 | 0.693 | 81.67 | 392.6 | 2.714 |
| SmolLM2 360M | Aligned | 0.355 | 153.64 | 0.348 | 46.02 | 0.708 | 84.84 | 390.5 | 2.766 |
| SmolLM2 360M | Delta | 0.354 | 153.79 | 0.345 | 46.32 | 0.706 | 84.54 | 391.6 | 2.759 |
| Qwen2.5 0.5B | ARM | 0.375 | 138.55 | 0.441 | 36.33 | 0.824 | 106.18 | 385.7 | 3.225 |
| Qwen2.5 0.5B | Shared input | 0.376 | 138.36 | 0.440 | 36.40 | 0.823 | 106.05 | 386.0 | 3.223 |
| Qwen2.5 0.5B | Aligned | 0.376 | 138.36 | 0.455 | 35.16 | 0.839 | 109.46 | 384.8 | 3.277 |
| Qwen2.5 0.5B | Delta | 0.375 | 138.52 | 0.449 | 35.67 | 0.832 | 108.12 | 385.6 | 3.255 |

#### Q8_0 with A76 counters enabled

I repeated the same four paths, two texts, three rounds and 16 steps at 2.4 GHz. I rechecked logits, IDs, text and CPU recovery. With separate code and scale arrays, Delta increased median paired L2 refills by 15.7–16.4% over GGML across the three files. I measured [whole generation loops](engine/src/engine/native/placement/graph/TRAFFIC.md#a76-cache-refills) including sampling. [Counts and ranges](engine/src/engine/native/placement/graph/refills.csv).

| Model | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | CPU ms/token | CPU % | Request CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | ARM | 0.129 | 421.57 | 0.142 | 112.81 | 0.276 | 34.47 | 388.9 | 1.067 |
| SmolLM2 135M | Shared input | 0.129 | 422.57 | 0.142 | 112.70 | 0.275 | 34.45 | 388.3 | 1.067 |
| SmolLM2 135M | Aligned | 0.129 | 423.88 | 0.149 | 107.67 | 0.282 | 35.78 | 385.2 | 1.089 |
| SmolLM2 135M | Delta | 0.129 | 422.84 | 0.145 | 110.09 | 0.279 | 34.60 | 380.9 | 1.078 |
| SmolLM2 360M | ARM | 0.355 | 153.56 | 0.338 | 47.33 | 0.699 | 82.81 | 391.9 | 2.734 |
| SmolLM2 360M | Shared input | 0.355 | 153.49 | 0.336 | 47.56 | 0.697 | 82.34 | 391.6 | 2.727 |
| SmolLM2 360M | Aligned | 0.356 | 153.11 | 0.346 | 46.21 | 0.708 | 84.83 | 392.0 | 2.770 |
| SmolLM2 360M | Delta | 0.355 | 153.64 | 0.345 | 46.32 | 0.706 | 84.38 | 390.8 | 2.761 |
| Qwen2.5 0.5B | ARM | 0.376 | 138.32 | 0.441 | 36.30 | 0.825 | 106.25 | 385.7 | 3.227 |
| Qwen2.5 0.5B | Shared input | 0.377 | 138.08 | 0.444 | 36.05 | 0.828 | 107.27 | 386.7 | 3.242 |
| Qwen2.5 0.5B | Aligned | 0.377 | 137.97 | 0.455 | 35.19 | 0.840 | 109.51 | 385.3 | 3.281 |
| Qwen2.5 0.5B | Delta | 0.376 | 138.14 | 0.449 | 35.64 | 0.833 | 108.33 | 386.1 | 3.260 |

#### Q8_0 with contiguous records

I repeated the A76 counter run at 2.4 GHz with each scale record next to its 256 codes. I checked the same two prompts, three rounds, 16 steps, logits, IDs, text and CPU recovery. Inline delta improved generation speed in 6/6 pairs on 360M, 5/6 on Qwen and 2/6 on 135M. It still raised median L2 refills by 7.1–9.5% against GGML. I kept the original default. [Method](engine/src/engine/native/placement/graph/TRAFFIC.md#contiguous-records) · [Paired results](engine/src/engine/native/placement/graph/inline.csv).

| Model | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | CPU ms/token | CPU % | Request CPU s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | ARM | 0.130 | 418.92 | 0.142 | 112.95 | 0.276 | 34.46 | 389.2 | 1.069 |
| SmolLM2 135M | Shared input | 0.129 | 422.19 | 0.147 | 108.50 | 0.281 | 35.56 | 385.9 | 1.085 |
| SmolLM2 135M | Inline FP16 | 0.131 | 417.73 | 0.140 | 114.20 | 0.275 | 34.20 | 390.5 | 1.066 |
| SmolLM2 135M | Inline delta | 0.129 | 422.17 | 0.142 | 112.57 | 0.276 | 34.39 | 387.1 | 1.066 |
| SmolLM2 360M | ARM | 0.355 | 153.40 | 0.342 | 46.83 | 0.703 | 83.29 | 390.1 | 2.750 |
| SmolLM2 360M | Shared input | 0.356 | 153.06 | 0.338 | 47.38 | 0.700 | 82.58 | 391.2 | 2.737 |
| SmolLM2 360M | Inline FP16 | 0.356 | 152.88 | 0.338 | 47.35 | 0.700 | 82.53 | 390.8 | 2.738 |
| SmolLM2 360M | Inline delta | 0.355 | 153.39 | 0.338 | 47.31 | 0.699 | 82.39 | 389.8 | 2.735 |
| Qwen2.5 0.5B | ARM | 0.378 | 137.75 | 0.448 | 35.74 | 0.833 | 107.46 | 384.1 | 3.253 |
| Qwen2.5 0.5B | Shared input | 0.377 | 137.81 | 0.445 | 35.97 | 0.830 | 107.35 | 386.1 | 3.248 |
| Qwen2.5 0.5B | Inline FP16 | 0.379 | 137.38 | 0.440 | 36.41 | 0.826 | 105.91 | 385.6 | 3.227 |
| Qwen2.5 0.5B | Inline delta | 0.377 | 137.77 | 0.442 | 36.23 | 0.827 | 106.21 | 384.7 | 3.232 |

### Ternary Bonsai · Q2_0

I measured **forward time only** for 64 prompt tokens and 16 decode steps. I exclude sampling, setup and output checks. The [CPU references](engine/src/engine/native/bonsai/PANELS.md) and the Mali comparisons come from separate runs. I checked logits and choices against stock GGML. Paired combines feed-forward gate and up. Joint also combines QKV and attention gate. I use CPU recovery if Mali fails.

#### Bonsai 2 9B

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Forward s |
| --- | ---: | ---: | ---: | ---: | ---: |
| GGML CPU | 16.511 | 3.88 | 5.146 | 3.11 | 21.657 |
| Packed A76 | 9.924 | 6.45 | 4.849 | 3.30 | 14.773 |
| Mali paired, 144 submits | 6.418 | 9.97 | 4.012 | 3.99 | 10.430 |
| Mali joint, 120 submits | 6.418 | 9.97 | 3.828 | 4.18 | 10.246 |

[Model](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/blob/82265ccc78ddaac4700286a35e9badcc32376dd9/Ternary-Bonsai-2-9B-Q2_0.gguf) · [A76 + Mali measurements](engine/src/engine/native/bonsai/runtime/RECURRENT.md) · Eight warm pairs on four texts. I prefer joint when I select Mali decode.

I tested [resident weight order](engine/src/engine/native/bonsai/runtime/LAYOUT.md) on 4 warm pairs in fixed order. I keep interleaving opt-in.

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Forward s | Decode CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint, original | 6.424 | 9.96 | 3.881 | 4.12 | 10.305 | 10.866 |
| Joint, interleaved | 6.418 | 9.97 | 3.158 | 5.07 | 9.577 | 11.150 |

#### Bonsai 2.5 27B

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Forward s |
| --- | ---: | ---: | ---: | ---: | ---: |
| GGML CPU | 58.634 | 1.09 | 16.513 | 0.97 | 75.147 |
| Packed A76 | 34.829 | 1.84 | 15.240 | 1.05 | 50.069 |
| Mali paired, 288 submits | 22.180 | 2.89 | 11.242 | 1.42 | 33.422 |
| Mali joint, 240 submits | 22.181 | 2.89 | 10.715 | 1.49 | 32.896 |

[Model](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-Q2_0.gguf) · [A76 + Mali measurements](engine/src/engine/native/bonsai/runtime/WIDE.md) · Two warm pairs on two texts. I keep joint optional.

I tested [resident weight order](engine/src/engine/native/bonsai/runtime/LAYOUT.md) on 2 warm pairs in fixed order. I keep interleaving opt-in.

| Configuration | Prefill s | Input tok/s | Decode s | Output tok/s | Forward s | Decode CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint, original | 22.179 | 2.89 | 10.831 | 1.48 | 33.010 | 39.109 |
| Joint, interleaved | 22.163 | 2.89 | 10.649 | 1.50 | 32.812 | 39.324 |

## Build and run

I use the [quick start](docs/guide/quickstart.md) for kernel patches, local builds, model downloads and task examples. The [kernel build](docs/guide/kernel-build.md) and [service setup](service/README.md) cover configuration and deployment. I keep generated commands as text for review.

## Licenses

[MIT](LICENSE) covers the top-level documents and original service code. The kernel patches use GPL-2.0 and the engine uses [AGPL-3.0](engine/LICENSE). See [component credits](components.yaml) and each publisher's terms for model licenses.
