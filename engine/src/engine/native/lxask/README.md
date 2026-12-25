# Resident lxask on RK3588

I use four Cortex-A76 cores for interactive requests. The hybrid
paths are experiments. The resident Qwen service runs separately.

## 25 December · Guesses checked by the model

The [program in draft/](draft/README.md) guesses tokens from example
commands and checks up to eight in one pass, with new four-row kernels
for the A76. An answer takes 0.89 s instead of 1.33 s on average, over
125 questions. This is the program I recommend.

## T5.28 · Scaled pairs during decode

I verified exact scaled pair sums inside Rocket during both prefill
and single-token decode. With K512 in both phases, I measured
13.712 decode steps/s and 1,808.76 ms per request against 16.801
and 1,708.80 ms on CPU. The weights for the selected channels grew
eightfold over the K64 INT8 layout. I kept interactive requests on CPU.

[Full comparison](PAIRED.md) · [Run log](paired/measurements.json)

## Decision after T5.27

I compared seven ways to split the up projection in blocks 0, 13
and 26. The selector chose CPU for all three. I checked every
logit against unmodified llama.cpp with the same Q4_K_M file.

| What I timed | Result | Decision |
| --- | --- | --- |
| Complete request, same boot | CPU 1,709.42 ms, fastest hybrid 1,711.18 ms | Keep CPU. Four runs per mode cannot resolve a 0.10% gap. |
| Reduction across three blocks, 32 rows | K64 fell from 8.90 to 7.55 ms | Keep compact minima and scale differences as the experimental baseline R. |
| Best K32 reduction at 32 rows | 9.44 ms with staging | Removing repeated dots doubled partial output to 27 MiB per projection. |

I kept Mali idle in T5.27. The longest Rocket window covered 1.88%
of prefill, including host overhead. I have no hardware busy-cycle count.
The separate INT8 screen changed the projections, so I excluded it
from the bitwise comparison.

## Experiment index

| Tests | Evidence |
| --- | --- |
| 25 December | [Checked guesses and four-row A76 kernels](draft/README.md) |
| T5.28 | [K512 paired accumulation and decode](PAIRED.md) |
| T5.27 | [K32 and K64](PLANES32.md) and [raw measurements](planes32/measurements.json) |
| T5.25–26 | [CPU and Mali remainders](COLUMNS.md) and [per-block placement](TEAM.md) |
| T5.23–24 | [Paired sums](FOLD.md) and [Mali launch timing](FENCE.md) |
| T5.21–22 | [Direct reduction](STREAM.md) and [weight layout](TILES.md) |
| T5.19–20 | [Intermediate layers](MIDDLE.md) and [wider tasks](WIDE.md) |

## T5.18 · Original five-request comparison

The following measurements use a different prompt mix and split.
Compare backends within this table. T5.27 used two prompts and
64 fresh prefill tokens per request.

I kept four A76 cores as the default. Adding Mali and Rocket raised
mean latency by 13.84 ms (1.45%). Only the date request finished
faster on both hybrid passes. That difference is too small to
establish a reliable advantage.

| Request | CPU, ms | CPU + Mali + Rocket, ms |
| --- | ---: | ---: |
| Current date | 596.48 | 588.63 |
| Disk space | 752.47 | 771.61 |
| Top five processes by memory, in Italian | 1,785.63 | 1,819.21 |
| Kernel version | 738.26 | 746.81 |
| Line count, in Italian | 900.36 | 916.16 |
| Mean | 954.64 | 968.48 |

Time to first token averaged 283.38 and 285.28 ms. After that token
I measured 16.69 and 16.39 steps/s respectively, counting the end
marker. [Measurements](measurements.json) list the backend, question
index, number of predictions, first token time and total time in ms.
I used C, H, H, C order. Each pass matched all 68 tokens and
10,331,648 logits bit for bit, including warmup. The control checks
the original library's output in the same process as the hybrid path.

I recorded 136 Mali dispatches and 816 Rocket submissions containing
39,168 tasks. The Rocket interrupt delta matched. I excluded 141,054
interrupts from a separate qualification. The guard checked CPU
affinity and clocks 199 times. In 27 independent samples the two A76
clusters reported 2.4 GHz and both accelerators reported 1 GHz. I
used the T5.17 experimental boot and restored the ordinary profile.
I did not change the default service.

The hybrid path moves 5.64% of the vocabulary rows. Expanding signed
weights for Mali costs more bytes per row than Q6_K. The next test
should time submission, waits and reduction separately before changing
the split. These measurements cannot isolate any one cause.

## What runs

I used the [lxask v1.5.18](https://github.com/arxhr007/lxask/tree/5d72cf7d940beb508b0b0305ecb5d7a33241cba8)
single-question format by arxhr007 (MIT). I read ANSWER_SYSTEM
from the user's copy of prompt.rs at build time. The executable keeps
the Round 4 Q4_K_M model and its KV cache in memory. It prints a
suggestion as a Bash code block. It never runs the command.
The interface omits retrieval, splitting, retries, history and the
official socket protocol. The first token can be a Markdown delimiter.

I used llama.cpp 7b923e60af99239b876f33c192b736623ab573cf (MIT)
for the Qwen2 graph, tokenizer and sampler. A private GGML CPU build
hands the last 8,576 rows of the tied Q6_K output matrix to this
engine for single-vector projections. The original source and build
remain unchanged. This adapter assumes one model and one request
at a time.

* The four Cortex-A76 cores compute 143,360 rows with GGML.
* Mali computes 8,192 rows with packed signed int8 dot products.
* Rocket computes 384 rows in 96 groups. I pad each group of 16 to
  32 and use one active row in a tile of four. Only one eighth of
  those input slots carry useful data.
* ARM applies the original Q6_K scales to the integer partials and
  accumulates six superblocks in order. The model stays at its original
  quantization. Buffer setup happens once. Each step still starts a
  host task and waits for both devices.

## Comparison

The independent run loads the original llama.cpp and GGML libraries.
I record each sampled token and its entire unmodified float32 logit
vector, including the first prediction and the end marker. The private
backend runs the control with the callback disabled. A byte comparison
checks both paths against the original. This tests the pinned library.
The official lxask executable does not expose its logits.

I reset the cache before each series and warm it with “print the hostname”.
I reuse the common prompt prefix between requests. The context holds
2,048 tokens. Both batch sizes are 512, flash attention is disabled
and greedy selection uses a 1.1 penalty over the last 64 generated
tokens. Both timers include tokenization, evaluation, logit capture
and sampling. They exclude loading, warmup, file I/O, comparison and
terminal rendering. The first timer stops at the first sampled token,
the second at end of generation. Two passes per mode give a small
paired sample. I did not measure the duration of hardware overlap.

## Reproduction on a guarded ROCK 5B+

I built the [engine provider](../../../../build.sh) first. OUT points
to its build directory. LX_GGML contains the pinned checkout in src
and a shared Release Ninja build in build with compile_commands.json,
CPU repacking and OpenMP. I used the A76 build, Vulkan 1.3, glslang,
libdrm and a matching Rocket userspace checkout. The adapter reuses
the engine's [Vulkan queue](../inkling/integer_queue.inc) and
[raw plane generator](../inkling/one_planes.py).

Run from this directory with absolute paths for PROMPT_RS and MODEL.
Use a private, fresh WORK directory name. The scripts do not switch
kernels, raise clocks or monitor temperature. I used an external
supervisor for those steps. The host test substitutes scalar integer
dots for Rocket. The rocket and ask modes require the guarded device
environment and a successful host test.

```sh
src=$PWD
bash build.sh "$PROMPT_RS" "$WORK"
cd "$WORK"
bash "$src/run.sh" "$MODEL" write
bash "$src/run.sh" "$MODEL" host
bash "$src/run.sh" "$MODEL" rocket
```

For resident input, run `bash "$src/run.sh" "$MODEL" ask-cpu` or
select `ask` for the experimental hardware path. Send one short
question per line. Review the text before using it. Keep the model,
prompt, generated code and reference vectors private.

I ran the hardware series before adding the interactive CPU option
and the terminal control-byte check. I rebuilt the packaged version
on the board, reproduced the reference file byte for byte, ran the
host comparison and checked two consecutive CPU suggestions. I did
not repeat the device cycle for those interface changes.
