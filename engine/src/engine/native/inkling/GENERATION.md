# T5.15 — Single-token generation on RK3588

## Decision

Use the new CPU policy in automatic adaptive sessions with a positive
expert budget. The controlled long-generation experiment found a
small further gain from concurrent Mali work, insufficient to amortize
setup in 96 steps. Vulkan stays in the qualification build. There is
no production GPU dependency or change to the resident service.

## Measured generation

Two original inputs, Italian fiction ([porto.txt](porto.txt)) and an
English programming task ([queue.txt](queue.txt)), independent of the
earlier two windows. The pinned tokenizer takes the first 128 IDs of
each. Each run starts from the same post-prefill history and performs
96 greedy forward calls, without early stopping. The order is 0,1,2,2,1,0
per input. Each mode has two observations per prompt. Rates are 1,000
divided by the mean milliseconds per token. See [raw run means](generation_results.json).

| Prompt | Mode | ms/token | tokens/s | Rate gain over 0 |
| --- | --- | ---: | ---: | ---: |
| Italian | 0 · T5.14 schedule | 322.127 | 3.104 | — |
| Italian | 1 · CPU | 315.877 | 3.166 | 1.98% |
| Italian | 2 · CPU and Mali | 314.503 | 3.180 | 2.42% |
| English | 0 · T5.14 schedule | 322.354 | 3.102 | — |
| English | 1 · CPU | 314.988 | 3.175 | 2.34% |
| English | 2 · CPU and Mali | 314.576 | 3.179 | 2.47% |

All modes use the same binary and keep the GPU allocation live.
Timing includes the full model forward call and vocabulary projection.
Prompt processing, history restoration, GPU setup, reference comparisons
and greedy selection are outside the timer. The model was warm.
The reference is the pinned llama.cpp CPU build on the same board,
with extra weight buffers disabled. Prefill and each step must match
all 200,058 float logits byte for byte. Across two inputs that gives
38,811,252 unique reference positions in the logit arrays. Repeated
runs do not add independent samples. Exploring tuning settings on
these prompts limits generalization.

## CPU changes and traffic

* The automatic adaptive schedule uses four A76 cores for attention,
  seven workers for MoE and six for the vocabulary head in decode.
  A pilot on the English input favored seven over five, six and eight
  MoE workers. Explicit thread counts and the default build retain
  their previous behavior.
* Single-token input views borrow vectors until the synchronous graph
  finishes. Convolution history becomes the direct destination of the
  update after the concatenation has materialized its input. The
  instrumentation counts the payload of the eliminated copies once,
  without doubling it for reads and writes. The total is 11,179,008
  bytes per token, 1,073,184,768 bytes per 96-step continuation.
* Through position 256, one-token attention presents the visible KV
  length and rounds the relative bias table up to 16 entries. Later
  positions keep the existing partition boundaries because GGML splits
  the KV axis at length 512 and above. Changing that partition could
  change FP32 reduction order.

The DDR PMU rejected the attempted perf reads. Copy counts are derived
from executed paths, not a DRAM bandwidth measurement. They exclude
weight reads and do not establish which individual change caused the
combined improvement.

## Mali experiment

The tested operation is the 2,304 to 3,072 Q8_0 attention gate.
A standalone sample used 32 real activation rows in five passes.
All outputs agreed with the single-row GGML dot. The median duration
was 0.369 ms on CPU and 0.540 ms on Mali with prepared weights.
That explains why the full experiment overlaps the GPU with independent
CPU work.

The first integration attempt timed out in Panthor. Its timings were
discarded. After a clean boot the revised implementation used one
device, one queue, one reusable command buffer and a single submitting
worker. The exact cause of the original timeout was not isolated.
Twelve resident physical projections from the repeated middle layers
use 95,551,488 bytes of packed weight payload. Vulkan computes all
72 groups, preserves even/odd accumulators and the four ARM lanes,
then returns only 12,288 bytes per gate. The CPU waits at the attention
join. Each hybrid run completed 3,456 dispatches, 13,824 overall.

Mali added 0.44% and 0.13% to optimized CPU throughput. On the English
prompt one hybrid run was slower than both CPU runs. Initialization
and packing took 202.32 and 202.85 ms. The nominal break-even points
of about 148 and 492 steps assume constant savings. They are extrapolations
from short runs. A longer residency trial is needed before enabling
this automatically.

Rocket was not exercised in this test. The existing [W8](ROCKET.md)
and [dense](DENSE.md) tests distinguish the speed of integer products
from the cost of exact group reconstruction. The Vulkan result relies
on performing the whole ordered reduction on the device. Porting the
raw group planes alone would change the traffic budget substantially.

## Reproduction

Run `bash verify_generation.sh MODEL NEW_DIRECTORY` under the external
board guard with the [pinned build](README.md), Vulkan, glslangValidator
and a Mali-G610. The clock checker requires the RK3588 performance
policy. The 806 samples spanning both model comparisons reported
A55 at 1.8 GHz, both A76 clusters at 2.4 GHz and Mali at 1 GHz.
Peak sampled temperature was 70.23 °C. These readings cannot rule out
brief changes between samples. Stop on any new device timeout. The
test does not configure the driver or clocks. Keep the generated
logits and model weights private.

## CPU boundary check

An additional Italian continuation crossed position 256. For this
check I raised the reference loop limit in greedy.cpp and the count
limit in generate.cpp from 96 to 160, built without INKLING_MALI_GATE
and ran the CPU modes in order 01. The first 97 vectors matched the
original file prefix. Both modes matched all 161 vectors. Time fell
from 328.877 to 320.066 ms/token (3.041 to 3.124 tokens/s).
This is a single pair. The 405 samples covering reference and CPU
runs passed the CPU clock checks. Peak sampled temperature was
72.076 °C. Both Rust library test configurations, the 294-file
trace and the greedy digest also passed.
