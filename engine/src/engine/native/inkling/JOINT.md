# T5.17 — Four Cortex-A76 cores and mixed-device generation

I tested the complete Inkling 2 Mini UD-IQ3_XXS graph with the
[previous prompts and independent CPU oracle](A76.md). The reference
uses the pinned llama.cpp build and the same Unsloth file. Input IDs,
the prefill vector and every subsequent 200,058-element logit vector
are checked. The first 128 IDs seed each continuation. Only forward
calls are timed. Setup, greedy selection and comparisons are outside
the timer.

## Single-token MoE

I reused the grouped NVFP4 down projection for one token. The kernel
packs each of the eight selected activation vectors once, then reuses
it for all output tiles. Four workers pull 64-column tiles from
the queue. The original FP4 codes, group scales, activation quantizer
and ARM accumulation order stay intact. The optimization requires
an adaptive session with a positive budget and four explicit workers.
Other thread counts keep the previous decode path. Pin the whole
process to cores 4–7 separately. This change targets computation and
reuse. I did not measure physical DRAM traffic.

The control is T5.16 lean CPU. Both modes use the same executable,
prefill and restored model state. Two runs per mode, order 0 1 1 0,
96 steps per run, 768 steps in total. See [individual runs](joint_results.json).

| Prompt | Control ms/token | New ms/token | MoE before → after, ms | New tokens/s | Speed gain |
|---|---:|---:|---:|---:|---:|
| Porto | 326.980 | 323.133 | 190.658 → 186.626 | 3.095 | 1.19% |
| Queue | 330.285 | 325.918 | 191.565 → 187.214 | 3.068 | 1.34% |

Every optimized run finished faster than either control on its own
prompt. The sample is small. All 579 clock and affinity samples passed
at 2.4 GHz on both A76 clusters and 1 GHz on Mali, with no GPU submissions
in either CPU mode. Peak sampled temperature reached 72.076 °C.

## Device scheduling

The test executable adds two modes. Mode 2 sends eligible attention
gates to Mali across the graph. Twelve resident weight banks are filled in
layer order from layer zero, so this differs from the T5.16 Mali selection.
Mode 3 also splits the first layer's key and value work. One thread
manages Rocket and three compute key rows on ARM. The gate dispatch
precedes that step and can overlap it. The hardware counters establish
work submitted, without measuring the duration of overlap.

The [value path](value.inc) maps the four integer lanes onto four
masked rows per token. It reduces signed partials in the original
even/odd order using CPU float arithmetic. Only the first layer's
value projection uses Rocket during decode. Prefill runs on the CPU.
The host control simulates the value computation with ARM dot products.
The device code stays in the test binary, separate from the Rust service.

## Reproduction

Follow [A76.md](A76.md) for the model, clock guards, provider and reference
files. Run bash build_joint.sh MODEL GENERATION/porto.bin NEW_DIRECTORY.
Use absolute paths. In the new directory, with four OpenMP workers and
a process mask of 4–7, run the following for each prompt prefix.

```bash
MESA_SHADER_CACHE_DISABLE=true taskset -c 4-7 ./joint "$model" "$prefix" 96 0110 host
```

The device mode requires a separate guarded boot with an admission check,
matching library and model hashes, active temperature and clock monitoring,
independent IRQ accounting, and verified restoration. See [GPU clocks](../../../../../kernel/GPU-SCMI.md).

## Joint hardware run

I used the complete graph, one prompt (Porto) and 12 greedy steps
per run in order 0 1 2 3 3 2 1 0. Each mode started from a restored
copy of the same state. The independent prefill and each of the 12
following vectors matched byte for byte, covering 2,600,754 reference
floats. These are a subset of the 96-step validation above.

| Path | Run 1 ms/token | Run 2 ms/token | Mean ms/token | Tokens/s |
|---|---:|---:|---:|---:|
| 0 Previous A76 | 328.234 | 327.864 | 328.049 | 3.048 |
| 1 Optimized A76 | 325.480 | 325.088 | 325.284 | 3.074 |
| 2 Optimized A76 + Mali | 326.698 | 325.209 | 325.954 | 3.068 |
| 3 Optimized A76 + Mali + Rocket | 334.949 | 332.038 | 333.494 | 2.999 |

Mode 3 took 8.21 ms/token longer than mode 1 (+2.52% latency).
Attention accounted for about 5.53 ms of that difference. These
observations do not isolate contention, dispatch or reduction cost.
The CPU and Mali results are close. I keep both device modes
experimental. The next measurement should split the cost of the
216 submissions from the return and reduction of the 72 groups.
There is no reason to extend this exact layout to every layer yet.

The GPU completed 288 dispatches per device run. The two mode 3 runs
together submitted 10,368 Rocket tasks in 216 batches. The measured
IRQ increase matched the task count. The separate Qwen qualification
contributed another 141,054 interrupts, excluded from Inkling timings.
Setup took 220.85 ms for Mali and 4.09 ms for the KV path. Prefill
took 18.09 s. The command arguments after the model and Porto prefix
were 12, 01233210 and rocket.

Across the timed program, 332 local affinity and clock checks and
47 separate clock samples passed. The two Cortex-A76 clusters ran at
2.4 GHz, and Mali and Rocket reported 1 GHz. Independent SCMI reads
also reported 1 GHz for both devices during the mixed run. These are
sampled frequencies. They do not measure accelerator utilization.
Two earlier attempts were excluded. The first reached the stall
threshold reading the model, and the second failed to serialize the
result after generation. The accepted run used the same executable,
verified the model immediately before prefill and kept the two
models' result fields separate.
