# Single-token experts on four Cortex-A76 cores

I measured 3.090 steps/s on the original path and 3.145 with both kernels (+1.75%). Process CPU time fell from 1,275.01 to 1,250.41 ms per step (−1.93%). Both kernels together won all four pairs, saving 1.64–1.80% elapsed time. Gate/up alone won four pairs and down alone won three. I keep both kernels opt-in. The gain falls short of my 10% planning example and leaves nearly four cores busy.

## What runs for one token

I added two independent switches to the [adaptive graph](graph.cpp).
The default stays off. I tested the optional Rust feature `token`. The [native runner](token.cpp) opened the pinned Unsloth file with four explicit workers and used a
256 MiB cache budget for the sustained comparison. Before the first
forward call, the Rust API is

```rust
session.set_expert_cache(256)?;
session.set_token_experts(true, true)?;
```

At a clean session boundary, call `set_token_experts(false, false)`
to use the original adaptive code. Reset clears context. Reconfiguring
the cache clears both switches. I reject changes during an active
sequence, on a poisoned session, without a cache or with a different
worker count. This API belongs to the native Inkling crate.

* [Gate/up](token.inc) quantizes one common input to Q8_K, then assigns
  each worker 576 of 2,304 columns per selected expert. Each worker
  walks the original compact weights. I keep independent sums for
  each output. IQ2_S expands signs from eight bytes at a time and
  applies odd integer scales to four 16-element dots in parallel.
  Even a bound of 256 × 128 × 128 × 31 fits signed INT32. I keep the
  block FMA and final factor of one eighth. IQ3_XXS uses a 1 KiB
  sign table and processes four groups together. I restore the ARM
  even and odd FP32 accumulation order before scaling each block.
  I used the pinned [GGML ARM dots](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/arch/arm/quants.c)
  as the numerical reference. See [NOTICE](NOTICE).
* [Down](down.inc) keeps the eight packed activations and 64-column
  queue from [the earlier single-row kernel](JOINT.md). I specialize
  the one-row loop and request three successive blocks per iteration.
  The 18 block contributions retain their original order, scale
  table, SDOT lane mapping and final reduction.
* Gate/up selects 17 IQ2_S and 29 IQ3_XXS visits per step. The other
  two use GGML. Down selects 44 NVFP4 visits and leaves four IQ4_NL
  visits on GGML. The new paths require one token. There is no new
  accelerator dependency or expanded expert weight bank.

## Qualification and timing

I used one ROCK 5B+ running S104-P with CPUs 4–7 at 2.4 GHz. I left
Rocket unloaded and submitted no GPU work. Porto and Queue each start
from 128 IDs. I saved the context after prefill and restored it for
every continuation. The four modes are 0 original, 1 gate/up only,
2 down only and 3 both. All four run on CPU.

For each text I first ran 0, 1, 2, 3, 0 for four steps each. I checked
48 intermediate states after each step against mode 0, including
the switch back to 0. I checked every prefill and decode logit against
the [independent llama.cpp oracle](greedy.cpp), including the timed
runs. I verified the reference was finite before comparing its bytes.
The sustained job covers 3,538,944 intermediate FP32 comparisons and
315,691,524 logit comparisons including qualification. These checks
cover the sampled continuations. I did not inject a hardware fault.

I discarded the first long timing series after a 3.287 s gap between
clock readings. I repeated it with the same executable and [two sampling
threads](../placement/graph/arm_watch.py). The limit stayed at 2 s.
The counts and times cover only the accepted long job.

I timed 96 autoregressive forward calls per run, twice per mode per
text. The orders were 01233210 and 32100123. Each half contains one
observation of every mode. I used the corresponding control in the same
half for paired changes. I rotated the start to put the control inside
the order on Queue. CPU ms sum process time across workers. 100% is one
busy core. Step p95 uses the nearest rank among 192 forward calls per
text and mode. FFN includes the MoE section and surrounding graph work.
I excluded loading, prefill, restoration, greedy choice, comparison and
output delivery. The rate is 1,000 divided by mean forward ms. It is
not an HTTP streaming rate.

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

## Short trials

I used two eight-step runs per mode per text in order 01233210
on both texts, with zero retained expert panels. I checked logits
throughout and added intermediate state checks starting with P2.
All short trials used direct C++ switches. These builds differ.
Compare modes within each build. The control changed by over 10 ms
across builds, so I would not subtract times across builds to assign
a gain to one instruction.

* P1 used sign bytes loaded separately and converted four NVFP4
  scale codes through half precision. Both changes cost time.
* P2 grouped the IQ2_S sign and scale loads. I moved a power of two
  into activation preparation. Gate/up improved. Down still lost.
* P3 kept the IQ2_S path. Static expert ownership and paired down
  columns lost to the dynamic queue.
* P4 added IQ3_XXS and restored the queue with a three-block unroll.
  I selected this version for the long run. I did not time IQ3_XXS
  alone.

Each cell gives ms/token, tokens/s and process CPU ms/token across both texts.

| Eight-step build | Original | Gate/up | Down | Both |
| --- | ---: | ---: | ---: | ---: |
| P1 | 316.31 / 3.161 / 1250.69 | 319.05 / 3.134 / 1261.64 | 318.26 / 3.142 / 1258.21 | 320.90 / 3.116 / 1269.00 |
| P2 | 321.16 / 3.114 / 1269.00 | 314.39 / 3.181 / 1242.26 | 323.14 / 3.095 / 1277.86 | 318.90 / 3.136 / 1260.34 |
| P3 | 320.68 / 3.118 / 1267.46 | 318.03 / 3.144 / 1256.34 | 329.81 / 3.032 / 1303.46 | 324.76 / 3.079 / 1283.55 |
| P4 | 327.03 / 3.058 / 1293.00 | 314.23 / 3.182 / 1241.88 | 325.29 / 3.074 / 1286.20 | 312.85 / 3.196 / 1236.00 |

## Reproduction

I used the [model and GGML pins](README.md) with the matching
[Porto](porto.txt) and [Queue](queue.txt) inputs. Set INKLING_GGML
to the parent of src and build, INK_MODEL to the verified GGUF and
INK_REFERENCES to a private directory containing porto.i32, porto.bin,
queue.i32 and queue.bin. Use the first 97 vectors of the 192-step
oracle or regenerate them with the 96-step [reference](greedy.cpp).
Keep inputs, model and outputs private. Run under the board guard
with CPU affinity and clock checks. Use a fresh directory per build.

```bash
taskset -c 4-7 bash build_token.sh new-long
# Optional short trial. Select a number from 1 through 4.
taskset -c 4-7 bash build_token.sh new-pilot 4
```

[Build script](build_token.sh) · [Benchmark](token.cpp) ·
[Long run](token_runs/long.txt) · [Short trials and source deltas](token_runs/) ·
[All means, ranges and paired changes](token_runs/report.txt)

The following commands check the archived samples without the model.

```bash
python3 -B -m unittest test_token
python3 -B analyze_token.py | cmp - token_runs/report.txt
```

An exact record gives text index, round, mode, steps, elapsed ns,
CPU ns, FFN seconds, gate/up visits, down visits and individual
forward times in ns. I used Codex for the implementation and analysis.
