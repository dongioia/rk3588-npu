# Single-stream generation comes first

I now rank changes by steady output tokens/s and time between tokens
for one active request. I track CPU ms/token and memory alongside
latency. I keep first-token time and full request time as regression
checks. This order supersedes the [earlier plan](performance.md).

## Small dense Q8_0

I tested [three smaller files](../../engine/src/engine/native/placement/graph/SMALL.md). I keep shared gate/up quantization as a candidate on SmolLM2 360M. Partial GPU splits lost speed. The Rocket slice alone cost more than an ARM pair. I tested [whole pairs and static scheduling](../../engine/src/engine/native/placement/graph/SMALL.md#whole-pairs-and-static-scheduling). Shared input won 11 of 12 paired runs on 360M across two builds. Static scheduling gave no consistent gain across files. The full GPU pair reduced CPU ms/token on Qwen and 360M and lost speed on all three. I keep ARM for latency and the GPU option for experiments with a CPU budget. I would target the bytes read per token in gate/up and down together before tuning another column split.

I tested [gate, up and down weights](../../engine/src/engine/native/placement/graph/TRAFFIC.md) together. The compact layout lost 18 of 18 paired comparisons with GGML. I would check cache refills before attributing the slowdown to memory bandwidth.

The [A76 counters](../../engine/src/engine/native/placement/graph/refills.csv) showed more L2 refills in all 18 pairs for the compact layout. I checked [contiguous records](../../engine/src/engine/native/placement/graph/inline.csv). The compact format saved 0.73–0.74% of these weight bytes. Median L2 refills remained above GGML on every file. I keep the native format. I would next target repeated weight reads across successive steps instead of shaving more bits from scales.

## First single-token result

I [tested IQ2_S and IQ3_XXS gate/up and NVFP4 down](../../engine/src/engine/native/inkling/TOKEN.md).
I measured 3.090 steps/s on the original path and 3.145 with both kernels (+1.75%). Process CPU time fell from 1,275.01 to 1,250.41 ms per step (−1.93%). Both kernels together won all four pairs, saving 1.64–1.80% elapsed time. Gate/up alone won four pairs and down alone won three. I keep both kernels opt-in. The gain falls short of my 10% planning example and leaves nearly four cores busy. I would next separate gate/up by format and measure time spent
waiting at the last worker before expanding the packed weight cache.

## Initial plan for one token on Inkling

I checked [the FFN dispatch](../../engine/src/engine/native/inkling/graph.cpp).
Single-token adaptive sessions can use the dedicated NVFP4 down kernel.
The adaptive IQ3_XXS gate/up needs at least 127 rows. At one row the
gate/up path calls GGML. Reusing an IQ2_S panel across prompt rows
cannot speed up this step. I have no single-token evidence that IQ2_S
dominates the other formats.

In [96-step runs](../../engine/src/engine/native/inkling/JOINT.md)
after 128 prompt IDs, experts took 186.6 of 323.1 ms on Porto and
187.2 of 325.9 ms on Queue. Attention took 105.1 and 106.6 ms.
I would start with the following experiment.

1. Keep the four A76s, existing down kernel, context and greedy path.
   Record gate/up and down separately by actual weight format. Count
   repeated (layer, expert) selections and reuse distance across
   visits and tokens. Separate router, activation conversion, dot and
   join. Use the existing CPU run as the paired control.
2. For the most expensive single-row gate/up format, quantize the
   common activation once where the reference permits it. Split
   contiguous output ranges of the eight selected experts across
   workers. Keep each dot's original reduction order. Compare against
   GGML with the same activation bytes. Check existing reuse before
   adding a copy. Cache a packed expert only when measured hits repay
   packing and eviction within the memory budget. Charge every miss.
3. If attention leads the remaining cost, test shared input conversion
   for independent projections. Keep recurrent state updates ordered.
   A separate [joint run](../../engine/src/engine/native/inkling/JOINT.md)
   took 325.28 ms on A76, 325.95 with Mali and 333.49 with both devices.
   I would revisit an accelerator only with a resident branch large
   enough to cover dispatch, contention, wait and reduction.

## How much time would a faster token require?

For a planning example of **10% more tokens/s**, a forward step of T ms
must save T/11 ms. If only a region of G ms changes, its required speedup
is G/(G − T/11), before added costs. These are targets, not measured gains.

| CPU control | ms/step | steps/s | Region ms | Save ms/step | Required region speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling Unsloth, Porto 96 | 323.13 | 3.095 | 186.63 | 29.38 | 1.19x |
| Inkling Unsloth, Queue 96 | 325.92 | 3.07 | 187.21 | 29.63 | 1.19x |
| Inkling Unsloth, short | 310.12 | 3.22 | 173.31 | 28.19 | 1.19x |
| Inkling ISTA, short | 314.97 | 3.18 | 169.72 | 28.63 | 1.20x |
| Gemma 3 4B | 209.47 | 4.77 | 141.16 | 19.04 | 1.16x |
| Qwen3.5 4B Q8_0 | 237.54 | 4.21 | 118.80 | 21.59 | 1.22x |
| lxask | 55.55 | 18.00 | 35.84 | 5.05 | 1.16x |
| SmolLM2 135M | 8.88 | 112.60 | 4.38 | 0.81 | 1.23x |
| SmolLM2 360M | 21.20 | 47.16 | 12.49 | 1.93 | 1.18x |
| Qwen2.5 0.5B | 27.87 | 35.88 | 16.54 | 2.53 | 1.18x |

I used the [long Inkling means](../../engine/src/engine/native/inkling/joint_results.json)
for mode 1, two runs per text. The region is the MoE section.
The other rows use [T5.46](../../engine/src/engine/native/placement/graph/STREAM.md)
on the same ROCK 5B+ class, CPUs 4–7 at 2.4 GHz. I divided total
timed ARM decode wall and process CPU time by actual forward steps.
I estimated routed products for short Inkling and gate/up plus down
for dense files from separate verification calls. The short Inkling
runs used 7+8. The two Inkling protocols have different boundaries.
These forward rates exclude sampling and delivery. I would also time
both on the live stream. [Derived CSV including CPU cost](decode.csv).

## Next choices by workload

* Small Q8 and lxask. Hold the GGML chunk fixed while testing one-row
  dots, then vary it independently. Check gate/up reuse. On lxask the
  same FFN that occupied 7% of a fresh request occupies about 65% of
  decode. Keep prefix work separate.
* Gemma and Qwen Q8. Benchmark the CPU suffix with three workers against
  [ARM, two and four](../../engine/src/engine/native/placement/graph/STREAM.md).
  Promote a latency choice only on faster output. Report CPU relief
  separately. Keep the Qwen [W4A8 service](../../engine/src/kernels/rocket_t1/W4-PLAN.md)
  separate. Attribute its 20.458 s decode over 128 outputs by layer,
  reduction and exposed waits. A 10% rate gain needs about 14.53 ms per output.
* Bonsai. Repeat the [interleaved layout](../../engine/src/engine/native/bonsai/runtime/LAYOUT.md)
  in balanced order. 9B went from 4.12 to 5.07 steps/s with higher
  decode CPU time. The 27B change was only 1.48 to 1.50. Check worker
  arrival and fence completion on each file before choosing the split.

I would validate finite logits byte for byte, states, selected IDs and
CPU recovery first. Then alternate paths on both texts with identical
context and generated lengths. Report paired medians, p95 gaps, CPU
ms/token and the rate including sampling. Separate initial upload,
early steps and sustained generation. Keep the existing defaults.

I used Codex to recalculate archived results. I ran no new board tests.

```sh
cd docs/decisions
python3 -B -m unittest test_budget test_decode
python3 -B decode.py | cmp - decode.csv
```
