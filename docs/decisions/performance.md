# Which work can I remove from a request?

I now prioritize [single-stream generation](generation.md). The request analysis below remains a regression check.

21 December 2026. I reviewed one ROCK 5B+ through 6b16a8f. I would
start with the work repeated across rows and requests. I would keep
three separate decisions for first response, sustained generation
and CPU time. The best setting for one can lose on the other two.

## How large would a change have to be?

I used 5% of elapsed time as a planning example. For a serial region
taking fraction f of a request, a speedup s saves f × (1 − 1/s)
before overhead. At 1.25x I need at least a quarter of the request
to be eligible. At 2x I still need a tenth. A real gain must cover
setup per reuse, transfers and any slowdown of other work.

I recalculated the following estimates from the [single-stream log](../../engine/src/engine/native/placement/graph/stream_runs.txt).
I used routed products for both Inkling files and decode gate/up plus
down for the rest. The last two columns show how much **longer** the
16-row scheduler with the Q8 tile took than ARM, per step.

| GGUF | Group ms/step | Estimated share of request | Request saving at 1.25x | Need ms/step for 5% | Group delta ms | Decode delta ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 135M | 4.38 | 25.4% | 5.1% | 0.86 | +0.44 | +0.77 |
| SmolLM2 360M | 12.49 | 28.5% | 5.7% | 2.19 | +1.06 | +1.97 |
| Qwen2.5 0.5B | 16.54 | 31.9% | 6.4% | 2.59 | +1.96 | +2.94 |
| Gemma 3 4B | 141.16 | 38.5% | 7.7% | 18.35 | +12.87 | +19.26 |
| Qwen3.5 4B | 118.80 | 29.3% | 5.9% | 20.25 | +11.75 | +23.40 |
| lxask Round 4 | 35.84 | 7.0% | 1.4% | 25.71 | +2.10 | +3.31 |
| Inkling Unsloth | 173.31 | 33.7% | 6.7% | 25.70 | +6.69 | +16.47 |
| Inkling ISTA | 169.72 | 31.2% | 6.2% | 27.21 | +7.18 | +15.31 |

The [protocol and all paths](../../engine/src/engine/native/placement/graph/STREAM.md)
cover four A76s at 2.4 GHz, two texts per file, verification and three
timed rounds (four for the first Gemma run). I divided mean group
time in the instrumented verification requests by mean elapsed time
in the uninstrumented ARM rounds. I divided 5% of that elapsed time
by mean decode steps. The group and decode deltas come from separate
rounds. I cannot subtract them to measure scheduling. Prompt lengths,
output counts and cache policy differ by file. Inkling here uses 7+8
and lxask has no prefix or weight packing. The ratios are estimates
for those workloads. I would recalculate them after changing prefill.

[Calculation](budget.py) · [Unrounded inputs in the log](../../engine/src/engine/native/placement/graph/stream_runs.txt) · [Derived table](budget.csv)

```sh
cd docs/decisions
python3 -B -m unittest test_budget
python3 -B budget.py | cmp - budget.csv
```

## Areas I would change

### 1. Session, tokenizer and KV state

On [lxask](../../engine/src/engine/native/placement/graph/PREFIX.md)
a 91-ID hit saved 2.87 s and 11.43 CPU seconds. With [build 6](../../engine/src/engine/native/placement/graph/ARM.md)
packed weights alone cut a fresh loaded request from 3.589 to 2.556 s.
Those savings overlap. A rough comparison of separate runs puts the
crossover between prefix-only and packing-only at (3.585 − 2.556) /
2.870 = 36% hits, ignoring setup. This says nothing about the combined
path. I would run the four combinations, charging the first fill,
repack, eviction and masks for 0, 1, 4, 7, 8 and 11 remaining rows.
Use the same [session ownership](../../engine/src/engine/native/placement/graph/prefix.hpp)
and invalidate on changed text, IDs, model, template or adapter.
I would test first-token latency on the short tail before touching
decode. Even halving decode FFN in the uncached example saves only 3.5%.

### 2. Small dense models and A76 scheduling

The [one-row change](../../engine/src/engine/native/placement/graph/stream_build.py)
changes two things. A tile hit partitions four-output groups statically
and returns early through the [CPU hook](../../engine/src/engine/native/placement/graph/arm_build.py).
The chunk size affects the remaining GGML work. In the first verification
text I count 3,376, 3,600 and 2,704 tile calls on the three small files,
and zero on lxask. The lxask regression shows a cost even without tile
hits. It cannot explain the other three by itself.

I would start on 135M with the stock 64-row setting, compare the stock
dot and the tile, then repeat both at 16. Keep 256 as the measured
control. Record hits by weight, time at the last worker and CPU seconds.
For adjacent gate and up with identical input, check whether they
quantize the same vector twice. Share it once where possible, then
divide output rows among workers with the original dot and one join.
Keep down after the activation. On Qwen2.5 the output head alone took
7.01 ms/step. Test it separately if the FFN misses the 2.59 ms target.
Repeat the winning case on 360M and 0.5B. A single stream must never
wait for a second one. For two ready streams, read one weight block
for two independent rows and report both latencies and aggregate rate.

### 3. Packing, memory and quantization

The [mapped four-row path](../../engine/src/engine/native/placement/graph/arm_tile.hpp)
partitions output channels, but each worker builds its own complete
activation scratch array. On Gemma and Qwen Q8_0 I would split that
packing by input group into shared aligned storage, then compare the
extra barrier against the redundant reads and private writes. First
time just the packing loop. Leave the existing path for tiny tails.
Keep the GGUF mapped. Packing full 4B weights increased first-request
time on both files in the [cold comparison](../../engine/src/engine/native/placement/graph/ARM.md).

For every resident layout count private copies, mapped pages, live KV,
scratch and device buffers under load. Report first upload, peak RSS,
available memory and swap. A [resident Vulkan region](../../engine/src/engine/native/placement/graph/REQUESTS.md)
still uses shared DRAM. I have no counter evidence that bandwidth limits
all these models. Compare bytes touched per useful row and elapsed time
at fixed clocks before proposing another layout. I keep model revisions
and scale bits fixed. Stock repacking changed over a million logits even
on lxask with the same IDs. New quantizations need a separate quality
evaluation and cannot enter this exact path.

### 4. Inkling routing, sparse kernels and data placement

In [128-token Unsloth prefill](../../engine/src/engine/native/inkling/PROFILE8.md)
the immediate target is 5.83 s of IQ2_S. I would group two or four rows
of layer 7, compare each result with GGML, then cover 6, 8 and 12 and
the remaining five layers. Decode signs and grid entries once per panel.
Keep a temporary panel until the last assigned row. Measure saved work
against scatter and cache misses before retaining anything across visits.
A 1.5x improvement on all 17 visits would save about 1.94 s. This
estimate assumes no additional overhead.

For Mali I would next try compact weights on long groups with the same
scale order. Keep short rows and the router on ARM. For Rocket I need
an integer range proof and low partial traffic first. The three
[verified IQ3 groups](../../engine/src/engine/native/placement/GRAPH8.md)
occupied under 0.2% of prefill. Even eliminating them leaves essentially
all the work. For single-token ISTA and Unsloth, measure distinct expert
hits and routed dot time separately on their own files. I would start
from the modest 256-row improvement and avoid extrapolating IQ2_S to ISTA.

### 5. Mali, Vulkan submissions and CPU occupancy

For Gemma and Qwen Q8_0, [two suffix workers](../../engine/src/engine/native/placement/graph/STREAM.md)
saved 19.75% and 21.86% of decode CPU time while adding 1.93% and
2.67% elapsed. Four workers saved only 64 and 60 ms of decode in
the matched runs. I would keep the half split, [park the submitter](../../engine/src/engine/native/placement/graph/split.inc)
on the fence and let workers 1–3 divide the suffix. Record the last
CPU arrival and device completion separately. Adjust columns toward
the earlier finisher only when that lead repeats. Offer a CPU-saving
policy separately from latency. Test a rejected pair and the next call.

On Bonsai 9B [joint QKV and gate](../../engine/src/engine/native/bonsai/runtime/RECURRENT.md)
cut forward time 1.77%. The [interleaved layout](../../engine/src/engine/native/bonsai/runtime/LAYOUT.md)
saved 0.7284 s of 10.3050 s forward while adding 0.2702 CPU seconds.
I would repeat in both orders, then check [barrier arrivals](../../engine/src/engine/native/bonsai/runtime/pair.inc)
before reducing submissions again. On 27B it saved only 0.1982 s
of 33.0103 s. Prefill alone took 22.18 s. I would profile that [64-row path](../../engine/src/engine/native/bonsai/runtime/WIDE.md)
before porting more 9B decode changes. Keep separate shape selectors,
weight strides and both original CPU outputs until a pair succeeds.

### 6. Rocket, driver and command preparation

With the [local patch series](../../kernel/README.md) I measured
[5.450 ms on A76, 6.303 on S9, 7.404 on C3 and 9.808 on D9](../../engine/src/engine/native/placement/TIME8.md)
in the earlier single-projection test. Three submissions still covered 54 tasks.
D9 cut CPU time to 8.289 ms with 162 tasks. I would count exposed
buffer wait, partial bytes, reduction, task and interrupt counts
together. For mixed chains keep [bank balance](../../kernel/diagnostics/MIXED.md)
and two consecutive exact projections as prerequisites. I found no
reason in the [upstream refresh](../../kernel/PENDING.md) to change
the driver for this work.

The separate [Qwen W4A8 service](../../engine/src/kernels/rocket_t1/W4-PLAN.md)
spent 20.458 of 26.054 HTTP seconds in decode at 512+128. Shared
preparation saved 0.194 s in the means. To save 5% through decode I
need about 10.18 ms per output token. I would attribute W4, W8, head,
CPU reduction and exposed wait per layer before another command cache.
Keep the standard adapter and select the [tail after reuse](../../results/auto-tail.md).
I would keep lxask on A76. The [earlier projection test](../../engine/src/engine/native/lxask/PAIRED.md)
left just 0.61 ms against CPU even after removing exposed provider time.

### 7. Service and end-to-end scheduling

The [Rust worker](../../engine/src/engine/src/engine.rs) processes queued
jobs in a loop. A full 32-event channel retries after 5 ms. I would
record queue residence, first event, blocked sends and cancellation
with a fast and a slow reader before treating those delays as inference.
I have no measured share for this wait. The [launcher](../../service/run_server.py)
can select another CPU GGUF at startup. That path needs its own reference.
It cannot certify bitwise recovery of an interrupted W4A8 request.

For a proposed dispatcher I would first subtract reusable tokens, then
choose by model hash, format, shape, available memory and warm state.
Schedule independent outputs together. Compare preparation plus the
slower concurrent branch plus exposed join and reduction with the CPU
reference. Keep input alive and device output private until success.
On error discard both outputs of a pair and recompute on CPU before
updating KV. If state has already changed, restore a verified checkpoint
or fail the request. Do not mix representations during recovery.

## Order of work

1. **Inkling and the small files.** Start with one repeated IQ2_S layer
   and the 135M controlled comparison. Expand only if saving the observed
   work can change a whole request. For interactive lxask run the
   prefix and packing combinations first.
2. **Larger dense files.** Repeat 9B layout in balanced order. For the
   4B files test shared activation packing for first response and three
   workers for CPU relief independently. Profile 27B prefill and W4A8
   decode on their own baselines.
3. **Integration.** Qualify each candidate against stock and the best
   exact path. Check all finite logits, states, IDs, output text and
   injected CPU recovery before timing. Use the board guard and read
   back the restored state. Alternate order on distinct texts, include
   cold start and warm hits and misses, then report paired differences,
   spread, CPU seconds, first text, prefill, decode and complete request.
   Keep the default when the result changes sign or both metrics lose.

I used Codex to review sources and recalculate the budgets. I ran no
new device comparisons for this review. The proposed changes remain
experiments.
