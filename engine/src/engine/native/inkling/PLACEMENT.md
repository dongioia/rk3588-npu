# Inkling placement inside the graph

I tested the native Inkling 2 Mini graph on the ROCK 5B+ with the
[Unsloth checkpoint and pinned GGML](README.md). The optional Cargo
feature `placement` extends the adaptive CPU cache. It adds a persistent
Vulkan queue to the standalone crate. The service and default builds
do not enable it.

## Routing rules

| Work | Where it runs | Reason |
| --- | --- | --- |
| Single-token generation | A76 | No evidence for this split at one row |
| Full 109-row gate/up | Packed A76 | [Equal-input measurements](../placement/SAME.md) |
| IQ3_XXS gate/up, 127 or 128 tokens, repeated physical layers 6–17 | Check routing counts and resident expert ID | These layers can reuse a bank in one request |
| No expert with 32–64 rows or no companion with at least 80 rows | A76 | Too little independent CPU work or unsupported shape |
| Eligible but missing bank | A76, stage one prefix for reuse | [Refill measurements](../placement/REUSE.md) |
| Eligible resident expert | First 1,024 columns on Vulkan, remainder and other experts on A76 | Only the partial projection won in isolation |

These are experimental thresholds. Each of the 12 layers has one
bank. On a miss I choose the largest eligible job. Workers copy CPU
panels into mapped Vulkan storage while computing the CPU output.
The graph publishes the new expert ID only after all workers finish.
A hit on Mali can coincide with a new CPU cache entry. The CPU must
still pack those skipped columns for later requests. The first build
failed at the first prefill logit. I fixed that refill and reran the
comparison from scratch.

The shader uses quantized Q8_K input from the CPU path, the GGUF
scales and the same ordered floating-point reduction. One worker
waits for the fence and copies the prefix into the routed output.
Other workers write disjoint columns. Activation and down projection
stay on CPU. There is no NPU dispatch in this mode. The full Rocket
projection was slower than packed CPU even in isolation.

I used four threads and a 256 MiB CPU expert cache. The mapped
weight allocation requests another 34,504,704 bytes including padding.
This is a copy in shared RAM. Vulkan allocations and driver overhead
are outside the CPU cache budget. Call `set_expert_cache(256)`, then
`set_placement(true)` before the first request. A reset clears request
state and retains banks. Switching modes mid-request fails. Replacing
the cache destroys the banks. A device error fails the request.
Recreate the cache at a clean boundary before retrying.

## Full-model results

| Text | Steps | C prefill | H prefill | Change | C decode | H decode | llama.cpp prefill | llama.cpp decode | H dispatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Porto | 4 | 17907.8 | 17905.6 | -0.013% | 323.50 | 324.05 | — | — | 16 |
| Queue | 4 | 17982.3 | 17991.0 | +0.049% | 324.32 | 324.20 | — | — | 28 |
| Chart | 8 | 17965.2 | 17966.9 | +0.009% | 322.82 | 322.72 | 27237.9 | 311.89 | 16 |
| Garden | 8 | 17889.7 | 17895.7 | +0.033% | 322.82 | 322.76 | 27212.5 | 312.72 | 20 |

Each cell reports the median of two resident requests after one
warm-up per text. Times are milliseconds for 128 input tokens and
milliseconds per generated step. C uses the adaptive A76 engine.
H enables the selector in the same process. The percentage is the
change in prefill time from C to H. Dispatches count both measured
H requests. I used CHHC on Porto and Chart, HCCH on Queue and Garden.
Resetting the session discards the previous token history. CPU and
GPU weight caches persist.

Chart and Garden were held out. I ran CPU llama.cpp separately, with
four A76 threads, mmap and extra buffer types disabled. I cleared
the context between requests and checked both warm runs against the
first, bit for bit. I timed llama_decode through retrieval of the last
logits and the native Session::logits call including its output vector.
Both exclude tokenization, model opening, greedy selection and checking.
These are sequential pilot measurements. They cannot establish tail
latency or a statistically reliable advantage. For Porto and Queue
I reused the original CPU reference vectors without new llama.cpp
timings.

I checked 200,058 float bit patterns after the last input token and
after each greedy decode step. Across 20 native requests, including
warm-ups, that covers 140 vectors and 28,008,120 comparisons. Repeated
requests reuse references. The test rejects a GPU run with zero
dispatches and requires counters to stay unchanged during decode and
in CPU-only requests. It also checks that the session rejects a mode
change after prefill and releases banks when the cache is removed.

## Reproduction

Follow the [CPU setup](README.md) with the pinned model and
INKLING_GGML checkout. Install Vulkan headers, the loader and
glslangValidator on the test board. Under the existing external
clock, memory, swap and thermal checks, run
`bash replay.sh MODEL NEW_OUTPUT`. Keep CPU 4–7 at 2.4 GHz and Mali
at 1 GHz. For a replay without hardware use
`python3 -B report.py placement.txt controls.txt`. This checks the
record structure and recomputes summaries. It cannot verify logits
without the model.

In placement.txt the columns are label, text index within its pair,
mode (W means warm-up), prefill ms, total decode ms, feed-forward
section ms, visits, bank fills, dispatches, routed rows and rejected
shapes. The first ten lines use Porto and Queue. The last ten use
Chart and Garden. In controls.txt each line gives the reference,
text, repetition starting at zero, prefill ms and total decode ms.

## Decision

I kept the A76 default. The selector changed prefill time by less
than 0.05% on every text. Against llama.cpp the hybrid path cut
prefill time by 34.0–34.2% on the two held-out texts, but took
3.2–3.5% longer per decode step. The CPU engine alone delivered
the prefill gain. I stopped before a 30-pair promotion trial.
I tested only the ROCK 5B+. Peak sampled temperature reached
72.076 °C and available memory stayed above 20 GiB. CPU and
Mali samples matched 2.4 GHz and 1 GHz throughout the measured
runs. These samples do not measure utilisation.
