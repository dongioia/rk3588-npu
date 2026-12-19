# Inkling · One FP32 result per output on Mali

I tested the gate/up projection of one IQ3_XXS expert. The
[activation](PROBE.md) stays on A76. The [Vulkan shader](gate.comp)
accumulates 72 integer groups in nine superblocks, keeps even and
odd sums separate and applies scales in the ARM order. For 50 rows
it writes 460,800 bytes instead of 33,177,600 bytes of intermediate
results. That measures output size, not actual DRAM traffic. The
weight and activation buffers remain separate from Rocket.

## Same rows and weights

I used the first 1, 4 and 32 rows and then all 50 rows of the
[same routed expert](../inkling/TRIAD.md). Every result matched the
reference bit for bit. These are warm medians in milliseconds over
four rounds after one warm-up per mode. The one-row test uses a
prefill row. It is not a full decode benchmark.

| Rows | GGML CPU | Packed A76 | Vulkan including preparation of input |
| ---: | ---: | ---: | ---: |
| 1 | 0.3787 | 0.3165 | 0.4657 |
| 4 | 1.3839 | 0.3354 | 1.2317 |
| 32 | 10.6006 | 1.5479 | 7.2134 |
| 50 | 16.5668 | 2.4390 | 11.7218 |

## Two independent experts

I kept the 109-row expert on packed A76 and the 50-row expert on
Mali. Running them serially took 16.8162 ms and overlapping
them took 11.8751 ms. Packed A76 for both took 7.5307 ms.
These tests use no NPU. The old fixture name npu.routed identifies
the original allocation of work.

I then assigned only the first columns of the 50-row expert to
Mali. The A76s quantize the input once, launch Vulkan, finish the
remaining columns and process the 109-row expert. I include the
GPU wait and the copy back into the original matrix. All columns
are checked after each timed pair. Eight rounds per path after warm-up.

| Mali columns | Packed A76 ms | Split ms | Change | Exposed wait ms | Merge ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1408 | 7.7448 | 7.3794 | -4.72% | 0.6045 | 0.2664 |
| 1024 | 7.7082 | 6.9429 | -9.93% | 0.0190 | 0.1954 |
| 1664 | 7.7625 | 9.4704 | +22.00% | 2.8826 | 0.3184 |

Setup and first-time weight packing are recorded separately. I excluded
the pilot during download and a split test during another model's startup.
These comparisons alone cannot qualify a new full-model default.
The host fence wait cannot establish Mali utilization.

## Check on a different expert

I fixed the split at 1,024 columns before testing the 48-row expert
instead of the 50-row expert. This changes weights and inputs within
the same prompt. The 109-row expert stays on A76. I excluded eight
warm-up calls, then ran 32 ABBA or BAAB blocks with 64 observations
per path. All pairs matched the GGML fixtures bit for bit.

| Path | Median ms | p95 ms |
| --- | ---: | ---: |
| Packed A76 | 7.6321 | 7.7501 |
| Packed A76 and Mali | 6.8245 | 7.0162 |

[Paired reduction](hold.txt) was 10.57%, with a 95% block bootstrap
interval of 10.50% to 10.66% on this repeated input. It measures
repeatability within one session. At 0.808 ms saved per call, the
29.57 ms GPU setup would require about 37 similar calls to recover
if repeated at that cost. Pipeline reuse could change that threshold.

## Reproduction

Use the pinned build and the two private fixtures from [TRIAD.md](../inkling/TRIAD.md).
With INKLING_GGML set, run bash run_gate.sh with the fixture directory
and a fresh output directory under the same board guard on CPUs 4–7.
The test-only generators specialize the existing 109-row stream
implementation for the smaller row counts. Use the same input hashes
as the script. Timing files omit private paths and tensor data.

[Whole expert](compare.txt) · [Column split](split.txt) · [Row counts](shapes.txt)


For the second expert, run_gate.sh calls holdout.py in the private work directory.
It generates hold.cpp and small48.py from the tested split and packing
sources. It calls small48.py to regenerate stream50.inc for 48 rows and
compiles hold.cpp using the split shader and flags. The cpu.routed
fixture SHA-256 is 05db08a50baefa5a80daabbff724875075a50a7f8695526b36de9be3773e6854.
Pass the same fixture directory and check the log with analyze_hold.py.

## How often does the split apply?

I captured 48 routing decisions per prompt with [routes.cpp](routes.cpp).
The complete 200,058-element prefill logit vector matched the CPU oracle
on both Porto and Queue. Each prompt had 29 IQ3_XXS visits. I counted
each eligible smaller expert once per visit whenever a partner of the
required size was present.

| Rows for the smaller and larger experts | Porto opportunities | Queue opportunities |
| --- | ---: | ---: |
| 48 or 50 with 109 | 2 | 0 |
| 48–50 with at least 100 | 10 | 9 |
| 32–64 with at least 80 | 107 | 130 |

Both exact-size opportunities involved the same large expert in one
visit. Neither occurred on Queue. Even in the broadest exploratory
range the same layer and expert qualified at most four times across
both inputs. Savings outside the measured sizes are unknown. The
setup timer includes the Vulkan device, pipeline and weight packing,
so it would be wrong to charge the full 29.57 ms per expert in a shared
queue. I kept the path experimental. Before a full graph trial I need
the incremental cost of packing a bank on an existing queue, the cost
of a cache miss, and reuse across independent requests.

Build routes.cpp beside the original graph.cpp with the same GGML
headers and libraries as the CPU graph. Run on cores 4–7 with the GGUF
path followed by the Porto and Queue reference prefixes from the A76
test. Run count_routes.py on the resulting log. I keep router IDs
and per-expert traces out of the repository.
