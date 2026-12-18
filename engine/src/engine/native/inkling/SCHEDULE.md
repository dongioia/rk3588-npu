# Phase scheduling on RK3588

For the current decode schedule see [T5.15](GENERATION.md). These results describe T5.13. See [T5.14](GROUPED.md) for the updated MoE path.

For the optional [adaptive session](ADAPTIVE.md), choose automatic
threading (zero), bind in order 4,5,6,7,0,1,2,3 and set a positive
expert budget. One MiB enables temporary execution with no retained
panels. A zero budget turns off this path. Explicit thread counts take
priority over automatic selection. The default build is unchanged.

* Decode uses eight workers for the MoE graph, four for attention,
  embeddings and vocabulary projection. Both paths use the original
  GGML operators, scales and reduction order.
* A 127-token tail now uses the same eight-worker MoE policy and IQ3
  gate selector as a 128-token block. The input length is checked and
  the mask, routing statistics and work lists use the true row count.
* A reverse pass through the top-eight IDs builds a stable list for
  each expert. This removes one complete scan per selected expert.
  It adds 4,608 bytes of fixed-size indices on the routing worker.
  These lists and the quantized input scratch are per visit. There is
  no persistent activation cache.

## Controlled decode

Each window starts with its own 128-token prefill. The benchmark saves
the resulting history and restores it before each 16-token greedy run.
It compares 200,058 float32 logits at every step with the first
four-worker run. Timed sections include the complete forward pass,
excluding history restoration, comparison and greedy selection.

| Window | MoE workers | Run means in ms/token | Median | Tokens/s |
| --- | ---: | --- | ---: | ---: |
| A | 4 | 331.738, 326.784, 326.880, 327.038 | 326.959 | 3.058 |
| A | 8 | 322.416, 319.083, 318.871, 319.219 | 319.151 | 3.133 |
| B | 4 | 344.053, 328.224, 328.608, 328.102 | 328.416 | 3.045 |
| B | 8 | 320.063, 320.683, 321.406, 320.699 | 320.691 | 3.118 |

Order was 4,8,8,4 twice per window. All eight-worker runs beat the
fastest corresponding control. Throughput rose 2.45% and 2.41%.
The first control includes possible cold pages after boot. Dropping
the first control still leaves a gain in both windows. The preliminary
series with competing compilation was discarded. These are short
runs on two windows of one sequence, without a power measurement.

## Complete requests

One additional 128+16 request per cell, seconds. The GGML control
already uses eight workers for 128-token MoE. These numbers combine
the earlier IQ3 improvements with the new decode policy.

| Window | Execution | Prefill | Decode | Total |
| --- | --- | ---: | ---: | ---: |
| A | GGML | 24.099 | 5.249 | 29.348 |
| A | Temporary | 19.206 | 5.118 | 24.325 |
| A | 256 MiB | 19.246 | 5.133 | 24.379 |
| B | GGML | 24.054 | 5.242 | 29.296 |
| B | Temporary | 19.088 | 5.139 | 24.228 |
| B | 256 MiB | 19.044 | 5.138 | 24.182 |

The temporary and retained paths matched GGML bit for bit at all
17 points. A separate teacher-forced check against the pinned
llama.cpp CPU reference matched 288 intermediate states and 1,200,348
logits across both windows. Both Rust library configurations passed
their unit test. The adaptive Rust path matched 294 reference files
on A and the pinned greedy token digest. Retention changed total
time by less than 0.3% in either direction. Start with temporary
execution on this workload.

## Continuous history and clocks

On the pinned WikiText-2 input the session advanced through 2,048
positions in 17 calls. After 1,024 positions it took one token and then
127. The other 15 calls used 128. Each checkpoint matched all 200,058
reference logits bit for bit, 3,400,986 comparisons per pass. The
127-token call moved 22,480 routed rows to ARM and fell from 28.855
to 21.057 seconds. Total forward time fell from 337.284 to 331.239
seconds (1.79%). This is one before/after pair across boots.

Retention alternated on, off, off, on with a persistent 256 MiB cache
and a separate zero-slot selector. With the new schedule, medians on
128-token blocks were 20.804 seconds retained and 20.867 temporary.
The retained path recorded 805 hits, 205 loads and 161 evictions.
Blocks contain different text and context lengths. This comparison
cannot isolate a causal cache benefit.

On this ROCK 5B+ the performance governor reported 1.8 GHz for A55
and 2.4 GHz for both A76 clusters, equal to their policy maxima. All
497 roughly one-second samples spanning part of the trace check and
the entire final long run agreed. The maximum sampled temperature
for that run was 69.307 °C. These readings describe cpufreq policy
values. They cannot rule out brief fluctuations between samples.
The isolated decode comparison preceded this clock sampler.

## Reproduction

Use the [adaptive](ADAPTIVE.md) and [long-context](README.md) checks
to produce separate reference directories. Under the same CPU guard
run the following command in this directory.

```bash
bash verify_schedule.sh MODEL INPUT ADAPTIVE_DIRECTORY LONG_DIRECTORY NEW_DIRECTORY
```

[Measured runs](schedule_results.json) include per-block timing,
routing counts and decode section times. Data exclude model content.
