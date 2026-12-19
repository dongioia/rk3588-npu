# T5.21 — Reducing Rocket outputs during readback

I kept the four A76 cores as the default. Larger tiles increased
useful integer work per second inside the Rocket provider. None of
the hybrid variants beat resident llama.cpp on either full response.

| Launch | Real rows | Prefill ms | Completion ms | vs. CPU | Rocket GMAC/s | Exposed wait ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 0 | 1,289.54 | 1,696.86 | — | — | — |
| At up | 4 | 1,294.97 | 1,713.10 | +0.96% | 3.98 | 0.10 |
| At gate | 4 | 1,295.93 | 1,725.78 | +1.70% | 3.64 | 0.11 |
| At gate | 8 | 1,304.31 | 1,716.81 | +1.18% | 4.00 | 0.13 |
| At gate | 16 | 1,311.66 | 1,721.94 | +1.48% | 4.49 | 0.12 |
| At gate | 32 | 1,340.58 | 1,758.73 | +3.65% | 5.87 | 46.01 |
| At gate | 64 | 1,434.79 | 1,846.90 | +8.84% | 6.47 | 158.40 |

These are two observations per variant. Exposed wait covers both
accelerators across the three projections. The four-row early launch
had 43.05 ms of host lead time on average, but the later launch
already hid nearly all device waits. Moving the launch earlier
increased completion time by 12.69 ms. Cache history differs between
those observations. I cannot isolate scheduling effects from contention
or run variation.

At 64 rows the provider call spanned 14.63% of prefill, including
host work. Per worker, direct reduction took 93.85 ms on average
across three projections and the fence wait took 88.22 ms. The two
64-row runs took 221.50 ms and 198.42 ms in the provider, with 432
command misses in the first and 432 hits in the second. They used
different prompts. I could not establish hardware saturation. The
next useful comparison is direct readback versus a cache-friendly
staging buffer at fixed row count and launch timing. The old T5.20
timings use a different number of uncached tokens.

## Validation

Across 14 runs, all 112 token IDs and 17,016,832 float32 logits
matched the stock reference bit for bit. I counted 36 mixed
projections, 108 submissions, 5,184 Rocket tasks and the same
interrupt delta after excluding 141,054 qualification interrupts.
I recorded 3,024 command cache hits and 2,160 misses. The guard
checked clocks and CPU affinity 183 times. All 26 independent
samples reported 2.4 GHz on both Cortex-A76 clusters and 1 GHz on
Mali and Rocket. Only CPUs 4 through 7 were eligible for inference.

## What I changed

I used the T5.20 INT8 layout with three Rocket workers, 1,536
channels per worker and one submission of 48 tasks each. I kept
the original Q4_K scales, minimum correction and order of paired
groups. The three changes are specific to the up projections in
blocks 0, 13 and 26 of the resident lxask model.

* Each worker reads the 48 signed integer planes from the synchronized
  Rocket output buffer in its native four-channel layout. It uses
  NEON to fold each pair into the running float32 sum. The previous
  adapter gathered a second full copy before reducing it. The device
  still writes the original 48 planes. This is host-side reduction
  during readback, not in-device accumulation.
* The Mali shader reduces its integer dots using the original scales
  and explicit floating-point operations. It writes one float per
  output. The host joins the disjoint Rocket and Mali columns.
* I dispatch the up projection as the A76 workers enter the independent
  gate projection. I require the same activation tensor for both.
  The CPU computes gate and any remaining up rows. I wait at the
  point where the graph needs the up result. The launch lead interval
  measures host timing. It cannot establish how many device cycles
  overlapped CPU work.

At 64 rows the old host-visible intermediate array across both paths
held 105 MiB of signed partials. The two reduced arrays hold 2.1875
MiB. Those figures describe logical array sizes. They exclude the
Rocket device buffer, other allocations and the final copy. They
are not DRAM traffic measurements.

## Reproduction

I used the [resident build and guard procedure](README.md) with
`LX_SPLIT=stream bash build.sh "$PROMPT_RS" "$WORK"` in a fresh
directory. Use that binary for write, host and rocket. The model
and the three layer weight banks remain resident throughout.
The original pinned llama.cpp and GGML libraries produce a new
oracle. The CPU control disables the split in the private backend.
I compare the full vocabulary vector before sampling and the chosen
token ID, including the end marker. The host test substitutes scalar
dots for Rocket while running the real Vulkan shader.

Each test uses the same 64-token uncached tail of a real ChatML
prompt for the corresponding question. I prime the earlier prefix
outside timing, discard the tail and continuation between variants
and recompute the tail. This is a fixed prefill workload. The
ordinary command line can reuse more of the prefix. Single-token
decode stays on CPU. The first request asks for the date and the
second for the running kernel version. I recorded the text without
running either suggestion.

The [raw log](stream/measurements.json) uses C for CPU, L for a
four-row launch at up, and A, B, D, E, F for early launches at
4, 8, 16, 32 and 64 rows. I ran CLABDEF on the first input and
FEDBALC on the second. Rows give input index, predictions, prefill,
first sampled token and completion in milliseconds. Prefill includes
prompt construction, tokenization, prefix handling and graph evaluation.
I timed logit capture and sampling equally on both paths and compared
the results outside the timer.

Profile rows give width, early flag, projection count and cumulative
milliseconds for preparation, the provider call, launch lead, exposed
wait and output merge. The next three values are average worker totals
for direct reduction, submission and fence wait. The last two values
count command hits and misses. Provider time includes worker reduction,
driver overhead and waits. The phases overlap. Useful MAC/s divides
the number of integer dot-product multiply-accumulates assigned to
Rocket by provider time. It excludes the CPU and GPU channels.

I checked the return to the ordinary S104-P boot. After the hardware
run I packaged the variant behind the stream build option. I rebuilt
it on the ROCK and verified all widths against the same oracle with
Mali and the scalar substitute for Rocket. I did not repeat the device
cycle after packaging.
