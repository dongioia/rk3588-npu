# Where Inkling spends 18 seconds

I would start with the IQ2_S gate/up dot on A76. Four physical layers
(6, 7, 8 and 12) account for 4.111 s on Chart and 4.121 s on Garden
in that dot alone. Each runs three times. The other five IQ2_S
layers run once. Visit 42 (layer 18) took the longest as a single
visit, 544–545 ms including attention. Optimizing only that visit
would miss the repetition.

I measured the adaptive Unsloth graph with 128 prompt tokens and a
256 MiB cache on one ROCK 5B+, S104-P, CPUs 4–7 at 2.4 GHz.
I left Rocket unloaded and ran no GPU work. These are warm means of
two profiled calls per text. CPU seconds sum all threads.

| Region | Chart s | Garden s | Chart CPU s | Garden CPU s |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S gate/up, 17 visits | 5.827 | 5.839 | 23.244 | 23.288 |
| IQ2_XS and IQ2_XXS gate/up, one each | 0.523 | 0.524 | 2.088 | 2.089 |
| IQ3_XXS gate/up, 29 including routing and both paths | 2.444 | 2.377 | 9.634 | 9.371 |
| NVFP4 down, 44 including packing | 1.793 | 1.794 | 7.119 | 7.132 |
| All timed nodes | 17.888 | 17.853 | 70.710 | 70.552 |
| Entire prefill | 17.992 | 17.957 | 71.033 | 70.882 |

The four selected rows above are a subset of FFN. All FFN steps took
12.313 / 12.260 s and attention steps 5.547 / 5.564 s. Within attention,
Q took 1.124 / 1.126 s, output 0.929 / 0.934 s and gate 0.909 / 0.915 s
across formats. Embedding and head together took about 29 ms. The
remaining 104 / 104 ms outside GGML includes graph construction,
state copies and profile bookkeeping. I did not assign that to a device.

## What I would move

* **A76 first.** The [ARM IQ2_S dot](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/arch/arm/quants.c)
  looks up grid entries and applies signs inside the dot. I would
  decode a panel once for two or four rows of the same expert, then
  discard it. Keep independent integer sums, Q8_K input, scale bits
  and FP accumulation order. Of 17,408 assignments, 14,882 / 14,838
  belong to experts with at least eight rows in that visit. This is
  potential reuse. The timer includes all MUL_MAT_ID work and cannot
  say how much time the lookups alone cost. A 1.5x speedup across all
  IQ2_S visits would save about 1.94 s before extra costs.
* **Mali.** Test compact IQ2_S with one workgroup reusing the grid
  lookup across routed rows. Start with layer 7, at least 16 rows per
  expert, against grouped ARM. Across IQ2_S this leaves 11,195 / 11,519
  assignments eligible. Count gather, scales, dispatch, synchronization
  and scatter. Keep short groups on CPU. Dense Q8_0 attention offers
  another 2.545 / 2.557 s across projections, overlapping the attention
  figures above. Require a single pass with on-device lane reduction.
  The [four-pass gate](DENSE.md) already lost on device time alone.
* **Rocket.** Keep the [verified IQ3_XXS group](../placement/GRAPH8.md)
  as a control. Only 5,437 / 5,982 of 29,696 IQ3 assignments even reach
  64 rows per expert before checking bank hits and compatible partners.
  For IQ2_S only 1,664 / 2,536 reach 64. First prove an exact signed
  representation, scale boundaries and accumulator range on CPU.
  Charge partial reads, bank setup and final reduction. I would defer
  new hardware chains until the eligible work pays for them. The 64-row
  cut illustrates coverage, it is not a hardware requirement.

I keep the CPU path for all formats, including four IQ4_NL down visits.
Any candidate must reproduce the individual projection, all states and
logits before timing. On failure discard the temporary output and run
the original CPU operator. No accelerator speed or fallback behavior
was measured here. I changed no production code.

## Measurement and replay

[Layers](layers8.csv) lists every visit, zero based. Gate/up and down
are parts of FFN. [Operators](profile8.csv) sums repeated identical
labels within a step and repetition. Steps 1+2i and 2+2i are attention
and FFN for visit i, 0 and 97 the endpoints. A dash means no named
matrix. [Routes](routes8.csv) gives counts of experts by assigned rows.
Each visit has 128 experts and 1,024 assignments. Histograms matched
between repetitions. Row shares cannot substitute for measured time.

I rebuilt a private copy of the [GGML worker](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/ggml-cpu.c)
using the pinned Ninja build. Worker zero stamped existing boundaries
with monotonic and process CPU clocks. I retained fused nodes and
charged team entry and join to the first and last nodes. Workers can
start the next node while the clock is read. Small node intervals
include synchronization noise. The 6,725 intervals telescope within
98 compute calls.

[Runs](runs8.csv) uses 0 for Chart and 1 for Garden. S uses stock GGML
to save 48 post-FFN states. W verifies the rebuilt worker before timing.
A disables stamps in that build. P enables them. I ran APPA then PAAP
after each text's W. The warm ranges in seconds were 17.983–18.018
and 17.987–17.998 (Chart A/P), 17.941–17.947 and 17.955–17.959
(Garden A/P). The mean changes of −0.046% and +0.069% have opposite
signs. I see no basis for a speed claim. I checked 141,557,760 state
values against S and 2,400,696 final logits against llama.cpp bit for
bit. Loading, comparison and file I/O are outside the timed calls.
I did not time decode or complete requests.

From this directory use Python 3 to reproduce the layer table.
For a fresh run use the [model and build pins](README.md), the
[reference files](replay.sh) chart and garden (.i32 and .bin),
absolute paths, and the same CPU guard. Keep the scratch directory
private. The build edits the three scratch sources and saves states.

```bash
python3 -B report8.py | cmp - layers8.csv
set -eo pipefail
umask 077
work=$(mktemp -d)
cp graph.cpp adaptive.inc down.inc instrument.py profile8.cpp a76.py build_profile.sh summarize8.py report8.py "$work/"
cd "$work"
export LD_LIBRARY_PATH="$INKLING_GGML/build/bin"
taskset -c 4-7 bash build_profile.sh "$INK_MODEL" "$INK_REFERENCES" | tee data
python3 -B summarize8.py data
python3 -B report8.py >layers8.csv
```

I used Codex for instrumentation, analysis and checks. See [NOTICE](NOTICE)
for GGML attribution. The generated worker, inputs and model stay local.
