# Inkling 2 Mini · using the end of S9 for another expert

I saved 0.555 ms per group by starting expert 111 early instead of
waiting for S9. Against four A76 cores the paired saving was only
0.041 ms. I keep A76 as the default. The early schedule saved 21.12%
process CPU time in paired comparisons and merits a CPU-saving option
if the gain holds on full requests.

## What kept S9 on the critical path

The previous three-expert median was 4.023 ms from the last CPU
worker finishing to S9 returning. I measured 4.183 ms in this run
with timestamps enabled. The difference includes run-to-run variation.
I cannot decompose the earlier calls retroactively.

I clipped all intervals at the end of experts 3 and 37. In each wave
I followed the stripe that finished reduction last. This counts each
wall interval once. The means below add up before rounding. F has a
mean tail of 4.404 ms. S and T start the same clock when 3 and 37
finish, even while 111 runs in T.

| Mean exposed ms over 32 calls | F | S | T |
| --- | ---: | ---: | ---: |
| Before the first submit in a wave | 0.383 | 0.398 | 0.661 |
| From first submit to the selected stripe starting its submit | 0.290 | 0.147 | 1.170 |
| Submit call | 0.032 | 0.033 | 0.032 |
| Output buffer wait | 2.151 | 2.215 | 2.573 |
| Base-8 reduction on A76 | 1.430 | 1.441 | 1.467 |
| Return after reduction | 0.117 | 0.111 | 0.265 |
| Gaps between calls | 0.001 | 0.001 | 0.001 |
| Total | 4.404 | 4.346 | 6.170 |

In F the output buffer wait accounts for 48.8% and reduction for
32.5%. The submit call itself accounts for 0.7%. As a cross-check,
the mean time with at least one stripe in a BO wait was 2.385 ms.
At least one stripe was reducing for 1.816 ms. These two intervals
can overlap. The wait includes device work and host scheduling.
The timestamps cannot separate IRQ delivery, fence signaling and
wakeup or prove that a CPU core was idle.

## What I timed

I repeated the [three-expert run](PARALLEL8.md) as F and captured the
next busiest expert from the same 128-token Inkling 2 Mini prompt.
On the first visit to physical layer 11, experts 44, 3, 37 and 111
received 109, 50, 48 and 47 rows. I compared the first three fixtures
byte for byte with the earlier capture and all 147 state and logits
files with the CPU reference.

Each gate/up projection uses resident IQ3_XXS weights and K = N = 2304.
I used four Cortex-A76 cores at 2.4 GHz on a ROCK 5B+ and three
Rocket cores at 1 GHz. CPU workers, caller and provider share cores
4–7. I used no Mali compute. I measured isolated prefill projections.
I have no generation or full-request timings for this schedule.

* F runs [S9](TIME8.md) on expert 44 and four CPU workers on 3 and 37.
  I use it only to measure the original tail.
* A runs all four experts on the same four CPU workers.
* S runs F and waits for both branches before dispatching 111.
* T lets the last CPU worker release the team to run 111 as soon
  as 3 and 37 finish. A uses the same barrier before 111.

I quantize all participating rows first, including 111 in A, S and T.
The timer covers quantization, scheduling, products, waits and reduction.
I exclude weight preparation, output poisoning and comparison. I keep
all CPU packs for fallback. The table gives medians, ranges and
nearest-rank p95 over 32 calls per path. I repeated ASFT, STAF, TFSA
and FATS eight times. CPU time covers all process threads. CPU load
is the median per-call ratio to wall time, with 100% per core.

| Expert group | Median ms | Range ms | p95 ms | CPU ms | CPU range ms | CPU % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F · three experts, S9 | 10.143 | 9.545–13.538 | 12.244 | 27.608 | 26.939–28.108 | 270.6 |
| A · four experts, A76 | 12.120 | 11.806–13.489 | 13.105 | 46.450 | 46.399–46.620 | 383.3 |
| S · fourth after S9 | 12.516 | 11.586–13.596 | 13.516 | 36.389 | 35.981–37.351 | 289.8 |
| T · fourth as soon as ready | 12.159 | 11.037–14.900 | 13.861 | 36.678 | 35.632–37.743 | 303.0 |

## What the fourth expert cost

T beat S in 20 of 32 rounds. The median paired changes were −4.49%
elapsed and +0.98% CPU time. In all 32 rounds the whole fourth
projection fit inside the S9 call. Its median duration rose from
2.196 ms to 2.969 ms. S9 itself rose from 9.861 to 11.663 ms.
The median interval from the fourth expert finishing to S9 returning
was still 3.058 ms.

The largest change was before submission. The median paired increase
there was 1.671 ms, including a 1.148 ms median increase in the gap
between the first submit and the selected stripe starting its submit.
The second wave accounted for most of the extra exposed time.
These are independent paired medians. I cannot infer the cause of the
skew from wall clocks alone.

Against A, S took 3.19% longer and saved 21.75% CPU time. T won on
latency in 18 rounds and saved CPU time in all 32. The median paired
latency change was −0.32%, even though the separate medians slightly
favor A. T also had the highest p95. It misses the [placement
criteria](decision.md).

I would next let the CPU team pick up short column ranges of 111
after all three submissions of wave two, then yield before the next
wave. I would compare against T and A on the same routes. The observed
3.058 ms alone does not justify adding another whole expert.

## How I checked the run

I used Codex to add timestamps to the benchmark copy of the
[provider](tail8.py) and to check the [scheduler](tail8.inc).
Each S9 call uses three synchronous waves of three submissions,
six product tasks per submission. I counted 900 completions and
5,400 tasks in 100 hybrid calls, plus 151 interrupts from
[qualification](../../../../../kernel/diagnostics/qualification.csv)
and the layer check. I verified the return to S104-P.

I checked all paths before timing. On a separate instance I injected a
NaN after checking T, disabled S9 on mismatch, recomputed all four
experts on CPU and verified another CPU call with no new submissions.
This tests output rejection. I did not simulate a hardware hang.
I compared 75,430,656 FP32 values in 135 groups against GGML byte
for byte, including warmup and recovery.

For a new private capture I added "extra" after "cpu" in the label
list of a scratch copy of [triad_trace.inc](../inkling/triad_trace.inc)
and built blocks.cpp with INKLING_TRIAD_TRACE. INPUTS needs all four
.routed files from that run. With INKLING_GGML and ROCKET_OBJECTS set
for [the build](build_accumulate.sh), the first command runs CPU
emulation. I used the board guard for the live run. The two Python
commands only need the [recorded timings](tail8.txt).

```sh
INK_TAIL8=1 bash build_accumulate.sh INPUTS NEW_DIRECTORY
python3 -B analyze_tail8.py
python3 -B -m unittest test_tail8
```

Each match line gives the round and path, wall and process CPU ms,
then offsets in ms from group start for the end of quantization,
first and last CPU worker, S9 entry and return, and expert 111 start
and finish. Zero pairs mean an absent branch. Hybrid lines append
three waves, each with two wave boundaries and three stripes of
six timestamps for the start and end of submit, BO wait and reduction.
