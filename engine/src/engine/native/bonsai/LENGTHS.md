# Why keeping 465 MiB of weights on Mali saved less than 1%

I measured the copy inside the full Bonsai 9B graph. With a 64-token
prompt I spent **69.77 ms** staging weights in an 8,362.72 ms prefill.
The resident path removed those copies and saved **68.32 ms** in
prefill. It recovered almost the entire measured cost. That cost
was only 0.83% of prefill and 0.53% of the combined forward time.

I measured 69.41 ms of calling-thread CPU time for the same copies
against 49.36 CPU seconds for the request. Avoiding that work
saved 66.93 ms of process CPU time on average. Average busy cores
during prefill went from 3.66 to 3.68. I saved a little CPU work
by finishing sooner, with no evidence of extra CPU capacity while
the request ran.

## Full graph results

H copies the packed prefix on each projection. R keeps it in
a mapped Vulkan slot. I gave Mali half the columns in both cases.
These are means over eight requests per cell except for the range.
I computed totals before rounding.

| Prompt | Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | H | 4.2945 | 4.8573 | 9.1518 | 9.1378–9.1789 | 15.4511 | 18.7393 | 34.1904 |
| 32 | R | 4.2279 | 4.8628 | 9.0907 | 9.0739–9.1182 | 15.3838 | 18.7413 | 34.1251 |
| 64 | H | 8.3627 | 4.8659 | 13.2287 | 13.2054–13.2670 | 30.6087 | 18.7489 | 49.3576 |
| 64 | R | 8.2944 | 4.8678 | 13.1622 | 13.1389–13.2052 | 30.5390 | 18.7517 | 49.2906 |
| 128 | H | 16.5191 | 4.8552 | 21.3743 | 21.3650–21.3847 | 61.2630 | 18.7152 | 79.9782 |
| 128 | R | 16.4720 | 4.8552 | 21.3272 | 21.2953–21.4938 | 61.1932 | 18.7120 | 79.9052 |

Across 24 equally weighted pairs, R saved 58.22 ms of combined
time (0.40%) and 68.39 ms of process CPU time (0.13%). R finished
sooner in 23 pairs and used less process CPU time in all 24.
I would keep R for further resident tests. I see little reason
to spend more time on weight staging. The service defaults stay
unchanged.

## Where the time went

I measured milliseconds per prefill on the Vulkan queue owner.
Copy changed little with length because each prompt uses the same
weights once. The columns below cover consecutive intervals. Covered
includes those intervals and bookkeeping. Other is the rest of the
prefill, including operations outside the 62 measured projections.

| Prompt | Path | Copy | Submit | Suffix | Wait | Output | Barrier | Covered | Other |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | H | 69.16 | 4.32 | 1055.22 | 221.78 | 45.94 | 0.42 | 1397.24 | 2897.27 |
| 32 | R | 0.00 | 4.54 | 1055.03 | 222.19 | 45.90 | 0.41 | 1328.23 | 2899.67 |
| 64 | H | 69.77 | 5.35 | 2099.12 | 432.17 | 91.37 | 0.53 | 2698.74 | 5663.98 |
| 64 | R | 0.00 | 5.99 | 2099.71 | 432.10 | 91.38 | 0.51 | 2629.87 | 5664.54 |
| 128 | H | 71.88 | 7.27 | 4205.13 | 805.40 | 181.24 | 0.63 | 5272.02 | 11247.07 |
| 128 | R | 0.00 | 8.47 | 4204.44 | 807.84 | 181.29 | 7.84 | 5210.07 | 11261.92 |

The copy accounted for 1.61%, 0.83% and 0.44% of H prefill at
32, 64 and 128 tokens. At 64 tokens the queue owner spent 2.10 s
computing its CPU columns while Mali could run. It then waited
another 0.43 s and spent 0.09 s copying the results. The other
5.66 s outside the measured intervals barely changed. I would
profile those remaining operations by layer before moving more
work to Mali. The fence wait alone does not measure GPU execution.

## Variation and the one slower pair

I report paired H minus R. Positive values favor R. Savings use
the H mean as denominator. CPU values are summed process time.

| Prompt | Measure | Mean ms | Median ms | Range ms | Savings | R wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | prefill | 66.60 | 66.46 | 56.56 to 75.80 | 1.551% | 8/8 |
| 32 | decode | -5.53 | -4.47 | -18.49 to 3.17 | -0.114% | 1/8 |
| 32 | total | 61.07 | 61.12 | 52.47 to 72.78 | 0.667% | 8/8 |
| 32 | CPU prefill | 67.25 | 67.47 | 54.98 to 75.57 | 0.435% | 8/8 |
| 32 | CPU decode | -1.98 | -3.19 | -13.81 to 11.97 | -0.011% | 2/8 |
| 32 | CPU total | 65.27 | 65.45 | 41.17 to 85.23 | 0.191% | 8/8 |
| 64 | prefill | 68.32 | 69.40 | 62.00 to 72.96 | 0.817% | 8/8 |
| 64 | decode | -1.83 | 0.00 | -17.37 to 17.50 | -0.038% | 4/8 |
| 64 | total | 66.49 | 63.43 | 54.88 to 89.94 | 0.503% | 8/8 |
| 64 | CPU prefill | 69.71 | 77.25 | 44.08 to 88.45 | 0.228% | 8/8 |
| 64 | CPU decode | -2.78 | -2.66 | -30.38 to 19.98 | -0.015% | 3/8 |
| 64 | CPU total | 66.93 | 71.44 | 23.78 to 101.57 | 0.136% | 8/8 |
| 128 | prefill | 47.10 | 72.25 | -114.90 to 76.70 | 0.285% | 7/8 |
| 128 | decode | 0.00 | 0.94 | -6.78 to 4.16 | 0.000% | 5/8 |
| 128 | total | 47.10 | 71.74 | -119.25 to 80.45 | 0.220% | 7/8 |
| 128 | CPU prefill | 69.79 | 66.37 | 27.23 to 112.15 | 0.114% | 8/8 |
| 128 | CPU decode | 3.18 | -1.05 | -22.10 to 39.11 | 0.017% | 4/8 |
| 128 | CPU total | 72.97 | 62.09 | 21.79 to 133.08 | 0.091% | 8/8 |

I kept the slower Garden pair at 128 tokens. R took 114.90 ms
longer in prefill and 119.25 ms longer overall. Of that prefill
difference, 113.05 ms fell outside the measured projections.
Within them, an extra 57.74 ms at the barrier and 15.00 ms of fence
wait offset the 71.85 ms copy saving. CPU time still fell by
50.07 ms overall. These intervals locate the delay. I did not
identify its cause. Median prefill savings at 128 tokens were
72.25 ms versus a mean of 47.10 ms.

Each row below averages two pairs for one text and length.

| Prompt | Text | Prefill ms | Combined ms | CPU total ms |
| ---: | --- | ---: | ---: | ---: |
| 32 | Porto | 64.30 | 62.69 | 63.20 |
| 32 | Queue | 70.38 | 58.72 | 58.54 |
| 32 | Garden | 61.52 | 58.67 | 69.82 |
| 32 | Chart | 70.18 | 64.19 | 69.52 |
| 64 | Porto | 72.61 | 59.27 | 83.90 |
| 64 | Queue | 64.33 | 65.16 | 51.15 |
| 64 | Garden | 64.05 | 58.70 | 33.94 |
| 64 | Chart | 72.29 | 82.82 | 98.72 |
| 128 | Porto | 74.60 | 75.67 | 73.94 |
| 128 | Queue | 73.20 | 76.78 | 131.78 |
| 128 | Garden | -29.35 | -30.83 | 38.21 |
| 128 | Chart | 69.95 | 66.80 | 47.95 |

## Setup and guard

I measured 0.936 s of CPU panel packing, 0.913 s for H weight
packing and 1.102 s for R. The banks stayed in memory together.
I observed a peak process RSS of 5,377.6 MiB. The setup timings
are single observations in a fixed order. They do not establish
a break-even request count.

I checked 628 joint clock and affinity samples during reference
generation and 2,124 during comparison. The longest sample gap
was below 0.505 s. Peak guard temperature was 72.076 °C. All 72
comparison requests matched 1,224 token choices and 303,943,680
FP32 logits. I removed the temporary model after verifying its
hash and checked the boot, clocks, power settings and boot selector.

## How I measured the copy

I kept the [same two policies](RESIDENT9.md) in one Bonsai 9B
Q2_0 process. On the first use H packs the weights into ordinary
memory. H then copies 7.5 MiB for each of 62 projections into a
reusable Vulkan slot on every prefill. R packs directly into 62
mapped slots and reuses them. Both paths use the same shader,
a coherent allocation, the same dispatch width and a fence before
reading the output. Both still stage activations, read the weights
on Mali and copy the results into the graph. I checked the packed
bytes for equality at the end of the run.

I extended the graph hook to accept 32, 64 and 128 actual rows.
Each dispatch covers 6,144 of the 12,288 columns of an eligible
gate or up matrix with K4096. I kept four rows per invocation.
I selected the recorded dispatch height from the graph shape
and checked it against the token count. I required 62 distinct
matrices per prefill and no GPU calls during decode. I checked
the original shader hashes and validated SPIR-V, local size,
NoContraction and the storage and workgroup limits.

I measured the following intervals on the worker that owns the
Vulkan queue. I sum them over the 62 projections in one prefill.

* Copy covers the explicit weight memcpy. I took separate wall
  and calling-thread CPU readings around it.
* Submit covers command selection, activation staging and queue
  submission.
* Suffix runs from submission until that worker finishes its
  assigned CPU columns. GPU work can overlap this interval.
* Wait covers the remaining fence wait. It cannot tell me how
  long the GPU ran before the worker started waiting.
* Output covers copying the GPU result. Barrier includes the
  remaining time until the owner returns from the worker barrier.
* Covered runs from entry into the queue callback until the owner
  returns from that barrier. It includes the above wall intervals,
  bookkeeping, and first-use packing in warmups. Other is the rest
  of the prefill. I did not add CPU seconds to wall time.

The clock readings include their own overhead. Both policies
use the same instrumentation except for the copy clocks, which
only run on H. I measured elapsed intervals on the host. I did
not measure GPU cycles, hardware memory traffic or power.

## Workload and checks

I used one ROCK 5B+ running S104-P (patched v7.4-rc4), CPUs 4–7
at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded. I
used four A76 threads, passive OpenMP waiting and a 2,048-token
context. I kept the original 128-token batch and microbatch.
Each input was the first 32, 64 or 128 tokens of Porto, Queue,
Garden or Chart. I rotated the length order between texts.
Prefixes of the same text share tokens.

For each text and length I ran three pairs, alternating HR and RH.
I reversed the starting order between cases. I cleared model
memory before each request and excluded the first pair of each
case from timing summaries. This left eight pairs at each length,
one in each order per text. Only the very first pair had to prepare
the weight banks. The remaining warmups also had resident weights.

I built the reference in a separate process with the unmodified
GGML backend. For both variants I compared prompt IDs, the last
prefill logit vector, each of 16 decode vectors and all 17 greedy
choices byte for byte. I checked every logit for finiteness.
The CPU runs decode in both variants. The combined time is the
sum of the forward calls and excludes loading, tokenization,
context clearing, token selection and comparison. Process CPU
seconds sum CPU work across threads during those calls. They
exclude other processes and separate kernel threads.

## Replay

Follow the [graph build setup](GRAPH9.md#replay) with a fresh
private root, the same board guard, model and pinned GGML build.
From this directory run

    taskset -c 4-7 bash replay.sh length_oracle "$model" "$root"
    taskset -c 4-7 bash replay.sh length9 "$model" "$root"

Run `python3 analyze_lengths.py` and `python3 test_lengths.py`
for the [records](lengths.txt). Input rows give case ID, text and
prompt length. Verified rows give case, path, prefill and decode
ms, cumulative peak RSS in KiB, round and process CPU ns for the
two phases. Copies gives explicit weight staging bytes. Profile
rows give copy wall, copy CPU, submit, suffix, wait, output,
barrier and covered time in ns. Banks gives columns, matrix count
and host and mapped packing ms. I keep model and oracle files
private.
