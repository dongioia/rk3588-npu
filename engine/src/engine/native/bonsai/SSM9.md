# Attention gate and SSM output on Bonsai 9B

I would split both projections for warm 64-token prompts. I saved
**411.87 ms and 2.23 CPU seconds per prefill** against Q. B beat
Q and both individual splits in all eight matched groups on
prefill, combined forward time and process CPU time.

| Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q · control | 6.8324 | 4.8534 | 11.6857 | 11.6760–11.6963 | 22.9700 | 18.6932 | 41.6632 |
| G · attention gate | 6.6314 | 4.8561 | 11.4875 | 11.4837–11.4910 | 21.8565 | 18.6944 | 40.5508 |
| S · SSM output | 6.6267 | 4.8565 | 11.4832 | 11.4687–11.4961 | 21.8561 | 18.6924 | 40.5485 |
| B · both | 6.4205 | 4.8559 | 11.2764 | 11.2700–11.2853 | 20.7407 | 18.6940 | 39.4348 |

I measured Q again in the same process. Against that control B
saved 6.03% of prefill time and 9.71% of prefill CPU time. Dividing
CPU seconds by elapsed time gives 3.36 busy cores for Q and 3.23
for B during prefill. Across the whole forward pass I saved 3.50%
of elapsed time and 5.35% of CPU time. Decode took 2.50 ms longer
on average. Its observed ranges overlap.

| Mean prefill saved vs Q, ms | Porto | Queue | Garden | Chart | All | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G | 203.33 | 198.69 | 205.91 | 195.95 | 200.97 | 194.06–206.93 |
| S | 206.02 | 205.84 | 211.30 | 199.59 | 205.69 | 199.09–214.73 |
| B | 413.44 | 410.27 | 411.46 | 412.30 | 411.87 | 408.75–414.55 |

The individual savings add up to 406.65 ms, within 5.22 ms of B.
I cannot tell whether that small difference would repeat. The
two individual CPU savings add up to 2.227 seconds against 2.229
for B. I computed totals before rounding.

## Where the caller spent time

I summed the intervals across 24 calls per operator per prefill
and averaged over eight warm runs. All times are in ms.

| Path and operator | Launch | CPU suffix | Wait | Output | Barrier | Total interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G gate | 2.46 | 272.11 | 60.09 | 11.84 | 0.15 | 346.71 |
| S output | 2.34 | 272.10 | 60.96 | 11.86 | 0.14 | 347.45 |
| B gate | 2.47 | 272.20 | 59.91 | 11.84 | 0.15 | 346.62 |
| B output | 2.15 | 272.05 | 59.03 | 11.87 | 0.16 | 345.29 |

The caller computes its suffix while Mali runs. The wait covers
only the remaining time until completion. I measured savings on
the full graph. The intervals above exclude activation conversion.
Initial packing took 103.77 ms for gate and 105.41 ms for output.
I will compare B with Q at 32 and 128 tokens before changing any
default.

## Which work moved

I kept [Q](QKV9.md) as the control. All four paths split the
eligible FFN gate, up and down projections and joint QKV or
separate Q. I changed only two other matrix products on the 24
recurrent blocks. G splits attention gate, S splits SSM output
and B splits both. The recurrent state update stays on the CPU.

For each selected matrix, Mali computes columns 0 through 2,047
while four A76s compute the remaining 2,048. I used the same
four-row shader as Q on 64 rows of length 4,096. I kept both
Q8_0 scales per 64 weights and the four FP32 lanes. I checked
the number of calls and distinct weight slots per request.
Decode stays on the CPU.

One slot holds 2,048 × 64 × 20 bytes. Each operator uses 24 slots
or 60 MiB of packed weights plus a 2.5 MiB spare slot. B uses
120 MiB plus 5 MiB of spare capacity. I kept the original CPU
panels. These are weight sizes. All variants share one process
and keep both allocations after the first group of requests.
Peak process RSS cannot isolate their individual memory costs.

## Checks and timing

I used one ROCK 5B+ running S104-P, CPUs 4–7 at 2.4 GHz and
Mali-G610 at 1 GHz. Rocket stayed unloaded. I took the first 64
tokens of Porto, Queue, Garden and Chart and ran 16 decode steps.
I cleared model state for each request. I ran each group of four
paths three times and excluded the first group for each text.
The first timed orders were QGBS, GSQB, SBGQ and BQSG. I reversed
each for the second timed group. Each path occupied each position
twice. I paired the eight runs per path by text and round.

During the excluded groups I recomputed the new GPU columns on
ARM before scaling and compared 25,165,824 FP32 values per
operator byte for byte. Across all 48 requests I checked prompt
IDs, 816 greedy choices and 202,629,120 finite logits against
the [stock oracle](LENGTHS.md#replay). I checked the last prefill
vector and each decode vector. These checks cover one board,
one length and the sampled inputs.

I summed forward calls for elapsed time and measured process
CPU time around those calls. I excluded loading, tokenization,
state clearing, output comparisons and token selection. The
first use includes packing and extra checks. I used warm runs
for performance comparisons.

## Replay

Follow the [graph setup](OPS9.md#replay) through length_oracle.
From this directory under the same guard run

    taskset -c 4-7 bash replay.sh ssm9 "$model" "$root"

I saved the [measurements](ssm9.txt) in the [Q format](QKV9.md#replay).
The gate and ssm rows give the call count and nanoseconds for
launch, caller suffix, wait, output, barrier and total interval.
The corresponding bank rows give columns, populated slots and
initial packing ms. Run `python3 analyze_ssm9.py` and
`python3 -m unittest test_ssm9` here to check the published rows.
