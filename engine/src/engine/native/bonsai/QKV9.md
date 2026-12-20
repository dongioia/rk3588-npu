# Splitting QKV and Q on Bonsai 9B

I saved **567 ms and 3.00 CPU seconds per prefill** by giving
Mali half of each QKV and Q projection. Q beat D in all eight
timed pairs on prefill, combined forward time and process CPU
time. I used the D runs in this comparison as the baseline.

| Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 7.3987 | 4.8631 | 12.2618 | 12.2545–12.2708 | 26.0002 | 18.7129 | 44.7130 |
| Q | 6.8313 | 4.8635 | 11.6948 | 11.6820–11.7033 | 22.9972 | 18.7256 | 41.7228 |

Prefill took 7.67% less time and 11.55% less CPU time. Dividing
process CPU time by elapsed time gives 3.51 busy cores during
prefill for D and 3.37 for Q. Over all forward calls I saved
4.62% of elapsed time and 6.69% of CPU time. Decode took 0.36 ms
longer on average. The paired prefill savings ranged from
559.93 to 573.88 ms.

| Text | Mean prefill saved ms | Mean combined saved ms | Mean combined CPU saved ms |
| --- | ---: | ---: | ---: |
| Porto | 570.61 | 570.49 | 3,001.52 |
| Queue | 565.54 | 564.85 | 2,996.43 |
| Garden | 568.03 | 572.24 | 2,997.55 |
| Chart | 565.51 | 560.68 | 2,965.53 |

Initial packing took 374.38 ms once. Across the 32 new intervals
I measured 912.07 ms per warm prefill. The calling worker spent
726.81 ms computing its suffix concurrently with Mali and another
150.09 ms waiting for completion. Launch and output took 3.19
and 31.64 ms. These intervals exclude input conversion. I used
the paired forward calls for the savings above.

I will use Q as the experimental control for attention gate and
SSM output. Both use 4,096 by 4,096 matrices. Together they took
1.122 s in the [earlier profile](OPS9.md). I have yet to measure
their cost with Q.

## Which columns moved

I used [D](DOWN9.md) as the control. Both paths give Mali half
the eligible gate, up and down columns. Q adds the first 4,096
columns of 24 joint QKV and eight separate Q matrices. Each
multiplies 64 input rows by 8,192 weight rows of length 4,096.
The four A76s compute the remaining columns concurrently. I kept
separate K and V, recurrent state updates and decode on the CPU.

I reused the four-row shader and its two activation scales per
64 weights. Each new Vulkan slot holds 4,096 × 64 × 20 bytes,
or 5 MiB. I packed 32 slots once and reserved one spare. That
adds 160 MiB of packed weights and 5 MiB of unused capacity.
I retained the CPU panels. D and Q share a process, so the new
allocation stays mapped during later D requests too.

## What I checked

I ran Bonsai 9B Q2_0 on one ROCK 5B+ running S104-P with CPUs
4–7 at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded.
I used the first 64 tokens of Porto, Queue, Garden and Chart.
I cleared model state for each request and ran 16 decode steps.
I alternated order over three pairs per text and dropped the
first pair per text. This left eight pairs, one per order per text.

In the excluded pairs I checked all GPU down values on both
paths against ARM and all 33,554,432 new QKV and Q values on Q
before scaling. I compared prompt IDs, 408 greedy choices and
101,314,560 finite logits byte for byte with the stock GGML
oracle over all 24 requests. I checked the slot masks and call
counts for every request. These checks cover the sampled inputs.

I summed forward calls for elapsed time and measured process
CPU time around those calls. I excluded loading, tokenization,
state clearing, output comparisons and token selection. The
results apply to warm inference at this length on one board.

## Replay

Follow the [graph setup](OPS9.md#replay) through length_oracle.
From this directory under the same guard run

    taskset -c 4-7 bash replay.sh qkv9 "$model" "$root"

I saved the [measurements](qkv9.txt) in the [D format](DOWN9.md#replay).
The qkv rows give the call count and nanoseconds for launch,
caller suffix, wait, output, barrier and total interval. The
qkvbank row gives columns, populated slots and initial packing
time in ms. Run `python3 analyze_qkv9.py` and
`python3 -m unittest test_qkv9` to check the published rows.
