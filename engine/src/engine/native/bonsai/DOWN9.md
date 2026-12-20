# Splitting the down projections on Bonsai 9B

I saved **858 ms of prefill and 4.55 CPU seconds** by moving
half the eligible down columns to Mali. D beat the resident
control R in all eight timed pairs on prefill, combined forward
time and process CPU time. I kept D as an experimental path.

| Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 8.2882 | 4.8597 | 13.1479 | 13.1412–13.1589 | 30.4608 | 18.7177 | 49.1785 |
| D | 7.4301 | 4.8586 | 12.2888 | 12.2456–12.5149 | 25.9061 | 18.7153 | 44.6214 |

I saved 10.35% of prefill time and 14.95% of its CPU time.
Dividing process CPU seconds by elapsed time gives 3.68 busy
cores for R and 3.49 for D during prefill. The CPU still does
most of the work. Over all forward calls I saved 6.53% of elapsed
time and 9.27% of CPU time. Decode changed by just 1.09 ms.
I excluded loading, tokenization, state reset and output checks.

| Text | Mean prefill saved ms | Mean combined saved ms | Mean combined CPU saved ms |
| --- | ---: | ---: | ---: |
| Porto | 890.57 | 881.02 | 4,551.51 |
| Queue | 888.48 | 889.29 | 4,553.73 |
| Garden | 892.61 | 897.42 | 4,562.89 |
| Chart | 760.52 | 768.81 | 4,560.20 |

Paired prefill savings ranged from 625.30 to 897.64 ms. I kept
the slowest Chart run at 7.662 s. Its two recorded barrier totals
rose to 14.73 and 15.66 ms. That explains only part of the gap.
The cause of the rest is unknown.

I measured 1,273.40 ms in the 31 down intervals on D. The calling
worker spent 1,016.33 ms computing its suffix while Mali ran,
then 234.86 ms waiting for completion. These intervals exclude
activation conversion. They cover less than the full nodes in
the previous profile. I used the paired graph timings for savings.
Initial down packing took 401 ms once, outside the timed pairs.

I will next test joint QKV and separate Q against D. They have
the same shape and together took 1.496 s in the earlier profile.
I will keep decode on the CPU and leave Rocket out until I have
an exact way to cut [partial sum traffic](OPS9.md#what-i-can-move).

## What changed

I kept [the resident gate and up split](OPS9.md) in both paths.
R runs down entirely on the four A76s. In D I gave Mali-G610
columns 0 through 2,047 of each 4,096-column down matrix in
blocks 0 through 30. The CPU computes the other half while Mali
runs. Block 31 still uses the CPU for its single row. I changed
neither attention nor decode.

I extended the four-row shader from 64 to 192 blocks of 64
weights per dot. It preserves the four lanes, the two Q8_0 scales
per weight block and the final FP32 addition order. I used a
second Vulkan queue object with 31 populated slots. Each holds
2,048 × 192 × 20 bytes, for 232.5 MiB of extra packed weights.
I reserved another 7.5 MiB slot. I kept the original CPU panels.
This costs memory even in R once D has run in the same process.

## Checks and boundaries

I used one ROCK 5B+ running S104-P with four A76s at 2.4 GHz
and Mali-G610 at 1 GHz. Rocket stayed unloaded. I used the same
four 64-token prompts, 16 decode steps, stock oracle and timing
boundaries as in the [profile](OPS9.md). I disabled the node
clocks for both paths. I excluded the first pair per text from
the means. The remaining two pairs per text swap order.

In the first D run for each text I recomputed every GPU down
value on the A76s before scaling. I compared 16,252,928 FP32
values byte for byte. I also checked every prompt ID, 408 greedy
choices and 101,314,560 finite logits against stock GGML across
the 24 requests. Each D prefill visited 31 distinct down slots.
These checks cover the sampled graph and prompts. I have yet to
measure other prompt lengths, model sizes or cold starts with D.

## Replay

Follow the [profile setup](OPS9.md#replay) through length_oracle.
In a fresh private output directory under the same guard run

    taskset -c 4-7 bash replay.sh down9 "$model" "$root"

I saved the [request rows](down9.txt) using the [length run
format](LENGTHS.md#replay). Down rows give the number of calls
and nanoseconds for launch, caller suffix, wait, output, barrier
and total interval. Downbank gives columns, slots and initial
packing ms. Run `python3 analyze_down9.py` and
`python3 -m unittest test_ops9` here to check the published rows.
