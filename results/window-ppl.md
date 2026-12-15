# Qwen3.5-4B on 32 fixed windows

I measured **8.59291** perplexity on the hybrid Rocket path, 0.281% above
the archived open BSP run. Lower is better. Rocket had lower loss on 15
of the 32 paired windows. This sample measures prediction quality on
fixed histories. It establishes neither speed nor statistical equivalence.

| Path | Perplexity | Rocket relative to this path |
|---|---:|---:|
| Rocket with CPU W8 output | 8.59291 | — |
| Open BSP W4A8 | 8.56884 | +0.281% |
| CPU Q4 | 8.28549 | +3.710% |
| CPU Q8 | 8.15608 | +5.356% |

I dropped each window in turn from both sides and recomputed perplexity
on the remaining 7,905 targets. The Rocket gap stayed positive in all
32 comparisons against each reference. It ranged from +0.183% to +0.348%
against BSP, +3.470% to +4.219% against Q4 and +5.123% to +5.774% against
Q8. This checks sensitivity to a single window. Consecutive windows can
share context across a document, so these ranges are not confidence intervals.

I also split the paired token losses at the scoring block boundary.
Relative to BSP the gap was +0.438% for targets 257–384 and +0.122%
for 385–511. The shorter block had the smaller gap. The mean absolute
difference was 0.09623 nats per token across both blocks, compared with
a signed mean of +0.00281. Differences in opposite directions partly
cancel in the aggregate.

| Windows (one-based) | Scoring jobs | Two G1 controls | Interrupts on CPU 7 | Peak °C |
|---|---:|---:|---:|---:|
| 1–21 | 93,996 | 141,054 | 235,050 | 74.846 |
| 22–32 | 49,236 | 141,054 | 190,290 | 73.000 |

All four controls reproduced the 129 expected IDs. Each window added
4,476 jobs. I checked the three accelerator interrupt counters against
the job totals at 1 GHz and verified the return to the default kernel
after each run.

## How I scored the windows

I used the original 32 consecutive windows of 512 Qwen3.5-4B token IDs.
I verified the CPU and Hugging Face exports byte for byte, including the
8,160 targets. The two SHA-256 digests in [the data](window-ppl.json)
cover concatenated little-endian signed 32-bit IDs in corpus order.
I added no template, BOS or EOS.

I reset attention and recurrent state before each window and fed IDs
0 through 255. Inputs 256 through 510 predict targets 257 through 511
under teacher forcing. Both ranges use zero-based, inclusive positions.
I used 128 and 127 real scoring rows. Only the independent CPU output
projection gets an extra zero row for the four-row W8 kernel. That row
never enters the model state or the reduction. Rocket handles the native
body projections. The attention path here recorded zero GQA submissions.
The archived BSP run used native FP16 GQA. The comparison covers whole
execution paths and cannot isolate a driver effect.

I calculated each perplexity as the exponential of the sum of all 32
window losses divided by 8,160. To reproduce the table from the sums, run

```sh
python3 service/check_window_ppl.py results/window-ppl.json
```

## Repeating the hardware check

I ran the guarded Rocket service on a ROCK 5B+ with the same model and
tuning cache in both runs. I set RK_VALIDATE_IDS=1, R05_W8_X4=1 and
RK_G1_PPL_DIR to a fresh absolute directory accessible only to the runner.
The normal service leaves the last variable unset. No HTTP field enables it.

1. Send the fixed G1 prompt with 512 IDs, greedy sampling, 129 outputs and
   cache_prompt=false. Verify all 129 IDs before continuing.
2. Write input.json in that directory with the original prompt ID array
   under prompt, the ordered window arrays under windows and a positive
   integer budget_ms. I reserved 48 seconds for the second generation and
   shutdown within the 420-second guard.
3. Repeat the same request. The worker scores a prefix of the supplied windows
   before generation, writes report.json and resets state. Check both ID
   sequences, the window count and the interrupt deltas. Resume at the first
   unscored window in a fresh run. Never include these request times in a
   generation benchmark.
