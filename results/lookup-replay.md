# How much does prompt lookup depend on repetition?

I kept speculative prompt lookup off in the service. I could replay
the old G1 result exactly, but the [input contains the entire answer](conditioning.md).
Only two of 17 proposed IDs matched the recorded continuations across
the eight application prompts.

I replayed the old policy and two alternatives against fixed token
sequences. These are counts, not measured speedups. The [full results](lookup-replay.json)
include the first 32 corpus windows and the remaining 548 separately.

| Sequence | Policy | Rounds | Proposed | Matched | Estimated physical rows |
|---|---|---:|---:|---:|---:|
| G1 | Off | 128 | 0 | 0 | 128 |
| G1 | R05 | 38 | 111 | 90 | 149 |
| G1 | Strict | 32 | 96 | 96 | 128 |
| Eight application prompts | Off | 36 | 0 | 0 | 36 |
| Eight application prompts | R05 | 34 | 17 | 2 | 54 |
| Eight application prompts | Strict | 36 | 0 | 0 | 36 |
| Remaining 548 windows | Off | 139,192 | 0 | 0 | 139,192 |
| Remaining 548 windows | R05 | 119,519 | 200,838 | 19,673 | 320,697 |
| Remaining 548 windows | Long | 133,279 | 26,977 | 5,913 | 160,295 |
| Remaining 548 windows | Strict | 138,823 | 914 | 369 | 139,739 |

R05 searches for the earliest occurrence of the last two IDs and
falls back to one ID. Long tries suffixes from 16 down to 3 IDs.
Strict stops at 8. All three propose at most three known tokens and
stop before EOS. I checked the R05 replay against all 38 recorded
rounds, including each draft length, accepted count and output count.

Each replay starts after the first output. One round commits the
matching proposals and one verified token. I estimated physical rows
by rounding the anchor plus draft length up to 1, 2 or 4 rows.
Strict avoided 369 rounds on the remaining windows at the cost of 547
extra rows. Kernel costs differ across shapes, so these counts alone
cannot settle the latency tradeoff.

## Reproduction

I used the [recorded application outputs](auto-tail.json) and their
original token windows. For the corpus control I split 297,193 tokens
into 580 complete 512-token windows, seeded each replay with the first
257 tokens and used the following 255 as fixed output. I chose the
suffix rules on the first 32 windows before running the remaining 548.
Corpus matches describe text repetition. They do not measure acceptance
during free generation.

```sh
python3 service/replay_lookup.py "$WINDOWS" "$TARGETS" --corpus "$TOKENIZED_CORPUS"
```

The first argument holds the 32 original windows, the second the G1
output IDs, and the final JSON file contains the continuous sequence
under `tokens`. To repeat the application check, pass the eight input
and output ID pairs to `summary` in the same module.
