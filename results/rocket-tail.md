# Short prompts on Rocket

On 15 December 2026 I compared two ways to process the last partial
block on a ROCK 5B+ at 1 GHz. For a 127-token input the time to first
nonempty text fell from 18.27 s to 1.54 s. The two paths took about
the same time at 128 and 129 tokens.

A is the default. It runs each remaining token separately. B sets
`"rocket_batch_tail": true` in the HTTP request. With 2 to 127 tokens
left, it fills unused rows of the W4 input matrix with zeros, runs the
128-row projection and discards the extra output rows. Only real tokens
enter attention, recurrent state and the KV cache. Complete blocks and
single remaining tokens follow the same path in A and B.

## Resident requests

I used one server process, disabled prompt caching and sent the same
input IDs to both paths. I used temperature 0 and seed 42. The first
three numeric cases use prefixes of the G1 fixture and an eight-token
output limit. The other cases use the [resident prompts](resident-http.md)
and a 32-token limit. Times include local HTTP streaming. I report
the median of three pairs for shell (AB, BA, AB) and one pair per
other input. A single pair gives no estimate of run-to-run variation.


| Input | Tokens | First A (s) | First B (s) | Total A (s) | Total B (s) |
|---|---:|---:|---:|---:|---:|
| shell | 30 | 4.263 | 1.006 | 4.417 | 1.147 |
| 127 | 127 | 18.270 | 1.542 | 19.295 | 2.547 |
| 128 | 128 | 1.321 | 1.316 | 2.326 | 2.329 |
| 129 | 129 | 1.439 | 1.436 | 2.449 | 2.473 |
| italiano | 29 | 4.119 | 0.998 | 5.132 | 2.017 |
| codice | 34 | 4.866 | 1.024 | 5.562 | 1.726 |
| revisione | 30 | 4.286 | 1.006 | 4.716 | 1.451 |
| sintesi | 34 | 4.878 | 1.023 | 5.872 | 2.021 |
| json | 28 | 4.015 | 0.986 | 6.210 | 3.163 |
| dialogo | 47 | 6.717 | 1.096 | 7.144 | 1.544 |
| lungo | 1229 | 25.795 | 15.791 | 26.243 | 16.238 |

All 13 pairs produced identical output IDs, text, token counts and
finish reasons. Both G1 requests matched the 129 expected IDs. These
checks cover greedy decoding on the tested inputs. They leave logit
differences, very small tails and cache reuse open.

The new path finished six of seven short tasks faster than the earlier
[CPU measurements](resident-http.json). JSON took 3.16 s against 2.78 s
on CPU. Those measurements used a different model format in a separate
session. I keep B opt-in pending a wider numerical check and a sweep
of lengths where a full matrix could cost more than a few single steps.

## Checks and limits

I counted 504,132 native jobs and the same number of interrupts on
CPU 7 across three NPU cores. All 1,384 samples reported 1 GHz. Peak
temperature was 72.1 °C. The server kept 553 plans and 13 qualified
projections throughout. The [request log](rocket-tail.json) includes
output IDs, text hashes, job counts and timings. In each label the last
digit selects A (0) or B (1). The middle number identifies the repeat.

To reproduce the order, add `--compare-tails` to the [resident client](../service/resident_workloads.py)
with the same tokenized inputs, G1 fixture and Rocket server. The first
and last requests use 512 input tokens and 129 generated tokens. Keep
the model loaded and leave the prompt cache off.
