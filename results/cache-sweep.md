# Rocket live-prefix reuse

I sent the same 135-token prompt to one resident Rocket server with
batching enabled. Reusing the first 128 tokens reduced median time to
first text from 2.163 s to 0.880 s. Each of the 24 successful reuses
saved 1,119 hardware jobs and returned the same output IDs, text, token
counts and finish reason as a fresh computation.

## What qualifies for reuse

Rocket keeps one live state. I primed it with the first 128 G1 tokens
and requested one output token. That token had been sampled but had
yet to enter the state. I then appended 6, 7, 8 or 16 input tokens to
the original prefix and set `cache_prompt` to true. A third request
repeated the extended input with caching disabled. The model remained
loaded. The table excludes the cost of the priming request. Priming
just to save work on a single request would also incur that cost.

I changed the last prefix token, repeated the exact prompt, shortened
it to 127 tokens and disabled caching on a valid extension. Each probe
reported zero cached tokens and matched its uncached control in both
output IDs and job count. The current backend needs at least one new
token and cannot rewind. A shared opening alone does not guarantee reuse.

## Measurements

I used Qwen3.5 4B W4A8 on the same ROCK 5B+ and [server](rocket-tail.md).
Each cell gives the median and range of three runs in seconds. Cold
means recomputing the prompt on a resident model. Batch controls
`rocket_batch_tail`. First measures time to first nonempty text. Total
includes the complete stream with a four-token output limit.

| Tail | Batch | Cold first | Reuse first | Cold total | Reuse total | Jobs saved |
|---:|:---:|---:|---:|---:|---:|---:|
| 6 | off | 2.129 (2.111–2.146) | 0.866 (0.854–0.867) | 2.571 (2.536–2.584) | 1.299 (1.299–1.299) | 1119 |
| 6 | on | 2.145 (2.140–2.146) | 0.869 (0.868–0.873) | 2.571 (2.562–2.573) | 1.304 (1.283–1.312) | 1119 |
| 7 | off | 2.272 (2.267–2.272) | 0.994 (0.985–1.016) | 2.697 (2.694–2.714) | 1.430 (1.411–1.460) | 1119 |
| 7 | on | 2.163 (2.153–2.164) | 0.880 (0.878–0.886) | 2.601 (2.577–2.603) | 1.309 (1.304–1.332) | 1119 |
| 8 | off | 2.429 (2.399–2.456) | 1.143 (1.142–1.150) | 2.856 (2.817–2.902) | 1.582 (1.577–1.600) | 1119 |
| 8 | on | 2.162 (2.155–2.166) | 0.891 (0.889–0.892) | 2.600 (2.600–2.602) | 1.323 (1.311–1.330) | 1119 |
| 16 | off | 3.580 (3.563–3.590) | 2.277 (2.244–2.318) | 4.010 (3.994–4.019) | 2.703 (2.664–2.750) | 1119 |
| 16 | on | 2.210 (2.207–2.219) | 0.933 (0.928–0.933) | 2.652 (2.641–2.659) | 1.362 (1.361–1.366) | 1119 |

The [seven-token crossover](tail-sweep.md) held with a reused prefix.
At six tokens the ranges overlap. At 7, 8 and 16 tokens batching won
all three repeats with identical generated IDs. These requests share
one source prompt. They do not measure a multi-user hit rate.

I counted 440,946 jobs and the same number of interrupts on CPU 7.
All 1,471 samples reported 1 GHz. Peak temperature reached 72.08 °C.
The [request records](cache-sweep.json) include IDs, text hashes,
timings, cache counts and jobs. Each numbered suffix records tail
length, repeat and batch flag.

To repeat the HTTP checks, use an isolated server with no intervening
requests and the same G1 fixture. Server validation logs and interrupt
counters supply the separate ID and hardware checks.

```sh
python3 service/cache_sweep.py --port "$PORT" --pid "$PID" --model "$MODEL" --prompt "$PROMPT"
```
