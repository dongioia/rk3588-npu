# Automatic short-tail selection

I added an optional policy to the Rocket server. For example, include
this field in a local completion request.

```json
{"rocket_batch_tail": "auto"}
```

The worker subtracts the number of input tokens it actually reused.
It processes complete 128-token blocks as before and uses the remainder
to select the final projection.

| Request value | Remainder that uses a padded projection |
|---|---|
| omitted, null or false | none |
| true | 2 to 127 |
| "auto" | 7 to 127 |

Zero remaining rows need no work. A single row always uses the decode
path. Only Rocket uses this policy. The [live-prefix rules](cache-sweep.md)
still govern reuse. I kept the threshold opt-in because it comes from
[measurements on a single board and model](tail-sweep.md).
Rust callers constructing a GenerationRequest directly should replace
the old boolean field with RocketTail::Off, RocketTail::On or
RocketTail::Auto. The HTTP boolean interface is unchanged.

For the regular HTTP workload set, add `--auto-tail` to
[resident_workloads.py](../service/resident_workloads.py).

## Repeating the checks

Use a dedicated server, the 512-token G1 prompt and the token windows
created by resident_workloads.py. The replay depends on the first
three generated IDs of the G1 prefix. Other models may produce different
IDs and therefore fail the cache check.

```sh
python3 service/auto_sweep.py --port "$PORT" --pid "$PID" --model "$MODEL" --prompt "$PROMPT" --inputs "$INPUTS"
```

The client checks the cache counters, text, completion length and
finish reason. The board test also checks the generated IDs, job counts,
interrupts and rejection of the invalid uppercase value `"AUTO"`.

## Board results

I sent 40 valid requests through one resident Qwen3.5 4B W4A8 server
on a ROCK 5B+. Automatic selection matched the manual policy on all
ten input lengths, including the 127/128/129 boundary. I compared
generated IDs, finish reason, text and hardware jobs. All eight
resident workloads matched the earlier forced-batch run. Both G1
checks produced the 129 expected IDs and 70,527 jobs each.

I then primed the model with 128 tokens and requested four output
tokens. The worker consumed three of them and left the fourth pending.
I reused exactly 131 tokens and appended six or seven more.
The 137-token case distinguishes a decision based on remaining work
from one based on the total input length.

| Input | Reused | Remaining | Auto jobs | Manual jobs |
|---:|---:|---:|---:|---:|
| 137 | 131 | 6 | 4,644 | 4,644 |
| 138 | 131 | 7 | 2,670 | 2,670 |

Both extensions produced the same IDs and text after clearing the
cache. I counted 282,309 jobs and 282,309 interrupts on CPU 7. All
1,178 samples reported 1 GHz. Peak temperature was 71.15 °C. These
are [selection checks](auto-tail.json). For timing comparisons see
the [paired cache runs](cache-sweep.md).
