# When to batch a short Rocket tail

**Seven remaining tokens** is the first length where batching won
all three pairs on both latency measures. I saw the same crossover
after a complete block. At 16 tokens batching cut median time to
first text from 2.307 s to 0.940 s. The server still defaults to A.
This is a candidate cutoff for this board and model with caching off.

I compared the default single-token path (A) with
`"rocket_batch_tail": true` (B) on a ROCK 5B+ running Qwen3.5 4B W4A8.
I reused the [partial-block server](rocket-tail.md) and its weights.
The server stayed resident throughout. Each input is a prefix of the
same 512-token G1 fixture. Lengths 134, 135 and 136 repeat the decision
after one complete block of 128. Each length has three timing repeats on the same
input. The experiment uses one source prompt.

I disabled prompt caching and used greedy decoding with seed 42 and
a four-token output limit. Each round visits the lengths in table order.
I reversed A and B at each successive length and reversed the starting
order in round two. A 512-token request with 129 generated tokens
bookends the run on each path.

## Results

Times in seconds are medians (minimum–maximum). First measures time
to first nonempty text. Total includes the complete HTTP stream.
B wins counts pairs where B was faster on both measures. Same IDs
counts pairs with identical generated token sequences.

| Tokens | A first | B first | A total | B total | B wins | Same IDs |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.289 (0.287–0.300) | 0.859 (0.845–0.865) | 0.709 (0.704–0.733) | 1.293 (1.286–1.303) | 0 | 3 |
| 4 | 0.587 (0.576–0.589) | 0.869 (0.865–0.870) | 1.009 (1.008–1.026) | 1.300 (1.289–1.304) | 0 | 3 |
| 5 | 0.727 (0.710–0.730) | 0.873 (0.873–0.878) | 1.164 (1.152–1.168) | 1.305 (1.296–1.319) | 0 | 3 |
| 6 | 0.850 (0.849–0.885) | 0.887 (0.884–0.892) | 1.287 (1.277–1.301) | 1.318 (1.316–1.336) | 0 | 3 |
| 7 | 1.019 (0.990–1.030) | 0.891 (0.890–0.893) | 1.443 (1.427–1.451) | 1.321 (1.319–1.332) | 3 | 3 |
| 8 | 1.182 (1.175–1.186) | 0.901 (0.899–0.904) | 1.618 (1.612–1.638) | 1.339 (1.338–1.343) | 3 | 3 |
| 16 | 2.307 (2.294–2.363) | 0.940 (0.937–0.941) | 2.759 (2.729–2.793) | 1.379 (1.369–1.396) | 3 | 3 |
| 134 | 2.146 (2.145–2.155) | 2.159 (2.158–2.170) | 2.595 (2.566–2.605) | 2.603 (2.583–2.605) | 0 | 3 |
| 135 | 2.298 (2.298–2.317) | 2.181 (2.173–2.185) | 2.747 (2.737–2.766) | 2.613 (2.601–2.634) | 3 | 3 |
| 136 | 2.448 (2.434–2.463) | 2.182 (2.175–2.187) | 2.867 (2.861–2.901) | 2.613 (2.603–2.627) | 3 | 3 |

All 30 pairs matched on output IDs, text, usage and finish reason.
Both full requests matched all 129 G1 IDs. The server retained 553
plans and 13 qualified projections. I counted 394,548 jobs and the
same number of interrupts on CPU 7. All 1,302 samples reported 1 GHz.
Peak temperature reached 70.23 °C.

The [request records](tail-sweep.json) give the input length, repeat and
path (0 for A, 1 for B) in each label. To repeat the request schedule
against a supervised local server, run the following from the repository
root with the same G1 fixture, server PID, model ID and port.

```sh
python3 service/tail_sweep.py --port "$PORT" --pid "$PID" --model "$MODEL" --prompt "$PROMPT"
```

The client measures HTTP responses. The server validation log and
hardware counters are separate sources for generated IDs and jobs.

## Numerical checks

For aligned FP32 little-endian exports I added a [streaming scorer](../service/score_logits.py).
It evaluates log-softmax in binary64, then reports mean KL from the
reference to the candidate in nats, top-1 agreement, mean negative
log likelihood and perplexity. A null perplexity indicates overflow.
The files must use the same tokenizer, vocabulary order, input IDs and
target positions. Verify those conditions independently. The scorer
checks shape, finite values and target range. It cannot infer alignment
from flat arrays.

```sh
python3 service/score_logits.py reference.f32le candidate.f32le targets.json --vocab 248320
```

Each row predicts one ID in the JSON array. Use teacher forcing on
held-out text for corpus perplexity. I checked the reader against two
identical archived G1 dumps. All 129 row maxima matched the recorded
IDs. I also tested a nonzero KL with analytically known probabilities.
These checks validate the scorer only. The HTTP run supplied IDs and
text. An independent high-precision model comparison remains open.
