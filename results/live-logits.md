# G1 logits from the resident Rocket server

I captured all 32,033,280 scores from the current server and compared
them with the [independent FP32 reference](g1-reference.md). The live
logits matched the archived R05 file byte for byte. Mean KL from FP32
to Rocket was **0.30534 nats per position** on this particular trace.
The top choice agreed at 127 of 129 positions. At positions 26 and 32
Rocket chose ID 15, while FP32 chose 4383 and 6163 respectively.

The two requests emitted identical IDs. I counted 70,527 native jobs
per request and 141,054 interrupts on CPU 7 in total. The server kept
553 plans and 13 qualified projections. All 900 samples reported
1 GHz and the highest temperature was 69.31 °C.

## Where the states differ

I compared the similarity of positions 26 and 32 within each model.
At the embedding their cosines both rounded to 0.7394. After block 6
I measured 0.9074 in FP32 and 0.7921 on Rocket. After block 27 the
values were 0.8982 and 0.2978. The two paths therefore differed before
the output projection. These measurements do not separate the effects
of checkpoint conversion, precision and execution. The
[per-block results](live-logits.json) include both the focused pair
and statistics across all 15 pairs.

## How I captured the data

I ran two complete greedy G1 requests on the ROCK 5B+ with the same
weights, input and 129-token limit as the [FP32 comparison](g1-reference.md).
I traced the first request only. The second checked that collecting
the trace left subsequent generation intact. I excluded this run from
timing comparisons because writing the trace adds work.

To reproduce the capture, use an isolated validation server. Before
startup, set `RK_VALIDATE_IDS=1` and point `RK_G1_TRACE` at a new private
directory containing `prompt.json` (one array of 512 IDs inside an array).
Disable prompt caching and speculation. Supply the same 512 IDs as the
first request and limit generation to 129 tokens. The worker checks
the fixture before opening the two output files. It refuses to overwrite
existing files. Keep them private and discard incomplete traces.

- `logits.f32le` contains 129 rows of 248,320 little-endian floats before
  sampling. Compare the output IDs against the teacher-forced sequence
  before using any later row.
- `hidden.f32le` contains output positions 24–26 and 30–32. Each record
  starts with two little-endian unsigned 32-bit integers (consumed
  tokens and block number), followed by 2,560 FP32 values. Block zero
  is the embedding. Blocks 1 through 32 are residuals after each block.
  Output position 26 uses 537 consumed tokens.

```sh
python3 service/score_logits.py "$FP32/logits.f32le" "$TRACE/logits.f32le" "$TARGETS" --vocab 248320
python3 service/compare_hidden.py "$FP32/states.f32le" "$TRACE/hidden.f32le"
```

For each block I computed all 15 pairwise cosines among the six
positions within each model, then compared those cosines across models.
Orthogonal changes of coordinates preserve the cosines. Quantization,
scaling and other transformations can change them. This diagnostic
cannot identify a faulty block by itself. I excluded block 32 from
this comparison because the FP32 export ends after normalization and
the Rocket export ends before it.

I also [replayed the output projection on CPU](head-replay.md) for all six positions.

I [traced 82.61% of the divergence](g1-kl.md) to two predictions and checked the CPU fixture.
