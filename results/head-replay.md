# Checking the output projection on CPU

I replayed all 248,320 vocabulary scores for each of six positions on
the ROCK 5B+ CPU. The CPU chose the same top token as the server in all
six cases, including both disagreements with the FP32 model.

| Output position | Server ID | CPU with floating activations | CPU with A8 | Floating top-two margin |
|---:|---:|---:|---:|---:|
| 24 | 17 | 17 | 17 | 6.367 |
| 25 | 15 | 15 | 15 | 3.659 |
| 26 | 15 | 15 | 15 | 10.370 |
| 30 | 220 | 220 | 220 | 6.637 |
| 31 | 17 | 17 | 17 | 0.447 |
| 32 | 15 | 15 | 15 | 4.484 |

Across 1,489,920 logits the largest absolute difference from the
server was 0.10180 with floating activations and 0.000021 with A8
(rounded up). The [six records](head-replay.json) give the errors
and margins before rounding.

Removing activation rounding at this last step left both decisions
unchanged. The replay still uses the converted W8 weights and the
server's final hidden state. It cannot rule out weight conversion or
earlier layers as causes of the difference from FP32.

## Method

I read the six pre-normalization vectors from the live server trace.
I applied RMSNorm in binary64 with epsilon 0.000001 and the checkpoint's
BF16 final norm weights (zero-centered gain). I unpacked all 248,320
rows of the W8 output matrix and applied the per-row scales. I scored
every vocabulary entry twice on CPU. One pass retained floating-point
activations. The second rounded each activation vector to a symmetric
8-bit grid before the dot product. This second path approximates the
activation quantizer. It does not duplicate the accelerator's arithmetic.

I used the existing model files on the board after it had returned to
the regular kernel. The replay needs NumPy and an intact trace from
the [G1 capture](live-logits.md).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 service/replay_head.py "$MODEL" "$TRACE"
```
