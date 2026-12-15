# G1 against a separate FP32 implementation

I found **127 matching top choices in 129 positions**. At positions
26 and 32 the official Qwen3.5 4B model chose a different token from
the Rocket server. I kept the original Rocket continuation at every
step so that one mismatch could not change the following input.
The two services would see different contexts after the first mismatch
in free generation.

| Output position | FP32 choice | Rocket choice | Rank of Rocket choice in FP32 | FP32 logit gap |
|---:|---:|---:|---:|---:|
| 26 | 4383 | 15 | 3 | 1.878 |
| 32 | 6163 | 15 | 3 | 2.943 |

## What I compared

- I took the 512 G1 input IDs and the 129 expected output IDs. Both
  full requests in the [cache run](cache-sweep.md) emitted those IDs.
- I ran the [official checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B)
  on an x86 CPU in FP32 with Transformers 5.15.1, PyTorch 2.15.0,
  eager attention and no KV cache. I passed the prompt and the first
  128 output IDs in one forward pass and kept the last 129 prediction
  rows. I recorded 33 hidden-state arrays for later diagnosis.
- For a distribution comparison I used an archived R05 W4A8 dump.
  Its prompt and all row maxima matched the G1 trace. Mean KL from
  FP32 to that archive was 0.30534 nats per position. I later [captured the live server logits](live-logits.md)
  and confirmed the same result directly.

I used the second machine for numerical checks only. The timing results
come from the board. The two models differ in precision, weight
processing and execution path. These data cannot isolate a hardware
fault or attribute the differences to batching. Scoring a model's own
choices also cannot establish corpus perplexity.

## Reproduction

The four files in [components.yaml](../components.yaml) under
`quality_reference` identify the local checkpoint. The [numeric report](g1-reference.json)
includes input and output hashes and the order of the two logit files.
SHA-256 values refer to the exact JSON bytes. Use the same ID order
even if the JSON serialization differs. The prompt is a one-element
array containing the input sequence. The targets are a flat ID array.

```sh
python3 service/export_g1_reference.py "$MODEL_DIR" "$PROMPT" "$TARGETS" "$NEW_OUTPUT"
python3 service/score_logits.py "$NEW_OUTPUT/logits.f32le" "$CANDIDATE" "$TARGETS" --vocab 248320
```

The exporter works offline and needs a local checkpoint. I verified
the row offset separately on a small two-layer model by comparing
three predictions with separate prefix evaluations.
