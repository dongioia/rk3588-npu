# Two positions account for 82.61% of G1 divergence

I decomposed the [live G1 comparison](live-logits.md) by prediction.
I computed KL from the FP32 distribution to Rocket in nats with the
same input history at each step. The two positions where the models
picked different tokens account for **82.61% of summed KL**.

| Position | FP32 ID | Rocket ID | FP32 probability of FP32 choice | Rocket probability of FP32 choice | KL |
|---:|---:|---:|---:|---:|---:|
| 26 | 4383 | 15 | 0.7344 | 4.88 × 10⁻¹¹ | 20.2233 |
| 32 | 6163 | 15 | 0.4790 | 3.91 × 10⁻⁶ | 12.3166 |
| 100 | 68588 | 68588 | 0.6557 | 0.9993 | 3.5556 |

The mean across all 129 positions was 0.30534. On the 127 matching
choices alone it was 0.05393. Position 100 is a useful control because
the top token stayed the same while its probability changed sharply.
The [numeric results](g1-kl.json) include the ten largest contributions.

## Checking the backend

I checked the provenance of the archived R05 run. An ARM64 CPU fixture
ran in a container without accelerator devices, with the test adapter
enabled and drafting disabled. I verified the 13 pinned model files
against the board manifest, the prompt hash and all 129 output IDs.
The CPU fixture, the archived board run and the live Rocket server
produced identical FP32 logit files. All three SHA-256 digests were
`514d7927e708723d3f2bb0e260cc98eb6016a76dec782c5304f5109cc1d2f031`.

That agreement makes a Rocket-specific discrepancy unlikely for this
trace. The fixture shares model code and converted weights with the
board. It cannot separate conversion effects from implementation
choices shared by both paths. The original source manifest identifies
Qwen3.5 4B on ModelScope. Its two shard sizes agree with the FP32
reference files from Hugging Face, but sizes alone cannot establish
identical content.

To reproduce the attribution with aligned logits, use the same inputs
as the [G1 comparison](g1-reference.md). The script checks the candidate's
top token against the recorded continuation at every position.

```sh
python3 service/localize_kl.py "$FP32/logits.f32le" "$TRACE/logits.f32le" "$TARGETS"
```
