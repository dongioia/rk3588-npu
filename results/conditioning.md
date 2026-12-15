# G1 repeats text already in the prompt

I found all 129 generated IDs at **zero-based offset 66** in the
512-token prompt. The model reproduced input tokens 66 through 194
in order. The server had drafting disabled. This observation describes
the output and does not imply that a copy algorithm ran.

I checked the 32 stored windows against the first 16,384 IDs in the
continuous tokenized corpus and verified both CPU and Hugging Face
window exports. The prompt equals window one. The first eight generated
tokens match the start of window two. At prediction nine the corpus
has ID 357. Rocket and the FP32 model both chose 1216.

The ninth prediction still has the correct history. The following
120 predictions use the generated continuation. I excluded those rows
from corpus scoring. The [two disagreements](g1-kl.md) at positions
26 and 32 are valid model comparisons on identical supplied histories.
Neither tells us which model predicted the original continuation better.

For the [conditioning check](conditioning.json) I used the original
token windows, G1 prompt and recorded candidate IDs with both logit
streams. The script checks the hashes of all inputs and the 8,160
target IDs in the original evaluation protocol. Scoring those targets
requires a separate teacher-forced run. Nine eligible predictions are
too few for a useful corpus perplexity estimate.

```sh
python3 service/check_conditioning.py "$WINDOWS" "$PROMPT" "$TARGETS" "$FP32/logits.f32le" "$TRACE/logits.f32le"
```

I also [replayed three lookup policies](lookup-replay.md) on G1, eight application prompts and 580 corpus windows.
