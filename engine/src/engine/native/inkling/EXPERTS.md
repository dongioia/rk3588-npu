# Inkling 2 Mini expert projections on RK3588

I used the [same checkpoint and CPU graph](README.md) to measure the
cost of expanding a small working set of experts. I kept the original
model mapped and left the production path unchanged.

## Sampling and error

I counted eight decisions per token for all 48 visits. At each of the
24 first visits to a physical layer I chose the most frequent expert
on tokens 1–64, breaking ties by lowest ID. I checked the same expert
on tokens 65–128. This is one contiguous prompt. A different prompt
may select different experts.

I measured gate/up and down separately against their GGML outputs.
For down I used the original hidden activation. The errors therefore
exclude propagation from gate/up. I decoded the GGUF rows with GGML,
applied the expert factor where present and used symmetric integer
codes with one FP32 scale per output channel. W4 uses −7 to 7, W8 and
A8 use −127 to 127. Each input vector has its own scale. I measured
the L2 norm of the difference divided by the L2 norm of the reference.
I required at least four held-out uses and at most 3% error in each
half before considering a matrix for further testing.

| Candidate | Eligible out of 48 | Median held-out error | Bytes with scales |
| --- | ---: | ---: | ---: |
| Original matrix payloads | | | 80,455,680 |
| W4 A8 | 0 | 13.65% | 95,993,856 |
| W8 A8 | 31 | 2.03% | 191,545,344 |

I observed 82 active experts per visit at the median. Even selecting
the best eight retrospectively at every visit covers only 40.64% of
the 49,152 assignments. The top 32 cover 80.36%. These figures use
the whole prompt and overestimate what a cache populated in advance
could capture. Holding every expanded W8 matrix would require about
22.83 GiB for these experts alone (128 times the sampled geometry).
I would keep the original GGUF and admit a converted expert only
after checking output quality, memory pressure and reuse.

## Replay

Among layers where both matrices passed, I chose layer 11 for its
highest total use across the prompt. That choice uses both halves,
so the replay is exploratory. The expert handled 53 and 56 tokens.
Gate/up error on the second half was 1.06%, down error was 2.94%.
I reset the graph, substituted only the selected W8 A8 gate/up vectors
on the first visit and kept the subsequent visits and down projection
on the original graph. The replay still computes the source projection
and overwrites selected rows. It tests error propagation only.

The highest logit stayed at the same index, but the maximum absolute
difference reached **0.499569** and the mean reached 0.135037 across
200,058 logits. This exceeds the 0.001 limit. I rejected the change
for inference. I checked the unmodified model against the CPU oracle
byte for byte. The screening errors reproduced across two runs. I
used the isolated run for conversion times, 1.068 s for W4 and 0.863 s
for W8 over 48 projections.

During development a packed W4 writer used the input index for a pair
of codes, overrunning its output. I discarded that run. The writer now
indexes by pair and checks signed packing on two rows before sampling.

## Reproduction

Run `bash verify_experts.sh MODEL INPUT REFERENCE_LOGITS NEW_DIRECTORY`
under the same guard as [the CPU checks](README.md). Use the 256-ID
file and the 128-token reference file `128_0_logits` from that test.
The script checks hashes, compares the unmodified logits byte for byte
and reports replay count, maximum and mean absolute logit differences
and top-1 agreement. Keep all generated files private. The binary
fixtures include model weights and activations.

[Measurements](expert_results.json) include per-projection conversion
time from the isolated run. This time covers GGUF decoding, applying
the scale and packing the weights. It excludes activation conversion,
device layout, transfer and execution.

I also checked [two isolated W8 projections on Rocket](ROCKET.md).
