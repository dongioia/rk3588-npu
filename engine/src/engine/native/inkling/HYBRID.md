# Routed gate experiment on RK3588

I tested the [progressive ARM reduction](STREAM.md) inside the Inkling
graph using the same Unsloth checkpoint and CPU oracle. The production
build stays unchanged. This experiment runs on CPU only. It measures
how much time is available to a future CPU/NPU split.

For each eligible IQ3_XXS gate/up operation at 128 tokens I count
the selected IDs and take the most frequent expert above or at the
threshold. I mask its slots with -1 in a copy used only by the pinned
GGML CPU matmul, which skips those slots. The original IDs still
determine probabilities and down projection. The GGML workers decode
and pack disjoint column ranges, compute SDOT and scatter the scaled
output before the activation. I keep one packed expert per repeated
physical layer (6 through 17), keyed by weight address. At most 12
payloads occupy 72,658,944 bytes, excluding scratch and allocator
overhead. This single-session tool owns its scratch for the process
lifetime. Decode and all other formats use GGML.

## Results

I timed forward calls with the same state trace enabled in both paths.
Each process starts with an empty packing cache. File cache state was
uncontrolled. These are arithmetic means of two runs per row.
[Individual times](hybrid_results.json) include two single-token steps
and cumulative MoE times. The initial no-cache build is a separate pilot.

| Build | Minimum rows | Prompt ms | Cache hits |
| --- | ---: | ---: | ---: |
| Pilot GGML | 0 | 24255.10 | 0 |
| Pilot ARM | 40 | 24226.51 | 0 |
| Final GGML | 0 | 24274.34 | 0 |
| Final ARM | 40 | 24171.03 | 10 |
| Final ARM | 16 | 24169.40 | 10 |

Both thresholds chose the same 2,824 rows across 29 calls, with eight
cache slots (48,439,296 bytes). The mean prompt time fell by 0.43%.
Two runs on one input cannot establish a repeatable advantage or a
best threshold. I left the default unchanged. The next comparison
should include multiple experts per operation and different prompts,
with separate timing for packing, submission, waiting and reduction.

An initial build failed on a missing local constant. A later pilot
hit a vector assertion when workers entered the routing callback
together. I restricted mask creation to worker zero. I excluded both
attempts. All ten completed runs matched the oracle byte for byte
across 144 layer outputs and three logit vectors per run. I also
rechecked both standalone projection outputs after splitting the packer.

## Reproduction

Use the [same pinned GGML](README.md) with its CPU -1 sentinel semantics.
Under the board guard set INKLING_GGML as in verify_stream.sh and run
`bash verify_hybrid.sh MODEL TOKENS ORACLE NEW_DIRECTORY`. The six runs
use thresholds 0, 40, 40, 0, 16, 16 in that order. Zero disables routing.
Use a fresh directory for each invocation.
