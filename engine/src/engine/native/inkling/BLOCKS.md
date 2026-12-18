# Preserving Inkling expert scales on RK3588

I repeated the [layer 11 experiment](EXPERTS.md) with the original
Unsloth UD-IQ3_XXS checkpoint. I changed both projections for one
expert during the first visit only. The first 64 tokens choose the
expert. It processes 53 rows from that half and 56 from the second
half. The down projection sees activations computed from the replaced
gate/up output.

The code uses an opt-in GGML operation. It computes the original matrix
as a control, measures error and writes the replacement before any
consumer runs. Only worker zero writes. I discarded the initial attempt
that allowed several workers to enter the callback. These checks do
not establish full-graph inference speed.

| Projection | Weight representation | Activation | Integer partial | Float reduction |
| --- | --- | --- | ---: | --- |
| Gate/up | IQ3_XXS signed grid | Q8_K | 32 terms | Odd and even group sums, then one product per 256 terms |
| Down | NVFP4 E2M1 with UE4M3 scales | Q8_0 | 16 terms | Four FP32 accumulator lanes, then pairwise reduction |

I kept the GGUF group factors, superblock factors, activation scales
and any external expert multiplier. I used the pinned GGML activation
encoders and matched the reduction order of its ARM kernels. There is
no new fit of the weights. The previous per-channel conversion changed
the largest logit by 0.499569 even when only gate/up was replaced.

## CPU checks

Each projection reproduced 251,136 values with zero maximum error.
For a negative control I zeroed the first group scale in a separate
calculation on one routed token. The largest changes were 0.257241
and 0.084385 respectively. The original scales were restored before
continuing. The two projections took 14.71 ms and 4.52 ms respectively
to unpack and prepare on the first run, excluding allocation, dot
products, aggregation and I/O.

I compared all 48 final layer states and 200,058 last-token logits
at each of three steps against the saved llama.cpp CPU trace for the
same GGUF. The prompt had 128 tokens followed by two forced tokens.
All 144 state tensors and 600,174 logits matched byte for byte, including
the three top choices. Only the prompt invokes the experimental path.
The later steps test the retained state. These checks cover one prompt
and one expert, with shared GGML codebooks and activation quantizers.

## Reproduction

Use the CPU environment and external guard in [README.md](README.md).
Run `bash verify_blocks.sh MODEL INPUT REFERENCE_DIRECTORY NEW_DIRECTORY`
using the same 256-ID input and the directory produced by the CPU
oracle in verify.sh. The test needs the pinned GGML source headers.
The output contains private model data and activations. Keep it local.
