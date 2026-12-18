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

## Rocket partial sums

I expanded signed codebook values into INT8 operands without fitting a
new scale. Each output needs 72 independent integer partials. The
provider requires K to be a multiple of 32. For NVFP4 I compared
zero-padding each 16-element group with sharing a 32-element input
between two groups. Each half uses separate output columns with zero
weights in the opposite half. The two results retain independent scales.
This halves the number of calls while keeping the same number of
integer outputs. All runs used 109 active rows padded to 112.

I compared the returned integer arrays to a four-A76 SDOT check on
each run, checked the padded rows and compared the two NVFP4 layouts.
I used one warm-up and five timed repetitions. Calls include device
submission and readback. The wider timing also includes buffer fill,
padding checks and reordering. Both exclude one-time layout and packing,
floating-point reductions, disk output and the full model. The CPU
control computes separate INT32 arrays. It is not the fused GGML kernel.


| Layout | CPU SDOT ms | Rocket calls ms | Rocket total ms | Init and pack ms | Resident bytes | IRQ over six runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gate | 23.721 | 39.411 | 47.936 | 16.609 | 12,386,304 | 1296 |
| down | 22.828 | 39.749 | 48.138 | 16.907 | 12,386,304 | 1296 |
| paired | 45.749 | 118.690 | 143.135 | 12.604 | 8,847,360 | 648 |

All 18,081,792 partials per matrix matched in each repetition. Both
down layouts produced identical files. After the board returned to the
default kernel, I replayed the device files through the graph and again
matched all 144 state tensors and 600,174 logits byte for byte.
I verified 144,294 interrupts including 141,054 from the
separate service checks, 863 samples at 1 GHz, a peak of
69.307 °C and restoration to 200 MHz.

The two ordinary layouts were slower than the CPU control even before
reordering. With paired groups the CPU timings also rose markedly.
I ran all paired trials last, so this experiment cannot distinguish
layout cost from time-dependent contention. I would interleave the
layouts, move all file writes beyond the timing series, and record
CPU frequency, memory traffic and thermals per call before tuning.

[Individual measurements](block_results.json) include setup and the
first warm-up separately. In each timing triple the columns are CPU
SDOT, provider calls, and total time including the provider calls,
in milliseconds. The isolated T5.7 single-scale numbers apply to a
different computation and cannot predict the throughput of this one.

### Opportunities to improve

1. Reduce partials as they become available. One materialized array is
   72 × 109 × 2,304 × 4 bytes, or 68.98 MiB. Keep two odd/even sums per
   IQ3 superblock and four lanes for NVFP4. Recheck rounding before
   replacing the reference order.
2. Keep packed weights for frequently reused experts only. Include the
   12–17 ms preparation cost, routing counts and available RAM when
   deciding whether to reuse a matrix.
3. Compare against the original fused GGML operation, including batch-one
   decode. Keep the CPU path until an interleaved full-graph test shows
   a gain without logit drift. Extend coverage to other visits, formats,
   prompts and boards.

### Reproducing the hardware check

Use the prefixed W8 provider and ledger described in [ROCKET.md](ROCKET.md).

```bash
g++ -O3 -std=c++17 -mcpu=cortex-a76 -fopenmp rocket_blocks.cpp \
    "$OUT/w8-ledger.o" "$OUT/libw8-provider.a" \
    -Wl,--wrap=g1w8_rocket_submit_tasks_pre -o block-probe
```

Generate gate.bin and down.bin with verify_blocks.sh first. In a new
private directory run the following only under a qualified Rocket
monitor. Pin the model, binary and inputs. Keep all intermediate files
private. To test the layout on CPU alone, replace rocket with cpu and
paired with cpu-paired in the mode argument.

```bash
taskset -c 4-7 ./block-probe rocket "$FIXTURES/gate.bin" gate.i32
taskset -c 4-7 ./block-probe rocket "$FIXTURES/down.bin" down.i32
taskset -c 4-7 ./block-probe paired "$FIXTURES/down.bin" paired.i32
```

Pass the output directory as a fifth argument to verify_blocks.sh for
a second graph run. The test verifies both down layouts, checks every
partial against a CPU dot product, uses the loaded device values in
the reductions and compares the resulting states and logits. This is
offline replay, with no live device calls in the inference loop.
