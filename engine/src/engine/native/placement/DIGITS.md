# Inkling gate/up on Rocket with hardware chains

I kept this projection on A76. At three submissions per projection,
chaining cut the median by 12.88% over L and won 10 of 12 pairs.
The chained path still took 41.56% longer than A76. S used the
least CPU time. Reducing the number of submissions alone (S to L)
made the median worse on this run.

I ran on one ROCK 5B+ with the patched 7.4.0-rc4 kernel, three
Rocket cores at 1 GHz and cores 4–7 at 2.4 GHz. Mali was idle
during inference. I reversed the order each round. I excluded
the first round, then took medians over 12 rounds. CPU time sums
process CPU time across threads for the same projection. It excludes
kernel work outside the process. The range is the minimum and maximum.
Weights were resident. This measures a prefill projection, without
a full prompt, decode or HTTP request.

| Mode | Work | Submits | Tasks | IRQs | Median ms | Range ms | CPU ms | CPU range ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 0 | 0 | 5.059 | 5.040–5.983 | 19.898 | 17.363–23.455 |
| S | Three blocks per call | 9 | 54 | 54 | 7.556 | 6.738–7.984 | 10.589 | 10.033–12.311 |
| L | Nine blocks per call | 3 | 54 | 54 | 8.219 | 7.154–8.693 | 13.994 | 13.683–15.002 |
| C | Nine blocks, PC chain | 3 | 54 | 3 | 7.161 | 7.064–7.803 | 14.086 | 13.877–15.521 |

I checked all 52 outputs byte for byte against the same stock
GGML fixture. [Run data](digit_runs.txt) list round, mode, wall
milliseconds and CPU milliseconds. I counted 198 submissions and
2,160 tasks including warm-up and the rejected result. IRQ counts
per row follow from the command layout. I checked the aggregate
against 1,446 physical interrupts on CPU 7. I checked the return
to S104-P.

## What the chain does

I used the [K256 fixture](ACCUMULATE.md) for expert 44. It has 109
valid rows padded to 112, K=2304 and 2304 output columns. Each
Rocket worker handles 768 columns. I saw interleaved convolution
and DPU commands in model tables for Gemma. Those tables gave me
a scheduling idea. They do not establish the arithmetic of the
vendor runtime. I used the open [INT32 EW addition](../../../kernels/src/rk_npu_i8_dpu_chain.cpp)
and [register generator](../../../kernels/src/rk_npu_moe_regs.h).

I kept each block's two signed digits and all nine scales. For
each K256 block I issue two matrix products and four elementwise
doublings of the high digit, then add the low digit. Even with
absolute inputs of 128 and a digit bound of 60, the doubled term
is at most 256 × 128 × 60 × 16 = 31,457,280. The low term adds
at most 491,520. Both fit in INT32. The CPU still converts each
block once and applies the scales in the same FP32 order. This
does not justify merging [Bonsai lanes](../bonsai/BOUNDARY.md).

### Why I disabled mixed chains

I verified the encoded length of each successor. Each mixed
chain has 63 commands. On two separate boots, I retained all
planes on the first pass. I checked every INT32 output of the
135 DPU additions against an INT64 reference computed from the
27 pairs of products, including padding. The final FP32 output
matched GGML in both passes.

After the CPU, S, L and C warm-ups, the second mixed submission
timed out on all three cores in both runs. First I alternated
scratch slots, then I gave every operation its own destination.
Neither passed. I observed waits above 500 ms. A signalled fence
alone did not establish that the device had written the output.
I excluded both runs from timing. I cannot tell which command
stalled or why. I reject waits of 450 ms or longer before
reading results and keep mixed chains out of the live benchmark.

Across three workers one plane is 112 × 2304 × 4 bytes.
For the mixed design, reading only the nine final planes would
halve the CPU input from 17.72 to 8.86 MiB. The two products
and five additions per block write a total of 62.02 MiB.
These are logical payloads. I did not measure DRAM traffic.
The audit reads all the intermediate results. The timed S, L
and C paths still return both digits to the CPU.

## Reproduction

I used the [same build inputs and GGML reference](ACCUMULATE.md).
Run the CPU check in a new directory under the board guard.

    INK_DIGIT_CHAIN=1 bash build_accumulate.sh INPUTS NEW_OUTPUT

The check generates the command chain with synthetic addresses
and emulates the reduction on A76. The protected convolution-only run uses
the same binary in rocket mode with the same fixtures. I keep
weights, input tensors and device access outside the repository.
I reject a completed chain result after the timed rounds. I check
the A76 recomputation and the next CPU call against GGML. An
unexpected fallback invalidates the run.
