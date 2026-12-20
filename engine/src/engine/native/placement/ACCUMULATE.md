# Inkling gate/up with K256 accumulation

On the ROCK 5B+ I reduced the median for one projection from 26.18 ms
to 7.66 ms. That is a 3.42× speedup over the [K32 path](BUNDLED.md)
on the same boot. All three K256 variants beat K32 in all 12 timed
rounds. Packed A76 won every round against all Rocket variants.
I kept the new path experimental.

At the same 27 submissions per projection, D reduced the median to
8.39 ms. Putting all nine blocks in one provider call brought it to
7.66 ms. That last variant won only seven of its twelve comparisons
with the three-block variant. I would keep both available for testing.

## Measurements

I used the T5.31 reference for expert 44, 109 valid rows out of 112
and 2,304 columns. I reversed the order each round and excluded the
first round from timing. All 65 calls passed the bytewise check
against the same GGML fixture, including warm-up. L saved 70.75%
by ratio of medians. Its median paired reduction was 70.00%.

The ledger counted 858 submissions and 4,914 tasks over 52 Rocket
calls. The interrupt delta matched. Four joint samples showed 2.4 GHz
on both A76 clusters and 1 GHz on Rocket and Mali. The guard checked
CPU affinity and CPU and GPU clocks seven times. The inference workers
used CPUs 4–7. Mali ran no inference. These samples cannot establish
continuous clock residency or device utilisation.

Across 856 service samples, including qualification, Rocket read
1 GHz and the highest recorded temperature was 66.54 °C. I verified
the return to the regular kernel after the experiment.

| Mode | Work | Submissions | Tasks | Min ms | Median ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 0 | 5.043 | 5.066 | 5.523 |
| B | T5.31, K32 | 27 | 216 | 21.262 | 26.182 | 27.494 |
| D | K256, one block per call | 27 | 54 | 6.292 | 8.389 | 9.156 |
| S | K256, three blocks per call | 9 | 54 | 6.472 | 7.876 | 8.651 |
| L | K256, nine blocks per call | 3 | 54 | 6.738 | 7.658 | 8.271 |

## What the NPU accumulates

I found 357 INT8 sequences with K256 and no separate DPU command in
a local trace of a small vendor model. Other traces used different
widths. That gave me a shape to test. I used the existing Rocket
command generator and wrote the weight conversion for Inkling.
I did not replay vendor commands or assume the vendor used this format.

The [previous implementation](BUNDLED.md) returned eight separate
K32 integer dot products per block. Each group has a different scale,
so adding those integers directly would give the wrong answer.

For this IQ3_XXS projection the decoded weight code v is even and
has magnitude at most 62. The group multiplier is an odd integer
from 1 through 31 divided by two. I form the integer z = (v / 2) × odd
and store its signed remainder and quotient on division by 16.
The two components fit in signed bytes. The packer checks the bounds
and reconstructs each original scaled code before using it.

I duplicate the same Q8_K input for both components. The NPU accumulates
each component across all 256 input channels and writes two INT32
values. A76 combines them as low + 16 × high, converts to float and
applies the original block and expert scales. The per-block floating
point accumulation stays in its original order.

### Why the change can be exact

Each of the two original FMA chains covers four groups, or 128 terms.
The absolute sum on either chain is bounded by
128 × 128 × 31 × 31 = 15,745,024, below 2²⁴.
The intermediate integers are exactly representable in FP32.
The original final addition of the two chains and the new conversion
of their exact integer sum therefore round the same value. The full
sum fits in INT32. This argument depends on the checked codebook,
scales, activation range and rounding mode. I would recheck it before
changing formats.

### Traffic and cost

The padded output shrinks from 72 to 18 INT32 planes, or 74,317,824
to 18,579,456 bytes per projection. I pay for that reduction with
twice the INT8 weight payload and twice as many multiply-accumulates.
Weights are prepared before timing. Timings include activation
quantization, duplication, submission, waits and reduction. The byte
counts describe the output layout. I did not measure DRAM traffic
or utilisation.

## Reproduction

Use the [same provider pins, inputs and environment](BUNDLED.md).
Run `bash build_accumulate.sh INPUTS NEW_OUTPUT` under the CPU guard.
This checks the plans and simulates the native layout on A76. The
older build script still selects the K32 experiment. The new build
defines INK_ACCUMULATE.

Within the qualified Rocket session, from the output directory run
`OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 taskset -c 4-7 ./bundled rocket INPUTS`
with the same frequency, thermal and memory guards. Save the match
and ledger lines. Run `python3 -B analyze_accumulate.py accumulate.txt`
and `python3 -B test_accumulate.py` in this directory. The last two
columns of the analysis give median paired time reduction from B in
percent and the number of faster paired rounds. The binary checks
each output. The replay only verifies the records.
