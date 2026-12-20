# Single-token decode on Mali

I saved **40.03% of process CPU time during decode** on the
full Bonsai 9B Q2_0 graph. I measured 3.86 busy cores on the CPU
path and 2.33 with Mali, using CPU seconds divided by elapsed
seconds. That difference held across all eight paired runs.
The change in generation speed was small.

| Decode | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 6.4110 | 4.8650 | 11.2760 | 11.2612–11.2859 | 21.0795 | 18.7597 | 39.8392 |
| A76 and Mali | 6.4108 | 4.8244 | 11.2352 | 11.1910–11.3398 | 21.0736 | 11.2501 | 32.3237 |

I used one ROCK 5B+ running S104-P with four A76s at 2.4 GHz
and Mali-G610 at 1 GHz. Both paths used [B prefill](../SSM9.md).
I ran the first 64 tokens of each text and 16 single-token decode
steps. I cleared state before each request and kept the weights
resident. I alternated the order over three pairs per text and
excluded the first pair for each. That left one timed pair in
each order per text. I enabled the logit check on every request.

| Mean saving over 16 decode steps | Elapsed ms | Process CPU ms |
| --- | ---: | ---: |
| Porto | −6.51 | 7,495.56 |
| Queue | 65.10 | 7,502.30 |
| Garden | 75.79 | 7,532.06 |
| Chart | 28.08 | 7,508.43 |

I measured 3.289 steps/s on the A76s and 3.316 with Mali. Mali
finished sooner in seven pairs. I kept the second Porto pair
where it took 53.57 ms longer. Paired CPU savings ranged from
7.495 to 7.542 seconds. Over the combined forward calls, CPU
time fell 18.86% and elapsed time fell 0.36%. I excluded the
first use from the comparison.

I added the [explicit decode option](README.md#single-token-generation)
for workloads where CPU availability matters. I kept the A76
default. This sample and the 0.83% drop in mean decode time fall
short of my [deployment criteria](../../placement/decision.md).

## How I split one row

I added a separate [compute shader](single.comp) for a single
Q8_0 row. I kept one invocation per GPU output column. Each
invocation expands a byte of four Q2_0 codes to four signed
bytes and uses a packed integer dot product. I accumulate four
FP32 lanes, preserve the two activation scales per 64 weights
and add the lanes in the same order as the A76 code.

I built the 4,096 and 12,288 input variants with 64 and 192
weight blocks. I validated both SPIR-V modules and checked for
OpSDot and NoContraction. My Mali-G610 MC4 reported support for
VK_KHR_shader_integer_dot_product and acceleration for signed
packed 4 × 8-bit dot products.

I reuse the prefill weight buffers and record a fourth dispatch
shape for one row. The last FFN block needs three additional
slots totaling 22.5 MiB. On a B prefill the other 173 weight
prefixes are already resident. Other prefill paths can leave
more initial packing to the first decode step.

| Projection | Calls per step | GPU columns per call |
| --- | ---: | ---: |
| FFN gate and up | 64 | 6,144 |
| FFN down | 32 | 2,048 |
| Joint QKV or separate Q | 32 | 4,096 |
| Attention gate | 24 | 2,048 |
| SSM output | 24 | 2,048 |

I compute the other half of each projection concurrently on the
four A76s. They also handle separate K and V, attention output,
the recurrent update and the vocabulary projection. I kept Rocket
unloaded. The first generated token comes from the prefill logits.
A request for one output token therefore has no decode dispatch.

## Checks

I ran the [pilot](single_pilot.txt) before comparing timings.
I recomputed all 688,128 GPU output values of one decode step
on the A76s before scaling and checked the bytes. I also compared
the greedy choices and logit digests with the CPU run. I checked
16 decode steps against the stock oracle before timing the pilot.
I report the pilot separately from the four-text comparison.

I used the [stock length oracle](../LENGTHS.md#replay).
Each full request checked the last prefill vector and 16 decode
vectors, all finite, and 17 greedy choices. The digest covers
the raw FP32 bytes in generation order. In the 24 requests of
the paired run this covers 101,314,560 logits and 408 choices.

I [tested recovery](single_recovery.txt) with a
[test plugin](reject_single.cpp) that runs the real shader and
then corrupts the first FFN output after the fence and reports
failure. I had already completed three other projections on Mali.
The A76s replaced the missing prefix before scaling and finished
the request. The next request stayed on CPU. Both matched the
stock choices and logit digests. This tests a reported failure.
I have no detector for silent corruption in normal operation.

## Reproduction

Build the [resident target](README.md) with a glslang version
supporting GL_EXT_integer_dot_product. I used glslang 16.6.
Under the same board guard, run from a fresh private directory
per action with absolute paths and action set to pilot or pairs.

    taskset -c 4-7 python3 -Bu "$runtime/check_single.py" "$bin" "$model" "$oracle" "$action"

Run `python3 analyze_single.py` here to check the [paired
records](single.txt). The columns after verified are the oracle
case, round, decode selection and steps. Timed runs append
prefill and decode wall ns followed by prefill and decode process
CPU ns. I used CLOCK_MONOTONIC and CLOCK_PROCESS_CPUTIME_ID around
the forward calls only. The intervals exclude greedy selection,
hashing, tokenization and state clearing. Process CPU seconds
include Vulkan runtime threads. I did not measure power or GPU
occupancy.

For the recovery case use a fresh directory, a copy of the binary
and a private copy of its sibling runtime directory. Set bin to
the copied executable and original to the installed executable.

    export BONSAI_TEST_PLUGIN="$(dirname "$original")/bonsai-runtime/mali.so"
    g++ -shared -fPIC "$runtime/reject_single.cpp" -ldl -o "$(dirname "$bin")/bonsai-runtime/mali.so"
    taskset -c 4-7 python3 -Bu "$runtime/check_single.py" "$bin" "$model" "$oracle" recovery
