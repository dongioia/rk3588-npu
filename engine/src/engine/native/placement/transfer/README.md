# One input and one dispatch for two projections

I adapted the [Bonsai pairing idea](../../bonsai/runtime/RECURRENT.md)
to two other weight formats. I used the real GGUF weights and two
deterministic input vectors per eligible layer on one ROCK 5B+,
S104-P, A76 cores 4–7 at 2.4 GHz and Mali-G610 at 1 GHz. I left
Rocket unloaded. The reference is the original GGML CPU dot
function on the same quantized activation. I compared every
output byte and rejected nonfinite values.

| Model | Projections | Eligible physical layers | FP32 values checked |
| --- | --- | ---: | ---: |
| Inkling 2 Mini Unsloth | Q and attention gate, Q8_0 | 12 of 24 | 147,456 |
| lxask Round 4 | FFN gate and up, Q4_K | 28 of 28 | 1,003,520 |

All [1,150,976 outputs](checks.txt) matched. I also rejected one
completed dispatch per model, poisoned the output and checked
CPU recovery of both matrices. These are projection checks.
They give no timings for prefill, decode or a complete request.
I left the default engines unchanged.

The [Inkling graph](../../inkling/graph.cpp) gives Q and the gate
the same input. K and V can receive different inputs. I keep the
four dot lanes and separate even and odd accumulators of the
[existing shader](../../inkling/vector.comp). I found no eligible
Q8_0 pair in the ISTA checkpoint. Both Inkling files already store
gate and up together for experts.

For lxask I tried separate FP32 operations on Mali and then GLSL
fma. Both differed from the ARM reference on the first output.
I moved the two per-block integer sums to Mali and kept the
ordered fused multiply-adds on the A76. This returns twelve
32-bit integers per column, so the transfer cost still needs
a full graph comparison.

## Reproduction

I used the [pinned GGML build](../../inkling/README.md) and
[GGML license notice](../../inkling/NOTICE). From a fresh build
directory set K to the parent of src and build, set src to this
directory and set sampler to the project's bonsai/a76.py.
Use the external board guard. I disabled the Mesa shader cache
and sampled each executable directly after discarding a run with
a thread outside the A76 set.

    export K MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    bash "$src/build.sh"
    taskset -c 4-7 python3 -IB "$sampler" ink.freq ./paired "$unsloth" inkling
    taskset -c 4-7 python3 -IB "$sampler" lx.freq ./paired "$round4" lxask

I compiled inspect.cpp against ggml-base with the same include
and library paths. I ran it on Unsloth, ISTA, Round 4 and Bonsai
27B in that order. The [metadata](shapes.txt) list role, format,
three dimensions and count. No weights or model inputs are included.
