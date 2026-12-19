# Inkling · Which operations can stay on Mali?

I kept activation on the A76s. I ran the same gate and up outputs
through [a Vulkan shader](activation.comp) and the original GGML
activation. **8,932 of 9,216 FP32 values differed**. The largest
absolute error was 0.00000286102. The test used the first decode
visit to layer 11 on Porto, all eight routed experts, and the same
input bits. It ran separately after generation and never changed
the model's state or logits. It rules out this particular shader for
the exact path. It does not isolate a single math function as the cause.

## Instrumented decode

I used the [joint test](../inkling/JOINT.md) with the original 128-token
prefill and 12 decode steps per mode. I timed the two MoE projections on
worker zero and recorded its return from the following barrier. The
intervals include scheduling, so I cannot treat them as device counters.

| Execution | Trace off ms/step | Trace on ms/step | Change |
| --- | ---: | ---: | ---: |
| Four A76s | 320.976 | 320.988 | +0.004% |
| Same with Vulkan attention gates | 323.573 | 323.275 | −0.092% |

The first cold comparison missed the 1% criterion. I repeated with
one explicit warm-up before the balanced blocks. All full-model checks
matched the reference. I recorded 107 affinity and clock samples with
the A76 clusters at 2.4 GHz and Mali at 1 GHz. No NPU work ran here.

| CPU expert work, per decode step | Before barrier, ms | Barrier tail, ms |
| --- | ---: | ---: |
| IQ3_XXS gate/up, 29 visits | 84.546 | 0.033 |
| IQ2_S gate/up, 17 visits | 47.113 | 0.014 |
| Other gate/up, two visits | 4.453 | 0.002 |
| Down projections, 48 visits | 32.913 | 0.164 |

An ideal 5% saving on 320.976 ms would require 16.05 ms.
The IQ3_XXS path alone needs to cut about 19% of its time including
all transfers. Removing the observed barrier tails cannot do that.

## Reproduction

In a disposable copy of the Inkling source directory, apply
[trace.patch](trace.patch) with git apply. Copy probe.inc, trace.inc,
activation.comp and adapt.py from this directory. Use the same provider
and model as build_joint.sh. Leave the regular checkout untouched.

1. In the private output directory containing trace.inc, run
   python3 -IB adapt.py "$INKLING_GGML/build" using the pinned Ninja
   compile database. Link libggml-cpu.so to the generated libggml-cpu.so.1.
2. Generate act_spv.h with glslangValidator -V activation.comp --vn act_spv
   -o act_spv.h. Keep the existing vector shader as triad_spv.h.
3. Recompile joint.cpp using the build_joint.sh flags with the private
   library directory first in the library search path at link and run time.
4. Under the board safeguards run the same model and Porto fixture with
   arguments 12 11AA12BB2 host on CPUs 4–7. A and B enable tracing for
   1 and 2. The first 1 warms the model. Run python3 analyze.py on the
   log. The program checks each full vector before printing the independent
   activation mismatch count. Do not treat successful process exit as
   acceptance of a nonzero mismatch count.
