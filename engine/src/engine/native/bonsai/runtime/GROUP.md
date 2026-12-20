# One dispatch for two FFN projections

## Results

I saved 512 submissions and waits per 16 steps. Decode took
0.8854 s less on average across the eight warm pairs. The saving
ranged from 0.7413 to 0.9863 s. Throughput rose from 3.32 to
4.07 steps/s. I changed quantization reuse, scheduling and
submission together, so I cannot assign the gain to fences alone.

| Mean seconds | Prefill | Decode | Decode range | Forward | CPU prefill | CPU decode | CPU forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 6.4135 | 4.8178 | 4.7437–4.8943 | 11.2313 | 21.1034 | 11.2688 | 32.3722 |
| Paired | 6.4117 | 3.9324 | 3.7598–4.0533 | 10.3442 | 21.1055 | 11.0262 | 32.1316 |

Process CPU time fell by 2.15% during decode and 0.74% overall.
Average busy cores during decode rose from 2.34 to 2.80 because
wall time fell faster. This test says nothing about power use.

I [forced a failure](group_recovery.txt) after the first paired
fence and corrupted the output in the test plugin. The CPU
recomputed both prefixes and took the next request. Both matched
the stock reference.

## What I changed

I fuse adjacent gate and up matrix products only when they use
the same input tensor and the next GLU consumes both outputs in
order. I check the input and weight types, dimensions, layout and
worker count. I leave the original execution path available if
those checks fail or GGML fusion is disabled. I skip fusion when
a caller has installed a per-node cancellation callback.

On one decode row the four A76s quantize 4,096 input values once.
I use a single dispatch for two 6,144-column GPU prefixes while
the A76s compute both suffixes. The two adjacent resident slots
keep their original strides. The shader changes the weight base
at column 6,144. I write to separate halves of the output buffer
and copy each half to its own graph tensor. I apply any output
scales separately. This preserves the four lanes and accumulation
order of [single-row decode](SINGLE.md).

I still run 176 logical projections per step. The 64 FFN gate and
up calls become 32 dispatches. Down, QKV/Q, attention gate and
SSM output account for 32, 32, 24 and 24 more. That gives 144
queue submissions and fence waits instead of 176. I also remove
one input conversion and one graph boundary per pair. I use the
same weight storage as before. If submission or completion fails,
the A76s replace both prefixes before scaling, then handle the
remaining work.

## Checks

I used one ROCK 5B+ running S104-P with four A76s at 2.4 GHz,
Mali-G610 at 1 GHz and Rocket unloaded. I ran the same Bonsai
9B Q2_0 graph, model, [stock oracle](../LENGTHS.md#replay) and
[B prefill](../SSM9.md) for both paths. I excluded loading,
tokenization, clearing state, greedy selection and verification.
I measured wall and process CPU time around forward calls.

I first [checked a single step](group_check.txt) against ARM
on all 688,128 GPU output values before scaling. I compared
the choices and digest against the separate path, then checked
a full request against the stock graph. Each 16-step request
must report 2,304 paired or 2,816 separate submissions and the
same counts of completed logical projections.

I used 64 prompt tokens and 16 single-token decode steps for
Porto, Queue, Garden and Chart. I cleared state on each request
and alternated order over three pairs per text. I excluded the
first pair per text and kept one pair per order. Across 24
requests I compared 408 greedy choices and the digests of
101,314,560 finite FP32 logits against stock GGML.

## Reproduction

Follow the [single-row instructions](SINGLE.md#reproduction).
Use group-check and group-pairs in fresh private directories.
For group-recovery follow the test plugin instructions with
the same [failure injector](reject_single.cpp). Run
`python3 analyze_group.py` here to check the [paired records](group.txt).
The two decode settings are mali for separate dispatches and
paired for joint dispatches. I kept the original CPU default
under the [placement criteria](../../placement/decision.md).
