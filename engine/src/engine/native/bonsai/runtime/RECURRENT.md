# QKV and the attention gate on Bonsai 9B

I measured 4.18 steps/s with joint decode and 3.99 with paired.
The saving across eight warm pairs ranged from 79.87 to 314.74
ms per 16 steps. I cut forward time by 1.77%. I would use joint
for this GPU workload and keep the [default policy](../../placement/decision.md)
until I have a larger sample.

| Mean seconds | Prefill | Decode | Decode range | Forward | CPU prefill | CPU decode | CPU forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired | 6.4182 | 4.0120 | 3.8953–4.1176 | 10.4302 | 21.0887 | 10.9798 | 32.0685 |
| Joint | 6.4184 | 3.8275 | 3.7331–3.9111 | 10.2459 | 21.0880 | 10.9040 | 31.9920 |

Decode wall time fell 4.60% and process CPU time fell 0.69%.
The CPU ran for 75.81 ms less per 16 steps. Average utilization
rose from 2.74 to 2.85 cores during decode.

I replaced all three Chart pairs with a fresh joint-chart run
in the same order. The original final pair had a 2.073 s gap
between clock samples, above my 2 s limit. I kept the other
three texts from the first run. The reported counts include
only the selected requests.

## Execution

I added joint decode to the [resident engine](README.md).
I still evaluate 176 projections per step. I submit 32 FFN
pairs, 32 down projections, 24 QKV pairs, eight Q projections
and 24 SSM outputs. The 120 submissions save 384 waits over
16 steps against [paired decode](GROUP.md).

I require the same contiguous FP32 input tensor, two immutable
Q2_0 matrices with 4,096 inputs and the expected output widths.
I check for a matching gate within the next 128 graph nodes.
I skip this optimization for reference execution or a cancellation
callback. I keep the pending node local to each worker and graph.
The four workers share one quantization. Mali computes 4,096
QKV and 2,048 gate outputs. I use a distinct dispatch width with
one inactive workgroup to distinguish this pair from a single
FFN projection. The A76s handle the remaining columns.

I store the whole 4,096-float gate in 16 KiB of scratch space
until its original node can safely write and scale it. I reserve
82.5 MiB more in the QKV buffer (33 slots, 2.5 MiB each), of
which I populate 60 MiB with copies of resident gate prefixes.
Both modes in this test use the same build.

## Verification

I used one ROCK 5B+ with S104-P, cores 4–7 at 2.4 GHz, Mali-G610
at 1 GHz and Rocket unloaded. I rejected an early build when it
copied only half of later QKV rows in prefill. I restored full
row copies outside the paired path before measuring.

I [checked 688,128 GPU outputs](joint_check.txt) directly on one
step and compared choices and logit digests with the separate
QKV path. I then checked all 16 steps against stock GGML.
I [injected a failure](joint_recovery.txt) after the first joint
fence and changed the first result. The A76s replaced both
prefixes and took the following request. Both requests matched.

I used the [same protocol](GROUP.md#checks) for Porto, Queue,
Garden and Chart. I checked 408 choices and digests covering
101,314,560 finite FP32 logits against stock GGML on 24 requests.
I excluded the first pair per text and kept eight warm pairs in
alternating order. I timed forward calls only. I did not measure
energy or isolate individual fence costs.

Follow the [paired instructions](GROUP.md#reproduction) with
joint-check, joint-recovery and joint-pairs. Run
`python3 analyze_joint.py` on the [records](joint.txt).
