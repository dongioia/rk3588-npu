# T5.28 · Scaled integer pairs on Rocket for resident lxask

I verified exact scaled pair sums inside Rocket during both prefill
and single-token decode. With K512 in both phases, I measured
13.712 decode steps/s and 1,808.76 ms per request against 16.801
and 1,708.80 ms on CPU. The weights for the selected channels grew
eightfold over the K64 INT8 layout. I kept interactive requests on CPU.

## What limited decode

K512 during decode alone added 84.10 ms to the mean request. The
A76s waited 84.71 ms for the provider after their other work, or
12.10 ms per decode step. That interval includes integer readback
and ARM processing. I cannot separate the effects of weight traffic,
padding and submission overhead from these runs. I would test a
compact representation before assigning more blocks to this path.

K64 during prefill alone finished 2.09 ms ahead of C on average,
but lost on the kernel question and took 1.15% longer than the
separate stock run. Its decode ran on CPU. Two repetitions per
question cannot establish an advantage that small. K512 prefill
took longer than K64. Its shorter final merge shifts work into the
provider callbacks.

## What runs on Rocket

I dispatch the up projection as soon as the gate input is ready in
blocks 0, 13 and 26. The three NPU cores take the first 4,608 of
8,960 output channels (51.43%) for the first 32 of 64 fresh prompt
rows, each decode row, or both. The A76s run the gate and the
remaining columns and rows. Other layers stay on CPU. This is a
partial placement experiment with one resident model and one graph
in flight. Interactive mode stays on CPU.

| Mode | Prompt | After the first token |
| --- | --- | --- |
| C | GGML CPU | GGML CPU |
| R | T5.27 K64, compact minima | GGML CPU |
| A | K512 scaled pairs | GGML CPU |
| D | GGML CPU | K512 scaled pairs |
| F | K512 scaled pairs | K512 scaled pairs |

## One exact integer output per pair

For two 32-element groups, I need ax + by, where x and y are integer
dots and a and b are the channel's original six-bit scales. I multiply
each four-bit code by its group scale once at load time. The result
w lies between 0 and 945. I split w into eight integers. Each gets
floor(w/8) and the first w mod 8 pieces get one extra unit. No piece
exceeds 119. Repeating the 64 signed activation bytes eight times
makes one K512 dot accumulate both scaled groups inside Rocket.
The absolute sum is bounded by 64 × 945 × 128 = 7,741,440.

I read one INT32 result per pair. I use no cross-task accumulator
or programmable DPU scaling. ARM still applies the ordered FP32
FMA per pair and the separate minimum correction per 256 elements.
This preserves the original Q4_K codes and Q8_K activation quantizer.

The price is eight times the expanded INT8 weight payload of R,
54 MiB instead of 6.75 MiB per selected projection. The three
K512 banks together occupy 162 MiB of logical weight data, in
addition to the original model and benchmark control weights.
I process four slices of 1,152 channels, 384 per core. Each slice
needs three submissions of 24 tasks. K512 therefore needs 12
submissions per projection versus three for R. Both return 13.5 MiB
per 32-row projection. Decode pads a single row to four and returns
1.6875 MiB per projection, only one quarter useful. These are buffer
sizes. I did not measure physical DRAM traffic.

## Checks and timing

I first check 110,592 integer outputs using zero, alternating signs,
−128 and 127, including unequal scales and maximum products. Before
timing, I compare 10,616,832 real pair outputs against an independent
scalar integer calculation. I also compare 884,736 FP32 projection
values across R and K512 with GGML. Each mode checks the number of
prefill and single-token calls. An idle decode hook fails the test
even if all logits match.

I use the same warm prefix, two prompts and 64 fresh tokens as
[T5.27](PLANES32.md). I run CRADF then FDARC for the date question
and reverse this order for the kernel question. Each answer has
seven or nine predictions including the end marker. The reported
times exclude loading weights and running the initial checks.

| Mode | Prefill ms | First token ms | Decode steps/s | Mean total ms | vs. C | vs. stock | Date ms | Kernel ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,291.46 | 1,292.16 | 16.801 | 1,708.80 | +0.00% | +1.28% | 1,653.55, 1,649.75 | 1,766.35, 1,765.54 |
| R | 1,292.92 | 1,293.64 | 16.946 | 1,706.71 | -0.12% | +1.15% | 1,645.61, 1,644.31 | 1,767.78, 1,769.14 |
| A | 1,301.39 | 1,302.10 | 16.919 | 1,715.84 | +0.41% | +1.69% | 1,661.85, 1,649.15 | 1,777.08, 1,775.26 |
| D | 1,294.32 | 1,295.03 | 14.060 | 1,792.90 | +4.92% | +6.26% | 1,723.34, 1,720.21 | 1,862.05, 1,866.01 |
| F | 1,297.56 | 1,298.26 | 13.712 | 1,808.76 | +5.85% | +7.20% | 1,723.42, 1,741.71 | 1,893.07, 1,876.86 |

I used C with the hook disabled as the same-boot control. Unmodified
llama.cpp averaged 1,687.26 ms on the ordinary boot with one run
per prompt. It supplied the reference logits. Boot and temperature
history differ. I divide the 28 steps after the first token per mode
by their combined time, including end markers.

| Mode | Phase | Projections | Prep ms | Provider ms | Exposed wait ms | Final merge ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | Prefill | 12 | 0.47 | 13.38 | 0.03 | 6.01 |
| A | Prefill | 12 | 0.51 | 50.25 | 0.03 | 0.47 |
| D | Decode | 84 | 1.23 | 89.01 | 84.71 | 0.31 |
| F | Prefill | 12 | 0.52 | 54.06 | 0.03 | 0.76 |
| F | Decode | 84 | 1.27 | 90.94 | 85.69 | 0.45 |

Projection counts sum four requests. Times are means per request.
The provider overlaps CPU work. Its span includes host overhead and,
for K512, reduction on the callback threads. R reduces on the GGML
threads during the final merge. I cannot infer NPU utilization from
these timings.

I checked 160 predictions and 24,309,760 float32 logits bit for bit
against the stock run. I counted 2,388 submissions with 57,312 tasks
and matching interrupts, excluding 141,054 qualification jobs.
I recorded 269 checks and 37 independent samples at
2.4 GHz on both A76 clusters and 1 GHz on Mali and Rocket. I restricted
inference to cores 4–7. Mali stayed idle.

## Reproduction

I followed the [resident build](README.md) with
`LX_SPLIT=paired bash build.sh "$PROMPT_RS" "$WORK"` in a fresh
directory. I ran write with the original libraries, then host with
the private backend, then rocket on the guarded boot. Host simulates
the integer dot products with ARM. I repeated host with the formatted
package after returning to the ordinary boot.

The [log](paired/measurements.json) gives mode, question index,
predictions, prefill, first token and total milliseconds. Profile
rows give mode, three-core passes, command cache hits and misses,
then two groups of five fields for prefill and decode. Each group
contains projection count and milliseconds for preparation,
provider, exposed wait and final merge. I used two repetitions per
question. This test cannot establish sustained long-context throughput.
