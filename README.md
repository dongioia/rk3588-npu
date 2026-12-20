# rk3588-npu

I run local language models on a ROCK 5B+ (RK3588). I use the
[Rocket driver](kernel/STATUS.md) directly for the NPU. My test
build uses Linux v7.4-rc4 with [18 patches](kernel/README.md).
I still need to reproduce these results on a second RK3588 board
and on an unmodified kernel.

## Reusing paired GGUF weights on Mali

I tested the [private backend](engine/src/engine/native/placement/graph/REQUESTS.md)
on one ROCK 5B+ with S104-P, four A76s at 2.4 GHz, Mali-G610
at 1 GHz and Rocket unloaded. I used two texts and three timed
runs per text after warm-up. C runs GGML on CPU. S copies packed
weights on each decode step. R reuses mapped Vulkan regions.
I kept prefill on CPU. These are means in milliseconds. CPU time
sums all threads. The last column gives the whole-request wall
range. The linked records include checks and individual times.

| Model | Path | Prefill | Decode | Request | CPU prefill | CPU decode | CPU request | Request range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [lxask Q4_K_M](engine/src/engine/native/placement/graph/requests_lxask.txt) | C | 3186.98 | 380.58 | 3578.82 | 12696.35 | 1492.78 | 14216.27 | 3469–3687 |
| lxask | S | 3187.52 | 3356.77 | 6555.55 | 12698.26 | 3880.83 | 16606.64 | 5998–7110 |
| lxask | R | 3186.95 | 2888.38 | 6086.57 | 12696.74 | 3413.68 | 16138.51 | 5600–6576 |
| [Qwen3.5 4B Q8_0](engine/src/engine/native/placement/graph/requests_qwen.txt) | C | 3171.46 | 3779.96 | 6966.90 | 12607.53 | 14906.02 | 27564.80 | 6952–6979 |
| Qwen3.5 4B Q8_0 | S | 3171.33 | 10165.94 | 13352.75 | 12607.24 | 13917.44 | 26572.94 | 13325–13394 |
| Qwen3.5 4B Q8_0 | R | 3171.56 | 4721.95 | 7909.01 | 12607.14 | 8624.61 | 21280.69 | 7885–7937 |
| [Gemma 3 4B IT Q8_0](engine/src/engine/native/placement/graph/requests_gemma.txt) | C | 2810.12 | 3333.85 | 6166.57 | 11172.01 | 13154.85 | 24380.88 | 6074–6271 |
| Gemma 3 4B IT Q8_0 | S | 2808.48 | 8217.46 | 11048.60 | 11171.31 | 12190.33 | 23417.22 | 10948–11146 |
| Gemma 3 4B IT Q8_0 | R | 2808.47 | 4060.68 | 6891.83 | 11169.84 | 8258.21 | 19482.42 | 6691–7344 |
| [Inkling Unsloth](engine/src/engine/native/placement/graph/requests_unsloth.txt) | C | 10252.72 | 4889.15 | 15166.26 | 40786.38 | 19263.48 | 60090.84 | 14739–15591 |
| Inkling Unsloth | S | 10248.43 | 6389.26 | 16662.13 | 40774.22 | 19561.78 | 60376.62 | 16231–17090 |
| Inkling Unsloth | R | 10250.38 | 5386.66 | 15661.49 | 40780.64 | 18616.07 | 59437.42 | 15220–16114 |

I kept lxask on CPU. Reusing 505,774,080 bytes across 28 gate
and up pairs saved 469 ms per request over S. It still cost
2.51 seconds more than C and used 13.5% more CPU time. My
99 and 102 token prompts took six and eight decode steps to
finish. All 7,292,928 FP32 logits per timed variant matched C
byte for byte, as did the choices and text. I checked CPU recovery
on a rejected GPU result and on the following request. My
[earlier Rocket path](engine/src/engine/native/lxask/PAIRED.md)
still needs the A76s to finish the projections and run the rest
of the graph. I left the service unchanged.

On Qwen3.5 I reused 2,548,039,680 bytes for 32 gate/up and
24 QKV/gate pairs. I measured 44 and 43 input tokens and 16
decode steps each. R cut whole-request CPU time by 22.80%
compared with C but took 13.52% longer. Against S it cut
elapsed time by 40.77%. I verified all 25,328,640 FP32 logits
per timed variant, the choices, the text and both recovery runs.
I kept C for latency and R as an experiment for reducing CPU time.

Gemma used 34 gate/up pairs and 2,005,401,600 resident bytes.
For 45 and 48 prompt tokens plus 16 decode steps I saw 20.09%
less CPU time and 11.76% more elapsed time with R than with C.
R saved 37.62% of elapsed time over S. All 26,745,216 FP32
logits per timed variant, choices and answers matched. I also
verified recovery and the following CPU request. I kept C as
the default.

I ran Inkling 2 Mini Unsloth UD-IQ3_XXS with 46 and 50 input
tokens and 16 decode steps. Each step visited 30 Q8_0 pairs
on Mali and six pairs on CPU. I reused 191,102,976 bytes across
the repeated layers. Compared with C, R saved 1.09% CPU time
but added 3.27% elapsed time. I kept C. All 20,405,916 FP32
logits per timed variant, token IDs and text matched. CPU recovery
passed. I discarded an earlier run when the frequency sampler
missed its two-second limit during file loading.

## Grouped weight regression test

I added a [Rust check](engine/src/engine/src/model/checkpoint.rs)
for the layout used when I concatenate quantized projections.
I checked code order, row scales, dot products and rejection of
mixed bit widths. I ran it on the ROCK 5B+ alongside the Gemma
gate activation test. These use small synthetic inputs. I kept
the execution paths and timings unchanged.

## T5.40d · Paired projections inside five GGUF graphs

I [checked the full text graphs](engine/src/engine/native/placement/graph/README.md)
on the ROCK 5B+ with one input token and one greedy step from
each of two seeds. All 4,250,320 FP32 logits matched the CPU
reference. I verified recovery on the four GPU paths. ISTA
shared CPU activation packing. I kept the service and timing
results unchanged. I still need longer requests before I can
recommend these paths for performance.

| File | Logits per vector | GPU pairs per step | CPU pairs per step |
| --- | ---: | ---: | ---: |
| lxask | 151,936 | 28 | 0 |
| qwen | 248,320 | 56 | 0 |
| gemma | 262,208 | 34 | 0 |
| unsloth | 200,058 | 30 | 6 |
| ista | 200,058 | 0 | 48 |

## T5.40c · Paired W4 and W8 projections

I [checked paired projections](engine/src/engine/native/placement/rows/README.md)
on Qwen3.5-4B and Gemma 3 4B IT. I used real weights and two
deterministic activation vectors per pair. All 1,772,544 Qwen
and 1,392,640 Gemma integer outputs matched scalar CPU unpacking.
I also tested CPU recovery after a rejected dispatch. The Gemma
reference uses the direct W4 conversion. I kept the existing
service, quality decisions and full request timings unchanged.

## T5.40b · Bonsai 27B at 240 submissions per step

I [ported joint decode to 27B Q2_0](engine/src/engine/native/bonsai/runtime/WIDE.md).
After two swap guard stops I removed the duplicate CPU panels
and verified CPU recovery with the smaller layout.

I used one ROCK 5B+ (S104-P), cores 4–7 at 2.4 GHz and Mali-G610
at 1 GHz with Rocket unloaded. I primed the resident graph with
one step. I ran one pair per text at 64+16, paired first on Porto
and joint first on Queue. Across the four measured requests all
68 choices and FP32 digests covering 16,885,760 logits matched
stock GGML. These are forward times. I excluded model loading,
selection and verification.

| Path | Prefill s | Decode s | Forward s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired, 288 | 22.1801 | 11.2418 | 33.4218 | 78.7207 | 39.6861 | 118.4068 |
| Joint, 240 | 22.1813 | 10.7151 | 32.8964 | 78.6859 | 39.2120 | 117.8978 |

Forward times ranged from 33.396 to 33.448 s paired and 32.887
to 32.906 s joint. Decode time fell 4.69% and process CPU time
during decode fell 1.19%. Average busy cores rose from 3.53 to
3.66. I keep joint optional. Two pairs on one board give me a
preliminary result.

## T5.40a · Paired projections on Inkling and lxask

I [tested two more Mali kernels](engine/src/engine/native/placement/transfer/README.md)
with real weights and two deterministic inputs per layer. On
Inkling Unsloth I paired Q and the gate in 12 Q8_0 layers. On
lxask I paired gate and up in all 28 Q4_K layers. I rejected
two GPU rounding variants and kept the final Q4_K accumulation
on A76. All 1,150,976 values matched GGML and both CPU recovery
checks passed. I found no matching Q8_0 pair on ISTA. I left
the default engines and full request timings unchanged.

## T5.39 · Bonsai 9B at 120 submissions per step

I [paired QKV with the attention gate](engine/src/engine/native/bonsai/runtime/RECURRENT.md).
I now prefer joint when I select Mali for this workload. CPU
remains the default. I checked recovery on the failing request
and the next one.

I measured the same Q2_0 model on one ROCK 5B+ (RK3588, S104-P),
A76 cores 4–7 at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed
unloaded. I used B prefill at 64 tokens and 16 decode steps on
Porto, Queue, Garden and Chart. I repeated Chart after a gap
in clock sampling. These are the means of eight warm pairs.

| Decode | Prefill s | Decode s | Forward s | Forward range s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired, 144 | 6.4182 | 4.0120 | 10.4302 | 10.3131–10.5347 | 10.9798 | 32.0685 |
| Joint, 120 | 6.4184 | 3.8275 | 10.2459 | 10.1500–10.3267 | 10.9040 | 31.9920 |

Joint won all eight pairs. Decode time fell 4.60%, total forward
time 1.77% and process CPU time during decode 0.69%. Mean busy
cores rose from 2.74 to 2.85. All 408 choices and the digests of
101,314,560 FP32 logits matched stock GGML across 24 requests.

## T5.38 · Paired Bonsai 9B decode

I [combined FFN gate and up](engine/src/engine/native/bonsai/runtime/GROUP.md)
on Mali. I now use 144 submissions and waits for 176 projections
per step when I select paired decode. I kept CPU decode as the
default and verified CPU recovery after an injected failure.

I ran Q2_0 on one ROCK 5B+ (RK3588, S104-P), A76 cores 4–7 at
2.4 GHz and Mali-G610 at 1 GHz with Rocket unloaded. These are
means for eight warm pairs on Porto, Queue, Garden and Chart,
with B prefill at 64 tokens and 16 single-token steps.

| Mali decode | Prefill s | Decode s | Forward s | Forward range s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 6.4135 | 4.8178 | 11.2313 | 11.1555–11.3044 | 11.2688 | 32.3722 |
| Paired | 6.4117 | 3.9324 | 10.3442 | 10.1720–10.4657 | 11.0262 | 32.1316 |

Paired decode won all eight pairs. It cut decode time by 18.38%
and forward time by 7.90%. Process CPU seconds during decode fell
2.15% while average busy cores rose from 2.34 to 2.80. Across all
24 requests, 408 choices and the digests of 101,314,560 FP32
logits matched stock GGML. I prefer paired for this GPU workload.
I still need a larger sample before changing the default.

I also [profiled both paths](engine/src/engine/native/bonsai/runtime/HIERARCHY.md)
on the same four texts at 64+16. The calling thread spent 55.48
ms per step in completion including copies with separate submissions
and 40.06 ms with paired submissions. All nine diagnostic requests
matched stock choices and logit digests. I would next test sharing
the QKV input with the attention gate. I kept Rocket unloaded.
The partial sum sizes in the report are estimates for decode.

## T5.37 · Single-token Bonsai decode on Mali

I [added a one-row shader](engine/src/engine/native/bonsai/runtime/SINGLE.md)
to the resident 9B Q2_0 engine. I used one ROCK 5B+ running S104-P,
four A76s at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded.
I compared CPU decode with a half split on 176 projections per
step. Both used B prefill. I kept eight warm pairs on Porto, Queue,
Garden and Chart at 64 input tokens plus 16 decode steps.

| Decode | Prefill s | Decode s | Forward s | Forward range s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A76 | 6.4110 | 4.8650 | 11.2760 | 11.2612–11.2859 | 18.7597 | 39.8392 |
| A76 and Mali | 6.4108 | 4.8244 | 11.2352 | 11.1910–11.3398 | 11.2501 | 32.3237 |

I saved 40.03% of decode CPU time. Generation went from 3.29
to 3.32 steps/s. I kept CPU decode as the default and added
[an explicit Mali option](engine/src/engine/native/bonsai/runtime/README.md#single-token-generation).
All 24 requests matched the stock choices and FP32 logit digests.
I also verified CPU recovery after a rejected GPU output.
Forward times exclude loading, token selection and checks.

## T5.36 · Resident Bonsai 9B in the engine

I closed the [T5.35 exploration](engine/src/engine/native/bonsai/T535.md).
The [engine command and Rust session](engine/src/engine/native/bonsai/runtime/README.md)
now accept real text and token IDs. I select B for 64 input tokens
and R for 32 or 128. Other lengths and generation use the A76s.
If Mali fails I recompute the missing columns on CPU and keep the
session on CPU. The Qwen HTTP service stays unchanged.

I [checked the selector and recovery](engine/src/engine/native/bonsai/runtime/checks.txt)
on a ROCK 5B+ running S104-P. All 204 greedy choices and logit
digests matched the independent reference. I kept the earlier
performance figures below. This integration adds no new timings.

## T5.35 · Attention gate and SSM output on Mali

I [tested both projections](engine/src/engine/native/bonsai/SSM9.md)
on the full Bonsai 9B Q2_0 graph. I used one ROCK 5B+ running S104-P,
four A76s at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded.
Q already splits FFN, QKV and Q projections. I gave Mali half
the columns of each additional projection on 24 recurrent blocks.
I ran Porto, Queue, Garden and Chart at 64+16 and kept eight
matched groups after warmup.

| Path | Prefill s | Decode s | Forward s | Forward range s | Process CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q · control | 6.8324 | 4.8534 | 11.6857 | 11.6760–11.6963 | 41.6632 |
| G · attention gate | 6.6314 | 4.8561 | 11.4875 | 11.4837–11.4910 | 40.5508 |
| S · SSM output | 6.6267 | 4.8565 | 11.4832 | 11.4687–11.4961 | 40.5485 |
| B · both | 6.4205 | 4.8559 | 11.2764 | 11.2700–11.2853 | 39.4348 |

B saved 6.03% of prefill time and 9.71% of prefill CPU time
against Q. It adds 120 MiB of packed weights. All 48 requests
matched stock GGML bit for bit on IDs and logits. Forward times
exclude setup and checks. I kept the service unchanged and will
test B against Q at 32 and 128 tokens.

## T5.35 · Joint QKV and separate Q on Mali

I [split 32 attention projections](engine/src/engine/native/bonsai/QKV9.md)
on the full Bonsai 9B Q2_0 graph. I used one ROCK 5B+ running S104-P,
four A76s at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded.
Both paths split gate, up and down. Q adds half the QKV and Q
columns on Mali. I ran Porto, Queue, Garden and Chart at 64+16
and kept eight timed pairs after warmup.

| Path | Prefill s | Decode s | Forward s | Forward range s | Process CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| D · CPU QKV and Q | 7.3987 | 4.8631 | 12.2618 | 12.2545–12.2708 | 44.7130 |
| Q · split QKV and Q | 6.8313 | 4.8635 | 11.6948 | 11.6820–11.7033 | 41.7228 |

I saved 7.67% of prefill time and 11.55% of prefill CPU time.
All 24 requests matched stock GGML bit for bit on IDs and logits.
Q adds 160 MiB of packed weights. Forward times exclude setup
and checks. I kept the service unchanged and will use Q to test
attention gate and SSM output.

## T5.35 · Moving half the down columns to Mali

I [split 31 down projections](engine/src/engine/native/bonsai/DOWN9.md)
on the full Bonsai 9B Q2_0 graph. I used my ROCK 5B+ running S104-P,
four A76s at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded.
Both paths keep half the eligible gate and up columns on Mali.
I ran Porto, Queue, Garden and Chart at 64+16, eight timed pairs.

| Path | Prefill s | Decode s | Forward s | Forward range s | Process CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| R · CPU down | 8.2882 | 4.8597 | 13.1479 | 13.1412–13.1589 | 49.1785 |
| D · split down | 7.4301 | 4.8586 | 12.2888 | 12.2456–12.5149 | 44.6214 |

I saved 10.35% of prefill time and 14.95% of prefill CPU time.
All 24 requests including warmups matched stock GGML bit for bit
on prompt IDs, greedy choices and logits. I checked the GPU down
outputs against ARM too. D adds 232.5 MiB of packed weights.
I kept the service unchanged and will use D to test QKV and Q.
These warm forward times exclude setup and output checks.

## T5.35 · Where the remaining 5.66 seconds went

I [profiled 1,402 operations and fused groups per prefill](engine/src/engine/native/bonsai/OPS9.md)
on Bonsai 9B Q2_0. My ROCK 5B+ ran S104-P with four A76s at
2.4 GHz, Mali-G610 at 1 GHz and Rocket unloaded. I kept half
the eligible gate and up columns resident on Mali. I ran four
texts at 64+16, with eight timed pairs after warmup.

| Path | Prefill s | Decode s | Forward s | Process CPU s |
| --- | ---: | ---: | ---: | ---: |
| Resident | 8.2862 | 4.8687 | 13.1549 | 49.2478 |
| Same with node clocks | 8.2909 | 4.8652 | 13.1561 | 49.2630 |

All 24 requests matched stock GGML bit for bit on IDs and logits.
I measured 2.185 s in 31 full down projections. I will test those
on Mali. I kept the service unchanged. These times exclude setup.

## T5.35 · Why the resident Bonsai 9B weights saved little time

I timed 62 weight copies on my ROCK 5B+ running S104-P (patched
v7.4-rc4). I kept half the eligible gate and up columns on Mali-G610
at 1 GHz, four A76s at 2.4 GHz and Rocket unloaded. H copies 465 MiB
per prefill. R reuses mapped slots. At 64 tokens the copies took
69.77 ms. I saved 68.32 ms of prefill by removing them, 0.82%
of prefill. All 16 decode steps stayed on the CPU.

| Prompt | Path | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | H | 4.2945 | 4.8573 | 9.1518 | 9.1378–9.1789 | 15.4511 | 18.7393 | 34.1904 |
| 32 | R | 4.2279 | 4.8628 | 9.0907 | 9.0739–9.1182 | 15.3838 | 18.7413 | 34.1251 |
| 64 | H | 8.3627 | 4.8659 | 13.2287 | 13.2054–13.2670 | 30.6087 | 18.7489 | 49.3576 |
| 64 | R | 8.2944 | 4.8678 | 13.1622 | 13.1389–13.2052 | 30.5390 | 18.7517 | 49.2906 |
| 128 | H | 16.5191 | 4.8552 | 21.3743 | 21.3650–21.3847 | 61.2630 | 18.7152 | 79.9782 |
| 128 | R | 16.4720 | 4.8552 | 21.3272 | 21.2953–21.4938 | 61.1932 | 18.7120 | 79.9052 |

I measured eight pairs per length across Porto, Queue, Garden and
Chart. R won 23 of 24 pairs on combined time and all 24 on process
CPU time. Mean savings were 0.40% and 0.13% respectively. All 72
requests including warmups matched GGML on 303,943,680 FP32 logits
and 1,224 greedy choices. I kept the slower Garden result and
would profile the rest of the graph next. Service defaults stay
unchanged.
[Timing breakdown, dispersion and replay](engine/src/engine/native/bonsai/LENGTHS.md)

## T5.35 · Resident Mali weights on the full Bonsai 9B graph

I removed 465 MiB of repeated weight copies per prefill on my
ROCK 5B+ running S104-P (patched v7.4-rc4). I kept half the
eligible gate and up columns on Mali-G610 at 1 GHz, four rows
per invocation and four A76s at 2.4 GHz. I measured 64 prompt
tokens and 16 CPU decode steps. Rocket was unloaded.

| Half-width policy | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H · Copy per projection | 8.3589 | 4.8716 | 13.2306 | 13.2169–13.2441 | 30.4821 | 18.7293 | 49.2115 |
| R · Resident weights | 8.2866 | 4.8779 | 13.1645 | 13.1508–13.1739 | 30.4093 | 18.7257 | 49.1350 |

Resident weights saved 72.3 ms in prefill and 66.1 ms overall
on average across four pairs on Porto and Queue. Process CPU time
fell by 0.16%. All 12 requests including warmups matched GGML on
204 choices and 50,657,280 FP32 logits byte for byte. I would keep
R for further tests. The service defaults stay unchanged.
[Setup, measurements and replay](engine/src/engine/native/bonsai/RESIDENT9.md)

## T5.35 · Full Bonsai 9B graph on A76 and Mali

I measured 64 prompt tokens and 16 decode steps on my ROCK 5B+
with S104-P (patched v7.4-rc4), four A76s at 2.4 GHz and Mali-G610
at 1 GHz. Giving Mali half the columns of eligible gate and up
matrices with four rows per invocation beat my previous one-third
split in all four timed pairs. Prefill fell by 7.39%, combined
forward time by 4.82% and process CPU time by 5.23%.
The A76s handled decode throughout.

| Policy | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S · Original CPU dot | 16.647 | 5.252 | 21.899 | 21.893–21.907 | 66.060 | 20.302 | 86.362 |
| P · Packed CPU | 9.950 | 4.870 | 14.820 | 14.798–14.845 | 39.376 | 18.782 | 58.158 |
| G · Mali ⅓, one row | 9.035 | 4.877 | 13.912 | 13.900–13.920 | 33.297 | 18.786 | 52.084 |
| H · Mali ½, four rows | 8.367 | 4.874 | 13.242 | 13.233–13.250 | 30.571 | 18.788 | 49.358 |
| M · Mali full width, four rows | 11.006 | 4.870 | 15.876 | 15.872–15.878 | 22.369 | 18.783 | 41.152 |

I kept four warm requests per path across Porto and Queue. All
30 requests including warmups matched GGML on every greedy choice
and all 126,643,200 FP32 logits I checked. The CPU columns in the
table give summed process CPU seconds. I prefer H for latency and
would test M when CPU availability matters more. M covers only
the eligible projections. I kept the service defaults unchanged.
[Coverage, spread, setup costs and records](engine/src/engine/native/bonsai/GRAPH9.md)

## T5.35 · Halving CPU work on a resident Bonsai 9B prefill gate

On my ROCK 5B+ running S104-P (patched v7.4-rc4), I gave Mali-G610
at 1 GHz half the columns and the four A76s at 2.4 GHz the rest.
The four-row shader cut wall time by 43.24% and process CPU time by
49.34% against A76 alone. I would try this split in the full graph.
With all columns on Mali, CPU time fell by 98.94% and mean latency
rose by 0.35%. These are process timings for M64 K4096 N2304.

| ID | Rows per invocation | Mali columns | Mean wall ms | Median wall ms | Wall range ms | Mean process CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | A76 only | 0 | 15.540 | 15.503 | 15.464–16.126 | 61.445 |
| 1 | 1 | 768 | 10.696 | 10.660 | 10.628–11.319 | 41.268 |
| 2 | 2 | 768 | 10.732 | 10.709 | 10.629–11.671 | 41.263 |
| 3 | 2 | 896 | 9.892 | 9.870 | 9.783–10.950 | 37.876 |
| 4 | 2 | 960 | 9.485 | 9.471 | 9.364–10.186 | 36.186 |
| 5 | 2 | 1024 | 9.036 | 9.051 | 8.945–9.234 | 34.497 |
| 6 | 2 | 1088 | 9.740 | 9.725 | 9.441–10.631 | 32.818 |
| 7 | 2 | 1152 | 9.818 | 9.815 | 9.624–10.096 | 31.134 |
| 8 | 2 | 1280 | 11.037 | 11.011 | 10.916–11.377 | 27.760 |
| 9 | 2 | 2304 | 19.220 | 19.194 | 19.075–19.913 | 0.648 |
| 10 | 4 | 960 | 9.508 | 9.480 | 9.447–10.124 | 36.193 |
| 11 | 4 | 1024 | 9.091 | 9.062 | 9.043–9.699 | 34.496 |
| 12 | 4 | 1088 | 8.786 | 8.800 | 8.634–9.584 | 32.813 |
| 13 | 4 | 1152 | 8.820 | 8.807 | 8.631–9.021 | 31.126 |
| 14 | 4 | 1280 | 9.130 | 8.955 | 8.854–12.113 | 27.754 |
| 15 | 4 | 2304 | 15.594 | 15.570 | 15.509–15.933 | 0.654 |

I timed 24 projections per path on Porto and Queue. All 416 calls
including warmups matched GGML byte for byte on 147,456 FP32 values
each. Rocket was unloaded. I kept the model defaults and full
prefill, generation and request figures unchanged.
[Paired comparisons and replay](engine/src/engine/native/bonsai/BALANCE.md)

## T5.35 · Reducing CPU work on the Bonsai 9B prefill gate

I ran the resident M64 K4096 N2304 gate on my ROCK 5B+ with patched
v7.4-rc4, four A76s at 2.4 GHz and Mali and Rocket at 1 GHz.
Giving Mali 768 columns saved 29.35% of elapsed time and 32.76%
of process CPU time over A76 alone. I would try more columns on
Mali. With 192 columns on Rocket I cut the partials to 24 MiB,
but the combination still took longer than the CPU control.

| Path | Mali columns | Rocket columns | Rocket partials | Mean wall ms | Wall range ms | Mean CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · packed A76 | 0 | 0 | 0 | 15.74 | 15.65–16.11 | 61.74 |
| V · Mali, one row | 2304 | 0 | 0 | 28.81 | 28.17–29.45 | 0.67 |
| D · Mali, two rows | 2304 | 0 | 0 | 19.19 | 19.14–19.24 | 0.66 |
| C · Mali and A76 | 768 | 0 | 0 | 11.12 | 10.70–11.69 | 41.51 |
| R · Rocket chains | 0 | 2304 | 288 MiB | 110.13 | 105.83–114.55 | 165.09 |
| S · Mali then Rocket | 1728 | 576 | 72 MiB | 50.87 | 46.84–55.91 | 42.18 |
| P · Mali with Rocket | 1728 | 576 | 72 MiB | 37.23 | 34.63–39.19 | 42.97 |
| X · Mali with Rocket | 2112 | 192 | 24 MiB | 19.83 | 17.95–22.71 | 24.36 |

I kept eight runs per path across Porto and Queue. All 80 calls
including warmups matched GGML byte for byte on all 147,456 FP32
values. These are isolated projection timings. I kept full prefill,
generation and request results unchanged.
[Setup, measurements and replay](engine/src/engine/native/bonsai/SHARE.md)

## T5.35 · Tracing the resident Bonsai 9B prefill gate

On my ROCK 5B+ with the patched v7.4-rc4 tracing build, the mean
time from first kick to last IRQ fell from 988 to 575 µs per Rocket
job with hardware chains. Queue time averaged 126 and 123 µs.
The caller resumed 4 µs after the finished fence at the median
on both paths. I would keep chains for Rocket and the faster A76
path for this gate.

| M64 K4096 N2304, mean ms | Events off | Events on |
| --- | ---: | ---: |
| Four A76 at 2.4 GHz | 15.81 | 15.45 |
| Grouped at 1 GHz | 149.06 | 152.44 |
| Chained at 1 GHz | 123.80 | 131.40 |
| Grouped with worker clocks | 149.29 | 149.18 |
| Chained with worker clocks | 123.85 | 129.90 |

I timed eight projections per cell across Porto and Queue. Chains
saved 17.14–26.26 ms per traced pair without worker clocks. All
100 projections including warmups matched GGML on every one of
147,456 FP32 values. I ran events off first, so the difference
between passes includes any drift. Full prefill, generation and
request figures stay unchanged.
[Trace, spread and matching checks](engine/src/engine/native/bonsai/DENSE-TRACE.md)

## T5.35 · Hardware chains cut the Rocket gate time by 13.30%

On my ROCK 5B+ running the patched v7.4-rc4 kernel I kept 192 submits
and 1,536 tasks per resident Bonsai 9B prefill gate (M64 K4096 N2304).
At 1 GHz, Rocket averaged 120.50 ms grouped and 104.47 ms chained.
Interrupts dropped from 1,536 to 192. With worker clocks enabled I
measured 120.88 and 108.35 ms. The four A76 cores at 2.4 GHz took
15.51 ms. I used eight timed pairs across Porto and Queue. All 147,456
FP32 values matched GGML byte for byte on every run. I prefer chains
for this Rocket test. The full model paths and the prefill, generation
and request figures stay unchanged.
[Measurements, spread and replay](engine/src/engine/native/bonsai/CHAIN.md)

## T13(a) · I matched 2,000 Rocket jobs across two observers

On a separate v7.4-rc4 tracing build for the ROCK 5B+, I timed
serialized INT4 jobs (M4 K1792 N1024) with the NPU at 1 GHz.
Hard IRQ to finished fence took a median 4.375 µs with N4C and
4 µs in tracefs. I matched the caller events for every job.
All 4,096 outputs matched the CPU before and after the loop.
I will keep the observers separate for short intervals. This
test leaves prefill, generation and request timings unchanged.
I verified the return to S104-P and removed the tracing slot.
[Setup, measurements and limits](kernel/TILE-TRACE.md)

## T5.35 · I kept the 64-wide Mali gate and the global barrier

On my ROCK 5B+ running S104-P I timed the Bonsai 9B prefill gate
(M64 K4096 N2304) on Porto and Queue. Across eight timed runs per
path, A76 at 2.4 GHz averaged 14.68 ms. Mali at 1 GHz took 29.68,
28.93 and 28.98 ms at widths 32, 64 and 128. A buffer barrier at
64 gave 28.90 ms. All 147,456 FP32 values matched GGML byte for byte.
I ran without Rocket. I kept the full prefill and decode paths
unchanged and have no new request timings.
[Paired measurements and limits](engine/src/engine/native/bonsai/GROUPS.md)

### I kept both scales and all four dot lanes

I checked [five synthetic products](engine/src/engine/native/bonsai/BOUNDARY.md)
against GGML on A76. Two inputs with identical half sums produced
0 and 1 because the lanes round independently. I ruled out merging
the lanes into a single integer per half. This CPU check adds no
timing data and leaves the model paths unchanged.

### Contiguous accumulators cut 19.69 ms from the 9B gate

I kept packed A76 as the gate control. On the same ROCK 5B+ configuration
and inputs described below, I measured 15.76 ms on A76, 29.83 ms on
Mali, 143.59 ms on Rocket direct, 140.82 ms with four columns per
vector and 123.89 ms with contiguous state. With worker clocks enabled
the three Rocket means were 143.57, 139.68 and 123.75 ms. Each mean
covers eight timed projections. All 147,456 FP32 values matched GGML
byte for byte. I kept the model paths unchanged for prefill and decode.
[Gate data and method](engine/src/engine/native/bonsai/LANES.md)

### Copying Bonsai partials slowed down every pair

On my ROCK 5B+ I timed the 9B prefill gate slice, M64 K4096 N2304,
on Porto and Queue. Across eight timed runs per path, packed A76
averaged 14.77 ms, Mali 29.21 ms, Rocket direct 145.18 ms and Rocket
with a copy 190.06 ms. Running both reductions for diagnosis took
306.62 ms with immediate RAM reads and 667.78 ms with cache pressure.
All 147,456 FP32 values matched GGML byte for byte. I used CPUs 4–7
at 2.4 GHz and Mali and NPU at 1 GHz. I kept direct reads. Full prefill, generation and request figures
remain unchanged. [Measurements and method](engine/src/engine/native/bonsai/MEMORY.md)

## T5.34 · Ternary Bonsai on A76 and Mali

I measured **13.78 s on 9B** and **46.19 s on 27B** for 64 input
tokens and 16 decode steps on a ROCK 5B+. In the same runs, my
packed CPU path took 14.73 s and 50.01 s. Mali handled part of
the feed-forward work during prefill. The CPU generated tokens at
3.31 and 1.05 steps/s. I checked the logits byte for byte against
stock llama.cpp. The graph still uses llama.cpp.

| Model | Packed CPU prefill s | Hybrid prefill s | Hybrid decode s | Combined reduction vs packed CPU |
| --- | ---: | ---: | ---: | ---: |
| 9B | 9.896 | 8.944 | 4.837 | 6.45% |
| 27B | 34.807 | 30.999 | 15.195 | 7.63% |

I ran four requests per policy on 9B and two on 27B. This prototype
keeps additional CPU and GPU copies of the weights it uses. Timings
exclude setup. On the same 9B gate slice, A76 took 14.64 ms, Vulkan
28.74 ms and Rocket 152.21 ms. I kept Rocket out of these full graph
runs. My Q2_0 layout preserves four sums per activation scale and
produces 288 MiB of partial outputs on that slice.

I [timed the same slice again](engine/src/engine/native/bonsai/PROFILE.md).
Of 151.75 ms on average, I spent 1.15 ms submitting jobs, 70.62 ms
waiting for output buffers and 66.61 ms reconstructing the result
on A76. A76 alone averaged 14.80 ms for the whole slice. All three
paths matched GGML byte for byte.

[Full results and reproduction](engine/src/engine/native/bonsai/PANELS.md) ·
[Runtime study and Linux driver assessment](kernel/RUNTIME.md)

### CPU comparison

I timed the following CPU runs separately. The 27B stock result comes
from the earlier session. H is my earlier prefill kernel. P uses the
packed layout during prefill and decode.

| Model and policy | Prefill s | 16 decode steps s | Decode steps/s | Combined s |
| --- | ---: | ---: | ---: | ---: |
| 9B S, stock | 16.511 | 5.146 | 3.109 | 21.657 |
| 9B H, earlier prefill | 10.356 | 5.171 | 3.094 | 15.528 |
| 9B P, packed | 9.924 | 4.849 | 3.300 | 14.773 |
| 27B S, earlier stock run | 58.634 | 16.513 | 0.969 | 75.147 |
| 27B H, earlier prefill kernel retested | 36.056 | 16.307 | 0.981 | 52.363 |
| 27B P, packed | 34.829 | 15.240 | 1.050 | 50.069 |

## T5.33 · Overlapping three Inkling experts

I ran the 109-row expert on Rocket while the A76 cores handled the
other two. The fastest hybrid took 10.55 ms, down from 14.39 ms in
series with the same three CPU workers. Four A76 cores alone finished
in 9.70 ms and beat that hybrid in 29 of 30 rounds. I kept the CPU
default. These are resident gate/up times for one prefill group on
one ROCK 5B+. All 744 expert outputs matched GGML byte for byte,
including warm-up. [Timing records and weight costs](engine/src/engine/native/placement/CONCURRENT.md)

With nine blocks per call, replacing one CPU pack added 30.73 ms
of setup and 4,743,168 bytes of required weights and scales. With
three blocks the increases were 20.96 ms and 4,939,776 bytes.
In the table, Rocket includes A76 reduction. Overlap measures the
intersection of the two branches on the host. Mali ran no inference.


| Mode | Blocks × CPU workers | Median ms | p95 ms | Prep ms | CPU ms | Rocket ms | Overlap ms | Join ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | A76 per expert | 9.739 | 10.745 | 0.357 | 9.383 | 0.000 | 0.000 | 0.000 |
| C | A76 fixed columns | 9.704 | 10.147 | 0.354 | 9.350 | 0.000 | 0.000 | 0.000 |
| L | Serial 9 × 4 | 12.877 | 13.606 | 0.351 | 4.493 | 7.866 | 0.000 | 0.000 |
| P | Concurrent 9 × 4 | 10.840 | 12.212 | 0.340 | 5.249 | 7.835 | 2.490 | 5.136 |
| S | Serial 3 × 4 | 12.753 | 16.390 | 0.361 | 4.500 | 7.773 | 0.000 | 0.000 |
| T | Concurrent 3 × 4 | 11.200 | 11.940 | 0.351 | 5.551 | 7.988 | 2.658 | 5.230 |
| E | Serial 9 × 3 | 14.393 | 15.391 | 0.362 | 5.945 | 7.942 | 0.000 | 0.000 |
| F | Concurrent 9 × 3 | 10.555 | 11.957 | 0.396 | 9.618 | 8.683 | 8.493 | 0.546 |

## T5.32 · Inkling K256 accumulation

[How I kept the original rounding](engine/src/engine/native/placement/ACCUMULATE.md) ·
I moved the integer sums for eight groups into each K256 NPU task.
Median time for one gate/up projection fell from 26.18 to 7.66 ms
against T5.31 on the same boot. Packed A76 still won at 5.07 ms.
I kept the CPU default.

I tested 109 rows with resident weights on a ROCK 5B+. CPU 4–7 ran
at 2.4 GHz and Rocket at 1 GHz. Every output matched GGML bit for bit.
Each row covers 12 timed calls after warm-up. These are prefill
projection timings. I did not measure full requests or decode here.


| Mode | Work | Submissions | Tasks | Min ms | Median ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 0 | 5.043 | 5.066 | 5.523 |
| B | T5.31, K32 | 27 | 216 | 21.262 | 26.182 | 27.494 |
| D | K256, one block per call | 27 | 54 | 6.292 | 8.389 | 9.156 |
| S | K256, three blocks per call | 9 | 54 | 6.472 | 7.876 | 8.651 |
| L | K256, nine blocks per call | 3 | 54 | 6.738 | 7.658 | 8.271 |

## T5.31 · Faster Inkling gate/up on Rocket

[Measurements and source](engine/src/engine/native/placement/BUNDLED.md) ·
I cut the median time for one routed expert from 54.06 to 26.80 ms
by submitting eight tasks together and reading the output in place.
Packed A76 took 5.51 ms. I kept the CPU default.

I tested 109 rows on the ROCK 5B+ with resident weights, A76 cores
4–7 at 2.4 GHz and Rocket at 1 GHz. Every output matched the GGML
fixture bit for bit. Each row covers 12 timed calls after warm-up.
Submissions count all three NPU cores per call. This measures a
prefill projection. Full-model prefill and decode figures below
are unchanged.


| Mode | Work | Submissions | Min ms | Median ms | Max ms |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Packed A76 | 0 | 5.476 | 5.510 | 5.616 |
| R | Rocket single group | 216 | 50.453 | 54.063 | 56.614 |
| G | Rocket eight groups, copied | 27 | 40.202 | 41.950 | 43.636 |
| B | Rocket eight groups, native | 27 | 22.559 | 26.797 | 28.042 |
| T | Rocket 24 groups, native | 9 | 25.482 | 27.485 | 29.015 |

## Project status · 19 December 2026 · T5.30 · Inkling

[Inkling 2 Mini on four texts](engine/src/engine/native/inkling/PLACEMENT.md) ·
I added an optional Vulkan split to the native graph. It changed
prefill time by less than 0.05% against the A76 engine. I kept the
CPU default. Every checked logit matched llama.cpp bit for bit.

| Held-out text | 128-token prefill, A76 / hybrid / llama.cpp (s) | Decode, A76 / hybrid / llama.cpp (ms per step) |
| --- | ---: | ---: |
| Chart | 17.965 / 17.967 / 27.238 | 322.82 / 322.72 / 311.89 |
| Garden | 17.890 / 17.896 / 27.213 | 322.82 / 322.76 / 312.72 |

Two resident runs per mode, eight decode steps. The CPU engine
accounts for the shorter prefill. llama.cpp still decoded faster.

[Same expert on all three devices](engine/src/engine/native/placement/SAME.md) ·
For 109 rows of Inkling gate/up I measured 5.52 ms on packed A76,
31.53 ms on Mali and 53.87 ms with Rocket and ARM reduction.
All outputs matched GGML bit for bit. On three experts, packed A76
took 10.43 ms and the concurrent three-device path took 74.50 ms.

[Inkling expert split](engine/src/engine/native/placement/GATE.md) ·
On a pair of experts, assigning 1,024 columns to Mali reduced median
time from 7.632 to 6.824 ms. I kept activation on CPU. This is a
projection benchmark. [With an existing queue and packed CPU weights](engine/src/engine/native/placement/REUSE.md),
a hit saved 0.81 ms and a refill cost 1.21 ms. I kept one-off work on CPU.

[Inkling trace](engine/src/engine/native/placement/PROBE.md) · I measured
136.11 ms per step in the combined gate/up projection across all
expert visits on A76. The first Vulkan activation shader changed 8,932
of 9,216 floats, so I kept the activation on CPU.
[H0 timing replay](engine/src/engine/native/placement/README.md) ·
[Development plan](docs/decisions/shared-memory.md) ·
[Placement checks](engine/src/engine/native/placement/decision.md).

| Workload | What I use | Best evidence so far |
| --- | --- | --- |
| [Qwen3.5-4B](#qwen35-4b) | Resident HTTP service, W4A8 with Rocket | 24.48 s vs 52.50 s on CPU for 512 input and 129 generated tokens. Model formats differ. |
| [lxask](#lxask) | Resident Round 4 Q4_K_M on four A76s | 953 ms per short request on average in T5.19. K512 decode trails CPU. The small K64 gain varied by prompt. |
| [Inkling 2 Mini](#inkling-2-mini) | Unsloth UD-IQ3_XXS text graph | Up to 3.095 tokens/s on four A76s over 96 steps. An earlier run including A55s and Mali reached 3.180. |
| [Gemma 3 4B IT](#gemma-3-4b-it) | Experimental loader and CPU weight checks | I rejected both tested W4 variants for deployment. Full NPU inference remains open. |
| [Ternary Bonsai 2 9B](engine/src/engine/native/bonsai/PANELS.md) | Q2_0 on four A76s | Packed run at 3.300 decode steps/s. 14.77 s vs 21.66 s stock for 64 input tokens and 16 steps. |
| [Ternary Bonsai 2.5 27B](engine/src/engine/native/bonsai/PANELS.md) | Q2_0 on four A76s | Packed run at 1.050 steps/s. 50.07 s vs 52.36 s with my earlier kernel in the same process. |

I measured complete HTTP streams for Qwen, local command suggestions
for lxask and forward passes for Inkling. Compare rows within a test.
For the source revisions and limitations see [project status](STATUS.md),
[components](components.yaml) and the [upstream review](kernel/PENDING.md).

## lxask

[Latest test with Rocket during decode](#t528--rocket-during-prefill-and-decode)

I keep the model and KV cache in memory. The [adapter](engine/src/engine/native/lxask/README.md)
uses llama.cpp for the Qwen2 graph, tokenizer and sampler. It prints a
suggestion without executing it. I pin inference to CPUs 4–7.

| Resident workload | CPU | Fastest hybrid | Change in mean completion time |
| --- | ---: | ---: | ---: |
| [T5.18 · output head during generation](engine/src/engine/native/lxask/README.md) | 954.64 ms | 968.48 ms | +1.45% |
| [T5.19 · intermediate projections](engine/src/engine/native/lxask/MIDDLE.md) | 952.97 ms | 972.48 ms | +2.05% |
| [T5.20 · wider tasks](engine/src/engine/native/lxask/WIDE.md) | 953.45 ms | 960.30 ms | +0.72% |
| [T5.21 · direct reduction](engine/src/engine/native/lxask/STREAM.md) | 1,696.86 ms | 1,713.10 ms | +0.96% |
| [T5.22 · tiled reduction](engine/src/engine/native/lxask/TILES.md) | 1,711.32 ms | 1,713.80 ms | +0.14% |
| [T5.23 · paired sums](engine/src/engine/native/lxask/FOLD.md) | 1,713.79 ms | 1,722.44 ms | +0.51% |
| [T5.24 · Mali launch timing](engine/src/engine/native/lxask/FENCE.md) | 1,711.35 ms | 1,718.97 ms | +0.45% |
| [T5.25 · column split](engine/src/engine/native/lxask/COLUMNS.md) | 1,704.31 ms | 1,715.55 ms | +0.66% |
| [T5.26 · GGML workers](engine/src/engine/native/lxask/TEAM.md) | 1,710.97 ms | 1,713.17 ms | +0.13% |
| [T5.27 · native partials](engine/src/engine/native/lxask/PLANES32.md) | 1,709.42 ms | 1,711.18 ms | +0.10% |

T5.18–20 used five short questions. T5.21–27 used two questions
with 64 uncached prompt tokens. In the latter tests I split work
during **prefill** and kept **decode** on the CPU. I measured
17.216 steps/s in [two T5.21 CPU requests](engine/src/engine/native/lxask/stream/measurements.json)
and 16.775 in [four T5.27 CPU requests](engine/src/engine/native/lxask/planes32/measurements.json).
I divide all steps after the first token, including the end marker,
by their combined elapsed time. These short replies give a noisy rate.

In **T5.18** I also tested hybrid decode. Of 151,936 output rows,
the A76s handled 143,360, Mali 8,192 and Rocket 384. Each Rocket
tile used one eighth of its input slots. I measured **16.69 steps/s
on CPU and 16.39 with all three devices**. I counted 136 Mali
dispatches and 816 Rocket submissions containing 39,168 tasks.

<details>
<summary>Short requests · all five questions, first token, decode and grouped throughput</summary>

**T5.18.** Mean first token took 283.38 ms on CPU and 285.28 ms
on the hybrid path. Each pass matched all 68 predictions and
10,331,648 logits bit for bit. [Measurements](engine/src/engine/native/lxask/measurements.json)

| Request | CPU, ms | CPU + Mali + Rocket, ms |
| --- | ---: | ---: |
| Current date | 596.48 | 588.63 |
| Disk space | 752.47 | 771.61 |
| Top five processes by memory, in Italian | 1,785.63 | 1,819.21 |
| Kernel version | 738.26 | 746.81 |
| Line count, in Italian | 900.36 | 916.16 |
| Mean | 954.64 | 968.48 |

**T5.19.** Mean first token took 284.79 and 307.70 ms. Decode used
the same CPU code on both paths at 16.76 and 16.85 steps/s.
[Measurements](engine/src/engine/native/lxask/middle/measurements.json)

| Resident request | CPU, ms | Hybrid, ms |
| --- | ---: | ---: |
| Date | 584.65 | 611.28 |
| Disk space | 759.89 | 775.35 |
| Top five processes by memory | 1,776.55 | 1,800.01 |
| Kernel version | 743.68 | 752.59 |
| Line count | 900.08 | 923.18 |
| Mean | 952.97 | 972.48 |

**T5.20.** I cut Rocket submissions per intermediate projection
from 15 to three. Four grouped requests reached 1.93 requests/s
on CPU and 1.84 on the hybrid path.

| Resident test | llama.cpp | Wide split | Latency change |
| --- | ---: | ---: | ---: |
| Five serial requests, mean first token | 284.87 ms | 297.54 ms | +4.45% |
| Five serial requests, mean completion | 953.45 ms | 960.30 ms | +0.72% |
| Four grouped requests, last completion | 2,072.21 ms | 2,173.54 ms | +4.89% |

</details>

<details>
<summary>T5.21–26 · complete request measurements by variant</summary>

Mode letters are local to each test. Follow each heading for the device assignment and timing boundaries.

**[T5.21](engine/src/engine/native/lxask/STREAM.md)**

| Launch | Real rows | Prefill ms | Completion ms | vs. CPU | Rocket GMAC/s | Exposed wait ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 0 | 1,289.54 | 1,696.86 | — | — | — |
| At up | 4 | 1,294.97 | 1,713.10 | +0.96% | 3.98 | 0.10 |
| At gate | 4 | 1,295.93 | 1,725.78 | +1.70% | 3.64 | 0.11 |
| At gate | 8 | 1,304.31 | 1,716.81 | +1.18% | 4.00 | 0.13 |
| At gate | 16 | 1,311.66 | 1,721.94 | +1.48% | 4.49 | 0.12 |
| At gate | 32 | 1,340.58 | 1,758.73 | +3.65% | 5.87 | 46.01 |
| At gate | 64 | 1,434.79 | 1,846.90 | +8.84% | 6.47 | 158.40 |

**[T5.22](engine/src/engine/native/lxask/TILES.md)**

| Mode | Rows | Date ms | Kernel ms | Mean ms | vs. C | vs. stock | Prefill ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 1,651.18 | 1,771.46 | 1,711.32 | +0.00% | +2.40% | 1,293.36 |
| D | 16 | 1,672.76 | 1,790.20 | 1,731.48 | +1.18% | +3.60% | 1,317.63 |
| T | 16 | 1,664.15 | 1,790.17 | 1,727.16 | +0.93% | +3.34% | 1,303.77 |
| S | 16 | 1,648.81 | 1,778.78 | 1,713.80 | +0.14% | +2.54% | 1,299.62 |
| P | 64 | 1,790.26 | 1,906.39 | 1,848.33 | +8.01% | +10.59% | 1,426.72 |
| Q | 64 | 1,735.66 | 1,849.88 | 1,792.77 | +4.76% | +7.27% | 1,367.13 |
| R | 64 | 1,711.19 | 1,845.25 | 1,778.22 | +3.91% | +6.40% | 1,356.21 |

**[T5.23](engine/src/engine/native/lxask/FOLD.md)**

| Mode | Mean ms | Range ms | vs. C | vs. stock | Prefill ms | Provider ms | Exposed wait ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,713.79 | 1,646.72–1,780.59 | +0.00% | +2.48% | 1,292.22 | — | — |
| T | 1,724.62 | 1,650.46–1,790.30 | +0.63% | +3.13% | 1,307.67 | 76.85 | 5.23 |
| S | 1,722.44 | 1,662.11–1,789.02 | +0.51% | +3.00% | 1,305.52 | 75.86 | 3.40 |
| F | 1,728.05 | 1,654.28–1,786.25 | +0.83% | +3.33% | 1,308.95 | 72.93 | 1.80 |
| A | 1,725.97 | 1,660.35–1,791.88 | +0.71% | +3.21% | 1,313.88 | 41.53 | 10.29 |
| B | 1,731.20 | 1,666.81–1,789.06 | +1.02% | +3.52% | 1,311.71 | 39.78 | 9.14 |
| D | 1,725.62 | 1,653.78–1,786.24 | +0.69% | +3.19% | 1,306.57 | 37.38 | 5.80 |

**[T5.24](engine/src/engine/native/lxask/FENCE.md)**

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Provider ms | Exposed wait ms | Mali ms | Window ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,711.35 | +0.00% | +2.35% | 1,294.38 | — | — | — | — |
| S | 1,720.24 | +0.52% | +2.89% | 1,305.30 | 75.44 | 4.90 | 48.25 | 55.22 |
| F | 1,718.97 | +0.45% | +2.81% | 1,304.31 | 72.58 | 0.67 | 47.91 | 46.31 |
| V | 1,726.49 | +0.88% | +3.26% | 1,301.45 | 66.73 | 1.24 | 47.86 | 47.55 |
| G | 1,735.84 | +1.43% | +3.82% | 1,316.67 | 69.82 | 0.12 | 44.64 | 14.66 |
| H | 1,725.15 | +0.81% | +3.18% | 1,310.32 | 67.91 | 0.12 | 43.47 | 10.53 |
| J | 1,728.28 | +0.99% | +3.37% | 1,308.53 | 61.79 | 0.12 | 44.07 | 9.86 |
| A | 1,724.92 | +0.79% | +3.16% | 1,308.90 | 38.99 | 8.74 | 40.89 | 14.21 |
| B | 1,728.71 | +1.01% | +3.39% | 1,311.68 | 38.98 | 8.57 | 41.10 | 10.00 |
| D | 1,719.80 | +0.49% | +2.86% | 1,299.26 | 30.31 | 3.04 | 41.29 | 10.01 |

**[T5.25](engine/src/engine/native/lxask/COLUMNS.md)**

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Date runs ms | Kernel runs ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,704.31 | +0.00% | +1.17% | 1,292.56 | 1,648.03, 1,644.99 | 1,762.88, 1,761.35 |
| P | 1,713.78 | +0.56% | +1.73% | 1,291.36 | 1,657.74, 1,644.38 | 1,765.60, 1,787.41 |
| M | 1,717.24 | +0.76% | +1.94% | 1,298.95 | 1,664.61, 1,655.00 | 1,773.25, 1,776.11 |
| N | 1,715.55 | +0.66% | +1.84% | 1,300.42 | 1,662.24, 1,654.59 | 1,769.84, 1,775.53 |
| U | 1,724.79 | +1.20% | +2.39% | 1,302.52 | 1,660.30, 1,665.94 | 1,786.18, 1,786.75 |
| X | 1,757.40 | +3.11% | +4.32% | 1,338.90 | 1,691.61, 1,695.17 | 1,813.02, 1,829.79 |
| Y | 1,717.26 | +0.76% | +1.94% | 1,303.09 | 1,661.09, 1,657.35 | 1,781.37, 1,769.23 |
| Z | 1,738.01 | +1.98% | +3.17% | 1,322.82 | 1,676.57, 1,685.51 | 1,793.53, 1,796.43 |

**[T5.26](engine/src/engine/native/lxask/TEAM.md)**

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Date runs ms | Kernel runs ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,710.97 | +0.00% | +1.54% | 1,294.91 | 1,653.11, 1,645.12 | 1,772.71, 1,772.95 |
| P | 1,712.68 | +0.10% | +1.65% | 1,296.09 | 1,654.84, 1,653.70 | 1,772.79, 1,769.40 |
| M | 1,729.25 | +1.07% | +2.63% | 1,310.22 | 1,681.26, 1,656.46 | 1,783.03, 1,796.26 |
| N | 1,714.64 | +0.21% | +1.76% | 1,298.41 | 1,652.19, 1,649.58 | 1,779.95, 1,776.83 |
| D | 1,713.17 | +0.13% | +1.67% | 1,296.03 | 1,654.28, 1,662.94 | 1,763.30, 1,772.15 |
| R | 1,714.02 | +0.18% | +1.73% | 1,298.42 | 1,654.78, 1,663.15 | 1,769.15, 1,769.00 |
| G | 1,725.08 | +0.82% | +2.38% | 1,302.19 | 1,666.51, 1,661.26 | 1,795.82, 1,776.73 |
| Y | 1,725.11 | +0.83% | +2.38% | 1,311.80 | 1,665.32, 1,670.71 | 1,781.69, 1,782.73 |
| B | 1,713.60 | +0.15% | +1.70% | 1,300.10 | 1,653.98, 1,657.24 | 1,766.96, 1,776.22 |

</details>

### T5.27 decision

I kept the A76s at 2.4 GHz and both accelerators at 1 GHz. Mali
stayed idle in this experiment. Rocket handled 4,608 output channels
of the up projection in blocks 0, 13 and 26. The selector chose CPU
for all three blocks. The fastest hybrid trailed CPU by 1.76 ms.
Four requests per variant cannot resolve such a small gap reliably.

At 32 rows, compact minima and scale differences reduced K64
reduction time by **15.2%**, from 8.90 to 7.55 ms across three
blocks. The blocks still took 143.21 ms against 141.86 ms on CPU.
K32 eliminated repeated dots on ARM but doubled partial output from
13.5 to 27 MiB per projection. The longest Rocket window covered
1.88% of prefill including host work. I have no hardware utilization
measurement.

I checked 306 token IDs and 46,492,416 float32 logits bit for bit
against unmodified llama.cpp. I counted 333 submissions, 12,960 tasks
and the same interrupt delta, excluding separate qualification jobs.

<details>
<summary>T5.27 · all variants, held-out question, layer times, accelerator windows and quantization errors</summary>

I measured 1,683.76 ms with unmodified llama.cpp on a separate boot.
C is the same-boot CPU control. I chose H using the date question
and froze it before asking for the kernel version. H selected CPU
for every tested block. All times below are in milliseconds unless marked.

**Variants**

| Mode | Rows | Partial width | CPU work after the fence |
| --- | ---: | ---: | --- |
| C | 0 | — | CPU control, hook off |
| P | 0 | — | CPU control with layer timers |
| D | 32 | 64 | Recompute odd dots as in T5.26 |
| R | 32 | 64 | D with precomputed scale differences and compact minima |
| M | 32 | 32 | Read both dots and apply original scale and minimum arithmetic |
| N | 32 | 32 | M with compact minima |
| G | 32 | 32 | N with an 8 KiB staging buffer per thread |
| Y | 64 | 32 | N across all rows |
| B | 16 | 32 | N across one quarter of the rows |

**Resident requests**

| Mode | Mean ms | vs. C | vs. stock | Prefill ms | Date runs ms | Kernel runs ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,709.42 | +0.00% | +1.52% | 1,291.40 | 1,651.82, 1,654.10 | 1,764.49, 1,767.26 |
| P | 1,711.54 | +0.12% | +1.65% | 1,292.51 | 1,649.11, 1,647.06 | 1,781.99, 1,767.99 |
| M | 1,717.40 | +0.47% | +2.00% | 1,304.06 | 1,651.33, 1,670.02 | 1,778.56, 1,769.69 |
| N | 1,718.32 | +0.52% | +2.05% | 1,303.59 | 1,668.47, 1,660.12 | 1,771.20, 1,773.49 |
| D | 1,711.18 | +0.10% | +1.63% | 1,296.39 | 1,648.87, 1,653.00 | 1,771.54, 1,771.31 |
| R | 1,716.08 | +0.39% | +1.92% | 1,294.68 | 1,649.46, 1,671.07 | 1,766.02, 1,777.75 |
| G | 1,713.24 | +0.22% | +1.75% | 1,299.35 | 1,650.53, 1,657.70 | 1,766.19, 1,778.52 |
| Y | 1,727.57 | +1.06% | +2.60% | 1,306.38 | 1,663.45, 1,665.68 | 1,785.81, 1,795.34 |
| B | 1,717.00 | +0.44% | +1.97% | 1,298.42 | 1,658.44, 1,649.01 | 1,775.66, 1,784.90 |

**Held-out question**

| Mode | Run 1 ms | Run 2 ms | Mean ms | Prefill ms |
| --- | ---: | ---: | ---: | ---: |
| C | 1,764.49 | 1,767.26 | 1,765.88 | 1,292.70 |
| P | 1,781.99 | 1,767.99 | 1,774.99 | 1,292.70 |
| H | 1,766.09 | 1,766.58 | 1,766.34 | 1,292.95 |

**Three complete blocks combined**

| Mode | Layers ms | vs. P | Gate ms | Up ms | GGML CPU ms | Reduction CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 141.86 | +0.00% | 35.51 | 34.26 | 272.20 | — |
| M | 150.02 | +5.76% | 39.60 | 37.83 | 295.26 | 43.02 |
| N | 149.86 | +5.64% | 40.06 | 37.11 | 291.40 | 39.00 |
| D | 145.12 | +2.30% | 37.50 | 35.17 | 278.25 | 32.39 |
| R | 143.21 | +0.96% | 37.07 | 33.61 | 274.04 | 28.14 |
| G | 147.38 | +3.89% | 39.42 | 35.56 | 285.89 | 34.78 |
| Y | 155.17 | +9.38% | 40.56 | 42.42 | 317.27 | 97.54 |
| B | 146.82 | +3.50% | 38.02 | 36.61 | 286.46 | 23.73 |

**Block times by prompt, date / kernel**

| Mode | 0 | 13 | 26 |
| --- | ---: | ---: | ---: |
| P | 47.64 / 47.04 | 46.74 / 47.97 | 47.52 / 46.80 |
| M | 50.66 / 49.75 | 49.85 / 49.23 | 50.30 / 50.25 |
| N | 50.54 / 50.82 | 49.75 / 49.01 | 50.00 / 49.59 |
| D | 48.70 / 48.83 | 47.63 / 48.45 | 48.59 / 48.05 |
| R | 48.26 / 48.30 | 47.30 / 46.98 | 47.90 / 47.68 |
| G | 49.13 / 49.95 | 48.35 / 48.66 | 49.71 / 48.95 |
| Y | 52.52 / 52.38 | 50.84 / 51.10 | 51.99 / 51.50 |
| B | 49.33 / 49.11 | 48.56 / 48.61 | 49.30 / 48.74 |

**Accelerator timings**

| Mode | Provider ms | Exposed wait ms | Team reduction ms | Mali ms | Rocket window ms | Window / prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 16.41 | 0.03 | 11.18 | — | 13.86 | 1.06% |
| N | 18.09 | 0.03 | 10.95 | — | 15.30 | 1.17% |
| D | 13.49 | 0.03 | 8.90 | — | 10.92 | 0.84% |
| R | 13.56 | 0.03 | 7.55 | — | 9.60 | 0.74% |
| G | 15.07 | 0.03 | 9.44 | — | 13.30 | 1.02% |
| Y | 26.93 | 0.02 | 25.43 | — | 24.56 | 1.88% |
| B | 12.43 | 0.03 | 6.20 | — | 9.51 | 0.73% |

**Separate symmetric INT8 screen on reconstructed Q4_K weights**

| INT8 group | Planes | Payload at 32 rows | Relative L2 block 0 | Block 13 | Block 26 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 48 | 27 MiB | 0.468% | 0.521% | 0.502% |
| 64 | 24 | 13.5 MiB | 0.533% | 0.585% | 0.580% |
| 128 | 12 | 6.75 MiB | 0.570% | 0.645% | 0.647% |

The screen measures relative L2 error on 9,216 projection values per
block and group size. All three alternatives changed the result.
I excluded them from the timed graph. [Protocol](engine/src/engine/native/lxask/PLANES32.md)
and [raw measurements](engine/src/engine/native/lxask/planes32/measurements.json).

</details>

### T5.28 · Rocket during prefill and decode

I verified exact scaled pair sums inside Rocket during both prefill
and single-token decode. With K512 in both phases, I measured
13.712 decode steps/s and 1,808.76 ms per request against 16.801
and 1,708.80 ms on CPU. The weights for the selected channels grew
eightfold over the K64 INT8 layout. I kept interactive requests on CPU.

I measured 84.71 ms of exposed wait per request with K512 decode
alone. R finished 0.12% ahead of C overall but lost on the kernel
question. Its decode still ran on CPU. I need a repeatable gain
before changing the default.

I used the original Q4_K_M weights. Rocket accumulates a scaled pair
in a single K512 dot. The A76s apply the floating-point scales and
minima. I used 4,608 of 8,960 channels in blocks 0, 13 and 26.
One decode row fills a four-row tile with three zero rows.
[Method and controls](engine/src/engine/native/lxask/PAIRED.md) · [Measurements](engine/src/engine/native/lxask/paired/measurements.json)

| Mode | First 32 fresh rows | Decode |
| --- | --- | --- |
| C | CPU | CPU |
| R | K64 control | CPU |
| A | K512 | CPU |
| D | CPU | K512 |
| F | K512 | K512 |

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

## Inkling 2 Mini

I run the [complete text graph](engine/src/engine/native/inkling/README.md) with the Unsloth
UD-IQ3_XXS checkpoint. I start with 128 tokens of Italian fiction
(Porto) or an English programming task (Queue). The timer covers
forward calls after prefill. It excludes setup, sampling and validation.

| Test | Workers and devices | Steps per run | Porto tokens/s | Queue tokens/s |
| --- | --- | ---: | ---: | ---: |
| [T5.15](engine/src/engine/native/inkling/GENERATION.md) | A76 and A55 | 96 | 3.166 | 3.175 |
| T5.15 | A76, A55 and Mali | 96 | 3.180 | 3.179 |
| [T5.16](engine/src/engine/native/inkling/A76.md) | A76 lean | 192 | 2.999 | 2.960 |
| T5.16 | A76 lean and Mali | 192 | 3.000 | 2.966 |
| [T5.17](engine/src/engine/native/inkling/JOINT.md) | A76 with optimized experts | 96 | 3.095 | 3.068 |
| T5.17 joint run | A76 with optimized experts | 12 | 3.074 | — |
| T5.17 joint run | A76 and Mali | 12 | 3.068 | — |
| T5.17 joint run | A76, Mali and Rocket | 12 | 2.999 | — |

The four-core expert change improved throughput by 1.19% on Porto
and 1.34% on Queue against the paired control. In the short joint
run, Mali handled attention gates and Rocket handled the first
layer's value projection. Adding both increased latency by 2.52%
against optimized A76. The prefill and 12 subsequent logit vectors
matched llama.cpp byte for byte. I have yet to test this split over
a long continuation.

<details>
<summary>Inkling · controls, phase timings, per-run results and device checks</summary>

For earlier tests see [two isolated projections](engine/src/engine/native/inkling/STREAM.md) and
[adaptive execution](engine/src/engine/native/inkling/ADAPTIVE.md).

**T5.15 · 96 steps.** The adaptive CPU policy uses four A76s for
attention, seven workers for experts and six for the output head.
[Run means](engine/src/engine/native/inkling/generation_results.json)

| Prompt | Mode | ms/token | tokens/s | Rate gain over 0 |
| --- | --- | ---: | ---: | ---: |
| Italian | 0 · T5.14 schedule | 322.127 | 3.104 | — |
| Italian | 1 · CPU | 315.877 | 3.166 | 1.98% |
| Italian | 2 · CPU and Mali | 314.503 | 3.180 | 2.42% |
| English | 0 · T5.14 schedule | 322.354 | 3.102 | — |
| English | 1 · CPU | 314.988 | 3.175 | 2.34% |
| English | 2 · CPU and Mali | 314.576 | 3.179 | 2.47% |

**T5.16 · first 96 steps compared across sessions.** Affinity,
worker counts and run conditions changed together.

| Text | Path | Mixed ms/token | A76 ms/token | Change in latency |
|---|---|---:|---:|---:|
| Porto | CPU original | 322.127 | 326.501 | +1.36% |
| Porto | CPU lean | 315.877 | 324.393 | +2.70% |
| Porto | Lean + Mali | 314.503 | 324.070 | +3.04% |
| Queue | CPU original | 322.354 | 330.946 | +2.67% |
| Queue | CPU lean | 314.988 | 328.921 | +4.42% |
| Queue | Lean + Mali | 314.576 | 328.643 | +4.47% |

**T5.16 · 192 steps on A76.** [Individual runs](engine/src/engine/native/inkling/a76_results.json)

| Text | Mode | ms/token | tokens/s | Attention ms | Experts ms | Output ms |
|---|---|---:|---:|---:|---:|---:|
| Porto | 0 CPU original | 335.390 | 2.982 | 113.02 | 189.64 | 18.70 |
| Porto | 1 CPU lean | 333.476 | 2.999 | 112.52 | 189.67 | 18.69 |
| Porto | 2 Lean + Mali | 333.286 | 3.000 | 112.14 | 189.81 | 18.67 |
| Queue | 0 CPU original | 339.639 | 2.944 | 114.68 | 191.80 | 18.85 |
| Queue | 1 CPU lean | 337.809 | 2.960 | 114.32 | 191.80 | 18.85 |
| Queue | 2 Lean + Mali | 337.181 | 2.966 | 113.43 | 191.96 | 18.86 |

**T5.17 · 96 steps per run, two runs per mode and prompt.**
[Individual runs](engine/src/engine/native/inkling/joint_results.json)

| Prompt | Control ms/token | New ms/token | MoE before → after, ms | New tokens/s | Speed gain |
|---|---:|---:|---:|---:|---:|
| Porto | 326.980 | 323.133 | 190.658 → 186.626 | 3.095 | 1.19% |
| Queue | 330.285 | 325.918 | 191.565 → 187.214 | 3.068 | 1.34% |

**T5.17 · 12 steps on Porto.** Prefill took 18.09 s on CPU.
The two three-device runs used 216 Rocket submissions and 10,368
tasks with matching interrupts. Mali completed 288 dispatches per
device run. Both A76 clusters ran at 2.4 GHz and both accelerators
at 1 GHz. [Device protocol](engine/src/engine/native/inkling/JOINT.md)

| Path | Run 1 ms/token | Run 2 ms/token | Mean ms/token | Tokens/s |
|---|---:|---:|---:|---:|
| 0 Previous A76 | 328.234 | 327.864 | 328.049 | 3.048 |
| 1 Optimized A76 | 325.480 | 325.088 | 325.284 | 3.074 |
| 2 Optimized A76 + Mali | 326.698 | 325.209 | 325.954 | 3.068 |
| 3 Optimized A76 + Mali + Rocket | 334.949 | 332.038 | 333.494 | 2.999 |

</details>

## Qwen3.5-4B

I compared a resident llama.cpp Q8_0 CPU service on four A76s with
the W4A8 Rocket service. The formats differ and the answers sometimes
differ too. I report speed and output agreement separately.

In the [same-boot comparison](results/paired-service.md), Rocket
finished first in all 12 pairs with automatic tail selection and
16 output tokens. Each cell below shows independent medians in
seconds over three requests, CPU / Rocket. Matches count identical
response texts. First text means the first nonempty stream fragment.

| Input | First text | After first text | HTTP total | CPU total / Rocket total | Matches |
|---|---:|---:|---:|---:|---:|
| Three distinct 256-token excerpts | 10.620 / 3.527 | 3.623 / 2.226 | 14.251 / 5.740 | 2.48× | 0/3 |
| First 64 tokens repeated four times | 10.627 / 2.664 | 3.622 / 2.185 | 14.249 / 4.852 | 2.94× | 3/3 |
| Same 160-token input, reset | 6.591 / 2.326 | 3.607 / 2.144 | 10.210 / 4.470 | 2.28× | 3/3 |
| Same input, 128 tokens reused | 1.508 / 1.036 | 3.617 / 2.180 | 5.125 / 3.216 | 1.59× | 3/3 |

<details>
<summary>Qwen · warm G1, application requests, caching and quality checks</summary>

**[Original warm run](results/resident-http.md).** G1 has 512 input
tokens and 129 generated tokens. I discarded one warmup, then
measured three requests per backend. Parentheses give the range.

| Client measurement | CPU Q8_0 | Rocket W4A8 |
|---|---:|---:|
| First nonempty text (s) | 21.057 (20.940–21.078) | 5.580 (5.549–5.601) |
| Complete stream (s) | 52.498 (52.470–52.564) | 24.480 (24.317–24.569) |
| Time after first text / 128 (ms) | 245.98 (245.63–246.32) | 147.65 (146.63–148.19) |
| Process CPU time (s) | 199.48 (199.38–199.82) | 22.57 (22.49–22.59) |

CPU finished all seven short requests faster in this original run.

| Case | Input | Output CPU / Rocket | CPU s | Rocket s |
|---|---:|---:|---:|---:|
| Italian | 29 | 9 / 8 | 3.38 | 5.72 |
| Shell suggestion | 30 | 2 / 2 | 1.81 | 4.70 |
| Code | 34 | 6 / 6 | 2.92 | 5.65 |
| Review | 30 | 4 / 4 | 2.29 | 4.83 |
| Summary | 34 | 6 / 8 | 2.91 | 5.93 |
| JSON | 28 | 7 / 16 | 2.78 | 6.35 |
| Conversation | 47 | 4 / 4 | 2.97 | 7.23 |
| Long context | 1,229 | 4 / 4 | 52.48 | 26.42 |

**[Automatic tail selection](results/auto-http.md).** I reused the
same CPU data. The two Rocket policies produced identical text and
token counts on all eight prompts. Five replies also matched CPU.

| Case | Input IDs | First text CPU / auto (s) | Total CPU / auto (s) | Same response |
|---|---:|---:|---:|---|
| Italian | 29 | 1.46 / 1.02 | 3.38 / 2.01 | No |
| Shell | 30 | 1.57 / 1.02 | 1.81 / 1.16 | Yes |
| Code | 34 | 1.71 / 1.02 | 2.92 / 1.75 | Yes |
| Review | 30 | 1.57 / 1.02 | 2.29 / 1.46 | Yes |
| Summary | 34 | 1.71 / 1.03 | 2.91 / 2.03 | No |
| JSON | 28 | 1.33 / 1.00 | 2.78 / 3.22 | No |
| Dialogue | 47 | 2.26 / 1.10 | 2.97 / 1.54 | Yes |
| Long context | 1,229 | 51.70 / 15.87 | 52.48 / 16.32 | Yes |

For local HTTP requests, set `"rocket_batch_tail": "auto"` to
[select the prefill path](results/auto-tail.md) using the tokens
remaining after cache reuse. Omitting the field preserves the original
behavior.

I then tested [partial prompt blocks](results/rocket-tail.md). With
`rocket_batch_tail` enabled, a 30-token shell prompt took 1.15 s
instead of 4.42 s (median of three pairs). I left it off by default.
In a [short-tail sweep](results/tail-sweep.md), batching first won
consistently at seven remaining tokens, including after a full block.
I also checked [live-prefix reuse](results/cache-sweep.md). A 128-token
hit saved 1,119 jobs in each of 24 paired requests.

I compared the same G1 trace with an [independent FP32 reference](results/g1-reference.md).
The top choice matched at 127 of 129 positions. The [live logits](results/live-logits.md)
matched the archived W4A8 trace byte for byte.
All 129 generated tokens [already occur in the G1 prompt](results/conditioning.md).
I use G1 as a regression check and report other workloads separately.
I compared [eight application prompts](results/auto-http.md) and ran a
[same-boot CPU and Rocket comparison](results/paired-service.md) with fixed output lengths.
On [32 fixed windows](results/window-ppl.md) I measured perplexity of
8.59291 with Rocket and a CPU output projection, versus 8.56884 on the open BSP path.

</details>

## Gemma 3 4B IT

I tested the [loader](engine/GEMMA3.md) and measured
[weight reconstruction quality](conversion/gemma-quality.md)
on CPU for 238 projection matrices. Fitted W4 lowered perplexity
relative to direct W4 but lost 52 top-1 hits. In a greedy probe
the final 13 of 16 fitted tokens were identical. I kept direct W4
only as a control. These [conversion tests](conversion/README.md)
do not measure Rocket throughput.

| Weights | Perplexity | Change vs F16 | Top-1 hits |
| --- | ---: | ---: | ---: |
| F16 source | 23.7663 | — | 903 |
| W4 max absolute value divided by seven | 42.1791 | +77.47% | 865 |
| W4 fitted per row | 30.0062 | +26.26% | 813 |

## Reproducibility

I ran ten Qwen requests on a ROCK 5B+ with one model load. I also tested CPU fallback at startup with the accelerator absent.

| Part | State |
|---|---|
| Kernel | 18 patches in `kernel/patches/`, recorded as applied to the plain `v7.4-rc4` tag; see `results/kernel-series.txt` and `docs/guide/kernel-source.md`. The board's kernel configuration is reconstructed from that tree and verified, and the Image, the NPU DTB and the modules built from it are recorded; see `results/kernel-config.txt`, `results/kernel-build.txt` and `docs/guide/kernel-build.md`. |
| Engine | I measured prefill and decode on the RK3588 NPU with an earlier build. The source in `engine/` derives from happyme531's work (AGPL-3.0). I built `mtp_bench` from a clean checkout in an aarch64 Linux container. See `results/engine-build.txt`. On the rebuilt kernel, that binary matched 129/129 reference IDs on the ROCK 5B+. See `results/g1-board.txt`. |
| Model | A 4B Qwen quantized to W4A8, public, Apache-2.0. |
| Service | I checked streamed text, a two-turn chat, live prefix reuse and recovery after a disconnect. See [measurements](results/service-native.txt) and [CPU fallback](results/service-cpu-loopback.txt). |
| Mesa | `rocket` with teflon for int8 convolutional networks. A separate track: the LLM does not go through it. |

The exact repositories and commits are in `components.yaml`. Where a
field says "unverified" I have not checked it yet. It does not mean the
detail is unimportant.

## Where to look

- [lxask CPU request](results/lxask-cpu-request.txt) with the official v1.5.18 binary and model.

- [Rebuild the test initramfs](kernel/README.md#rebuild-the-test-initramfs-offline) and compare the [output hashes](results/initramfs-rebuild.json).

- `STATUS.md`: what is done and what comes next.
- `components.yaml`: components, commits and licenses.
- `kernel/`: the kernel patches and what they apply to.
- `engine/`: the engine source and how to build it.
- `docs/decisions/`: the basic choices, one per file.
- `results/kernel-base.txt`: the `v7.4-rc4` tag commit, the kernel base
  commit, the NPU branch commit, and the distance from the tag. Raw
  output only.
- `results/kernel-series.txt`: the recorded result of applying the patch
  series to the plain `v7.4-rc4` tag. Raw output only.
- `results/kernel-config.txt`: the Rock 5B+ kernel configuration record:
  the fragment, the hashes of the measured and the reconstructed config,
  and the release. Raw output only.
- `results/kernel-build.txt`: the kernel build record: tree, release,
  the digests of the config, of the Image, of the NPU DTB and of the
  module manifest, the module count and the toolchain. Raw output only.
- `results/engine-build.txt`: the clean engine rebuild from this
  repository: source commit, pinned rocket-userspace commit, and the
  sha256 of the binary. Raw output only.
- `results/service-engine-build.txt`: the server engine build record
  (`TARGET=server`): recipe hash, commits, binary sha256, and the
  `serve --help` check in the container. Raw output only.
- `results/service-router-test.txt`: the simulated router test record:
  the mock-backend run of the HTTP API test on `/v1/chat/completions`,
  the transcribed test result and exit code, and the source check. Raw
  output only.
- `results/service-cpu-runtime.txt`: the CPU fallback candidate check on
  the board: the `llama-server` lookup result and the scope of that
  result. Raw output only.
- `results/service-cpu-build.txt`: the CPU fallback build attempt from the
  pinned `llama-cpp-sys-2` dependency: crate source, bytes, sha256 and
  license, the CMake recipe, and the exact configure error that blocks the
  `llama-server` target. Raw output only.
- `docs/guide/kernel-source.md`: how to apply the patches yourself from
  two checkouts, and the base they need.
- `docs/guide/kernel-build.md`: how to reconstruct the verified kernel
  configuration from the recorded tree and build the Image, the NPU DTB
  and the modules from it.
- `packaging/`: empty for now. It will hold packages.

## Start the loopback server

See [service setup](service/README.md) for the systemd user unit and CPU fallback.

On the target, provide the AArch64 server executable and the native safetensors model directory.

    python3 -IB service/run_server.py --binary "$SERVER" --model "$MODEL" --port 8080

Pass `--tune-cache "$CACHE"` to reuse an existing tuning directory. The process runs in the foreground on 127.0.0.1. Set OPEN_RKNPU_API_KEY in the environment if authentication is needed. This command alone does not select the experimental Rocket path.
The guarded board run uses N4G_ROCKET=1 with the adapter, G1 tuning cache,
a monotonic deadline and exclusive access to the accelerator. Prefix reuse requires an explicit request. Keep RK_VALIDATE_IDS unset for user requests because this
test option writes output token IDs to stderr. See results/service-native.txt.

## Licenses

The MIT license in `LICENSE` covers the top-level documents, original service code and original use-case code.
The components keep their own: GPL-2.0 for the kernel patches in
`kernel/`, AGPL-3.0 for the engine in `engine/`, Apache-2.0 for the
model, MIT for Mesa. Check `components.yaml` before reusing anything.
