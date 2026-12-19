# T5.22 · lxask weight layout and readback

I kept CPU inference as the default. At 16 rows, staging finished
2.37 ms ahead of the same-boot CPU control on one question and
7.32 ms behind on the other. The difference in the mean was 0.14%.
No hybrid method beat unmodified resident llama.cpp on average.

## Resident model

| Mode | Rows | Date ms | Kernel ms | Mean ms | vs. C | vs. stock | Prefill ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 0 | 1,651.18 | 1,771.46 | 1,711.32 | +0.00% | +2.40% | 1,293.36 |
| D | 16 | 1,672.76 | 1,790.20 | 1,731.48 | +1.18% | +3.60% | 1,317.63 |
| T | 16 | 1,664.15 | 1,790.17 | 1,727.16 | +0.93% | +3.34% | 1,303.77 |
| S | 16 | 1,648.81 | 1,778.78 | 1,713.80 | +0.14% | +2.54% | 1,299.62 |
| P | 64 | 1,790.26 | 1,906.39 | 1,848.33 | +8.01% | +10.59% | 1,426.72 |
| Q | 64 | 1,735.66 | 1,849.88 | 1,792.77 | +4.76% | +7.27% | 1,367.13 |
| R | 64 | 1,711.19 | 1,845.25 | 1,778.22 | +3.91% | +6.40% | 1,356.21 |

I used the same-boot C control for the paired comparison. Unmodified
llama.cpp on the ordinary boot averaged 1,671.28 ms with the same
A76 affinity, resident model and inputs. It also supplied the reference
logits. The stock run precedes the accelerator run and does not
control for boot or thermal history.

I checked all 17,016,832 logits and 112 token IDs across 14 measured
requests bit for bit. All 150 provider calls, including warmup,
matched GGML across 17,141,760 float outputs.
The 36 mixed projections and 150 isolated calls accounted for
558 submissions and 26,784 tasks. The interrupt delta agreed after
excluding 141,054 qualification jobs. I recorded 236 guard checks
and 30 independent samples at 2.4 GHz on both A76 clusters and
1 GHz on Mali and Rocket. I restricted inference to CPUs 4 through 7.

## Isolated projections

Each cell averages nine trials. The final column shows useful throughput
of the fastest method at that width, including provider overhead.

| Rows | D ms | T ms | S ms | Fastest | GMAC/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 3.61 | 2.30 | 2.33 | T | 12.31 |
| 8 | 5.69 | 2.75 | 2.76 | T | 20.61 |
| 16 | 10.76 | 5.22 | 4.66 | S | 24.29 |
| 32 | 20.01 | 8.33 | 8.49 | T | 27.20 |
| 64 | 40.76 | 19.35 | 17.23 | S | 26.30 |

At 64 rows, staging cut isolated projection time by 57.7%. Mean
reduction time per worker fell from 31.53 to 7.95 ms. Fence wait
changed from 8.30 to 8.56 ms. With the whole graph running, the same
change saved 70.11 ms per response. Across the three projections,
mean worker reduction dropped from 93.85 to 22.85 ms, while fence
wait still took 101.74 ms and submission took 0.15 ms. The provider
delivered 10.45 GMAC/s in the graph versus 26.30 in isolation.
The two tests differ in concurrency and inputs. I cannot assign
the full gap to memory contention.

I saw 5,184 command hits and zero misses in the full requests.
At 16 rows staging left only 0.11 ms of exposed wait. At 64 it left
79.58 ms. I could not establish NPU saturation. I would next compare
32 rows in the full graph with and without concurrent Mali work,
holding the Rocket columns fixed and checking every logit. This
would test whether competing work explains the longer waits.
I would also test ways to reduce output volume before readback.

## What I tested

I kept the three up projections in blocks 0, 13 and 26 and the early
dispatch used in [T5.21](STREAM.md). Rocket computes 4,608 columns and
Mali computes 4,352. The A76s handle gate, the remaining rows and
single-token decode. Each Rocket worker submits all 48 groups together.
I changed how I arrange weights and read back the partial results.

* I unpack Q4_K straight into core, group, channel and lane order.
  Each core receives a contiguous 1,536 × 1,536 byte region per layer.
  The loader checks the provider's tile index before copying. All paths
  use the same resident weights, so this test isolates readback and
  gives no independent timing for the change in loading.
* D reads the synchronized output directly in four-channel vectors.
  T walks panels of 256 output values, one superblock at a time.
  S also copies eight planes into an 8 KiB buffer per worker. T and S
  store and reload the running sums between superblocks.
* I took the idea of core-specific weight partitions from my study of
  Rockchip's RKLLM runtime and its compiled Gemma 3 4B W8A8 programs.
  Their 128-element groups cannot replace the independent 32-element
  Q4_K groups here. I kept each scale, minimum correction, paired
  dot product and floating-point operation in the original order.
  No vendor code or command stream is included.
* At 64 rows the device produces 54 MiB of signed partials for one
  1.125 MiB float result. These are logical sizes. Staging changes the
  CPU access pattern but leaves the device output size unchanged.

## Reproduction and log

Follow the [resident procedure](README.md) with
`LX_SPLIT=tiles bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
Use write with the original libraries, then host and rocket with the
private backend. Host checks all three reductions on simulated first-core
outputs and uses scalar dots with real Mali for the complete requests.
I rebuilt the packaged variant and repeated host on the ordinary boot.
The hardware run used the development build before formatting.

I captured 64 activation rows and the matching CPU up outputs from
the first request. For each width and layer I warmed up once and ran
DTS, TSD and SDT. The timer covers the Rocket provider including host
reduction. It excludes activation quantization, comparison and Mali.
I count one useful multiply-accumulate per input lane. Fence times
include host waiting. They do not measure accelerator utilization.

The [log](tiles/measurements.json) gives width, layer, iteration
(0 is warmup), method, elapsed ms, mean worker submit, fence and
reduction ms, command hits and misses on each micro line.
For full requests I ran CDTSPQR on the date question and RQPSTDC
on the kernel question. C runs llama.cpp with the hook disabled.
D/T/S use 16 rows and P/Q/R use the corresponding methods at 64.
Each request recomputes 64 tokens after a warm prefix. Timing includes
logit capture and sampling. I compared the saved frames afterwards.
The profile fields follow [T5.21](STREAM.md). Two prompts per method
give a paired comparison, with limited evidence for small differences.
