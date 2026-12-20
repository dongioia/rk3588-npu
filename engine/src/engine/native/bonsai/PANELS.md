# Packed Ternary Bonsai on RK3588

I measured complete forward calls on a ROCK 5B+ using the llama.cpp
graph with my private GGML CPU library. The packed path reduced
resident time by 4.86% on 9B and 4.38% on 27B against my previous
prefill kernel. The improvement held on both inputs. I have only
two measurements per policy on 27B.

For 9B the packed runs ranged from 14.755 to 14.785 s. My earlier
kernel took 15.501 to 15.544 s in the same process. On 27B the
corresponding ranges were 50.066 to 50.072 s and 52.337 to 52.388 s.
I report mean times and divide 16 by mean decode time. Neither model
uses the NPU in these full graph runs.

[9B timings](graph9.txt) · [27B timings](graph27.txt)

| Model and policy | Prefill s | 16 decode steps s | Decode steps/s | Combined s |
| --- | ---: | ---: | ---: | ---: |
| 9B S, stock | 16.511 | 5.146 | 3.109 | 21.657 |
| 9B H, earlier prefill | 10.356 | 5.171 | 3.094 | 15.528 |
| 9B P, packed | 9.924 | 4.849 | 3.300 | 14.773 |
| 27B S, earlier stock run | 58.634 | 16.513 | 0.969 | 75.147 |
| 27B H, earlier prefill kernel retested | 36.056 | 16.307 | 0.981 | 52.363 |
| 27B P, packed | 34.829 | 15.240 | 1.050 | 50.069 |

## Resident model protocol

I kept the original PrismML base models and the GGML graph used in
[the earlier test](README.md). I used 64 prompt tokens and 16 single
token calls from each of two texts. I checked every float of the last
prefill logits and all 16 decode vectors against a stock oracle, plus
each greedy token. I measured forward time. I excluded loading, the
initial weight conversion, sampling, cache clearing and validation.
The stock S run uses unmodified llama.cpp. H uses the earlier four-row
kernel for prefill and the original decode. P reuses the reordered
codes in both phases.

For the first 9B run I measured HPPH on Porto and PHHP on Queue after
warming up. I generated a new S reference on the same board. The 27B
run uses HP and PH and the earlier stock reference, whose hash I
verified before starting. Its S times are historical. The comparison
between H and P uses the same process for each model.

## What changed in Q2_0

Each 18-byte block stores a half-precision scale and 64 two-bit codes.
I transpose the fields so a byte holds positions j, j+16, j+32 and
j+48. The inner loop can extract four consecutive vectors using
shifts and masks. I keep all four codes, both Q8_0 scales, the four
SDOT lanes and the reference reduction order. The model file stays
unchanged.

The scalar packer took 9.20 s for 201 matrices on the 9B. I then
replaced it with a NEON table lookup and two sets of bit swaps. On the
captured 2,654,208-byte slice, the two initializers produced identical
bytes. One pass took 14.99 ms for the scalar loop and 0.87 ms for
NEON. These are isolated setup observations. I keep both versions
for reproduction.

The benchmark holds the original model and a second compact copy
of the selected matrices. This costs 2,230,124,544 additional bytes
on the 9B and 7,199,539,200 on the 27B. I would test an offline
layout next so that a resident service can read the prepared version
directly. The original weights still serve the reference and any
unsupported operator.

## Testing the split in the full 9B graph

| 9B policy | Prefill s | Decode s | Combined s |
| --- | ---: | ---: | ---: |
| P, ordinary packed CPU | 9.896 | 4.835 | 14.731 |
| F, fixed CPU columns | 9.745 | 4.835 | 14.580 |
| G, A76 and Mali | 8.944 | 4.837 | 13.781 |

G reduced prefill by 8.22% and combined time by 5.48% against F.
The combined range for G was 13.763 to 13.788 s across four calls.
Decode stayed near 3.31 steps/s. I checked 17 logit vectors and
each selected token on all 12 requests. The GPU weight preparation
alone takes about three such savings against F to recover. Queue
creation and other first-use costs will extend that estimate.

I applied the split to eligible feed-forward gate and up matrices
during prefill. The CPU kept all decode columns. GGML quantized
the activations once, then worker zero staged the input and the
prepared weight slice and dispatched Vulkan. The four workers
computed the remaining columns. Worker zero waited for the fence
and placed the GPU output in the graph before the next operation.

I compared the ordinary packed path P with two variants. F uses
fixed column ranges on A76. G uses the same fixed ranges on the
CPU portion and assigns about a third of the columns to Mali.
I ran PFGGFP and GFPPFG after warm-up. G copies the prepared
weight slice into the same reusable Vulkan buffer on every
projection. The isolated slice test keeps the same weights in that
buffer across calls. This difference matters for interpreting the times.

Each G prefill ran 62 Vulkan calls, 4,096 columns each. I checked
the count after each request and required zero calls from the CPU
controls. The extra weight bank for the GPU occupies 325,058,560
bytes, plus the active Vulkan buffers. I measured 2.123 s preparing
the GPU weights, excluding creation of the queue. The CPU NEON
initializer took 0.940 s for the 201 matrices of the 9B in this run.
GPU work was confined to prefill. The CPU performed decode with
the packed weights for all three variants.

[Full graph records](joint9.txt)

## Full 27B graph with the same split

I adjusted K from 4,096 to 5,120 and sent 5,760 of 17,408 columns
to Mali. I ran PG on Porto and GP on Queue. Each G request completed
126 Vulkan calls during prefill. Both hybrid runs finished ahead of
their CPU controls. I checked the same 17 vectors per request.
I did not repeat the fixed-column CPU control F on the 27B.

| 27B policy | Prefill s | Decode s | Combined s |
| --- | ---: | ---: | ---: |
| P, ordinary packed CPU | 34.807 | 15.203 | 50.010 |
| G, A76 and Mali | 30.999 | 15.195 | 46.194 |

The hybrid reduced prefill time by 10.94% and combined time by
7.63% against P. Decode ran on A76 at 1.053 steps/s. The GPU
weight bank added 1,161,216,000 bytes and took 1.16 s to prepare
before timing. This run peaked at 15.38 GiB process RSS.
I would keep this path optional on memory-constrained boards.
The two inputs support a screening result only.

[27B hybrid records](joint27.txt)

## Splitting the gate by output column

With the regular kernel back on the board I submitted the first
columns to Mali, computed the rest on all four A76s and copied the
GPU columns into their final positions. The CPU and GPU read the
same input values. I timed from input staging until all columns were
ready. The Vulkan buffers and command buffer were already prepared.

| Columns on Mali | A76 columns | Median ms | Porto ms | Queue ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2,304 | 15.443 | 15.441 | 15.446 |
| 576 | 1,728 | 11.868 | 11.868 | 11.857 |
| 768 | 1,536 | 10.652 | 10.648 | 10.654 |
| 960 | 1,344 | 13.231 | 13.121 | 13.326 |

All 104 calls matched the stock dot product byte for byte. I used
12 timed rounds per input after one warm-up and reversed the order
on alternate rounds. The best median was 31.0% lower than the CPU
control in this run. The two CPU controls use different binaries and
boots, so I compare each trial with its own control. The split records
give input index, round, policy, total time, time after submission
and time after CPU work in ms. [Raw records](split.txt)

## Same 9B gate on all three devices

I captured the first 2,304 columns of the first feed-forward gate
and two real 64-row Q8_0 inputs. K is 4,096. I replayed this slice
outside the graph. I timed the operation after preparing weights.
The timer covers input layout, dispatch, synchronization, reduction
and copying the result into host memory. The reference calls the
pinned GGML Q2_0 dot function. I checked every one of the 147,456
output floats after each call.

| Device | Minimum ms | Median ms | Maximum ms | Weight buffer bytes |
| --- | ---: | ---: | ---: | ---: |
| A76, four cores | 14.534 | 14.645 | 17.346 | 2,654,208 |
| Mali-G610, Vulkan | 28.141 | 28.736 | 29.765 | 2,949,120 |
| Rocket, three cores | 146.226 | 152.211 | 161.425 | 44,040,192 |

I ran five rounds on each input, reversed the order on alternate
rounds and excluded the first round per input. The table covers
eight timed calls per device. All 30 calls matched. My first host
build forced fused multiply-add and differed from GGML in 112,567
positions on the first input. I rejected it before using Rocket.
The verified build rounds the multiply and add separately.

The Vulkan shader reads compact codes with FP32 scales. The Rocket
path splits each half into four masked K32 products, one for each
SDOT lane. Each product only uses eight nonzero positions at most.
The NPU returns INT32 planes and A76 applies the original scales.
For that path the table counts the provider's resident buffers.
The host also needs 294,912 bytes of FP16 weight scales. The test
keeps the original Q2_0 tensor for reference. It produces 512 planes
per call, or 288 MiB before reduction. This is a layout calculation.
I did not measure DRAM traffic.

A single weight setup took 15.07 ms on CPU, 3.55 ms for the Vulkan
layout after creating the queue and 91.05 ms for Rocket including its
context. They cover different operations. All 11 joint clock samples
showed 2.4 GHz on both A76 clusters and 1 GHz on Mali and Rocket.
The guard checked CPU placement and clocks 15 times. The independent
interrupt delta matched 15,360 tasks across 1,920 submissions.
I kept this Rocket layout out of the full model.

[Gate measurements](gate.txt) · [Runtime observations and driver choices](../../../../../kernel/RUNTIME.md)

## Reproduction

Use the [original inputs and pinned GGML build](README.md), a fresh
work directory, the A76 clock and affinity guard and one session per
process. Set K to the absolute parent of src and build. Run the
following from this directory. Use a separate root per model.

```sh
mkdir "$root"
taskset -c 4-7 bash replay.sh oracle "$model" "$root"
taskset -c 4-7 bash replay.sh scalar "$model" "$root"
```

For the 27B screening run replace scalar with scale. It uses the NEON
initializer and one observation per policy per prompt. For 9B use
vector to try that initializer with the longer paired order. Use the
base files and checksums from [the model table](../../../../../conversion/bonsai.md).
The original build writes the reference. The private library checks
the full final prefill logits, every decode vector and each greedy
choice. The benchmark assumes immutable matrices in a single model.
The bank uses tensor addresses as keys and frees its allocations
before model release. Do not share that bank across sessions.

For the 27B graph split use wide after oracle with the 27B file.
For the 9B gate use the same 9B oracle directory, then run

```sh
taskset -c 4-7 bash replay.sh snapshot "$model" "$root"
taskset -c 4-7 bash replay.sh split "$model" "$root"
taskset -c 4-7 bash replay.sh joint "$model" "$root"
bash build_gate.sh "$root/snapshot" "$root/device"
```

The last command needs the [provider build](../placement/BUNDLED.md)
and the pinned source. It checks Vulkan on the device and simulates
the INT8 products on CPU. Keep the hardware run inside a qualified
Rocket session with the same thermal, clock and memory checks.
From the device directory use OMP_NUM_THREADS=4, OMP_THREAD_LIMIT=4,
ROCKET_CPU_AFFINITY=4-7 and MESA_SHADER_CACHE_DISABLE=true with
`taskset -c 4-7 ./bundled rocket "$root/snapshot"`. The snapshot
contains model data and stays local.

Run `python3 -B analyze_bonsai.py`, `python3 -B test_pack.py` and
`python3 -B test_bonsai.py` to check the published timing records,
trial orders, arithmetic layout and rejection tests. Only the board
programs check the model outputs.
