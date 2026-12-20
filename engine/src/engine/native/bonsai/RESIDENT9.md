# Keeping 465 MiB of Bonsai weights on Mali saved 72 ms in prefill

I eliminated 62 weight copies per 64-token prefill. The resident
path won all four pairs on prefill, combined forward time and
process CPU time. The CPU benefit was small. I would use resident
weights for further 9B tests and look elsewhere for larger savings
in CPU work. I kept the service defaults unchanged.

| Half-width policy | Prefill s | Decode s | Combined s | Combined range s | CPU prefill s | CPU decode s | CPU total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H · Copy per projection | 8.3589 | 4.8716 | 13.2306 | 13.2169–13.2441 | 30.4821 | 18.7293 | 49.2115 |
| R · Resident weights | 8.2866 | 4.8779 | 13.1645 | 13.1508–13.1739 | 30.4093 | 18.7257 | 49.1350 |

I report means except for the range. Totals use unrounded readings.
Prefill savings ranged from 64.5 to 77.9 ms and averaged 71.2 ms
on Porto and 73.5 ms on Queue. Decode stayed on the CPU and took
6.3 ms longer on average for 16 steps. I saw no decode benefit.

Combined latency fell by 0.50%, with paired savings of 54.6 to
73.3 ms. CPU time fell by 76.5 ms on average (0.16%). Dividing
CPU seconds by elapsed time gives 3.72 busy cores for H and 3.73
for R over the forward calls. In this sample I saved a little
CPU work without freeing a measurable fraction of a core during
a request.

## Setup and memory

I measured 0.916 s to pack the host bank and 1.097 s to pack
directly into mapped memory. These are one-time observations in
a fixed order. They exclude queue setup. I kept both banks in
one process to check identity. Each holds 465 MiB. The Vulkan
buffer adds one 7.5 MiB staging slot for H. Peak process RSS
reached 5,361 MiB. I did not measure separate memory peaks or
driver allocations per path.

I recorded 347 joint clock and affinity samples. The maximum gap
was below 0.505 s. Peak temperature was 70.230 °C in 186 guard
samples. I removed the temporary model and verified the original
boot, power and clock settings. The rebuilt CPU library had a
different file hash and embedded build path. I compared the
generated C source, included kernel, build script and executable
.text section with the previous build. All four hashes matched.

## What changed

I used the [same half split](GRAPH9.md) for both policies on the
32-layer Bonsai 9B graph. I kept one model and context, one Vulkan
queue, the four-row shader and 6,144 of 12,288 columns on Mali for
each eligible gate and up projection. The A76s handled the other
columns and all 16 decode steps.

I allocated a coherent Vulkan weight buffer with 63 slots. I bound
a 7.5 MiB range to each descriptor set at an aligned offset and
recorded a command buffer per slot. All commands use the same
pipeline and activation and output buffers. I waited for the fence
and used the host read barrier before consuming the result.

* H packs the weights once in ordinary memory. Each call stages
  one matrix prefix in slot zero before submitting work.
* R packs directly into a separate mapped slot per matrix on first
  use. I select the recorded command by immutable weight address.
  No subsequent prefill rewrites that slot.

I required exactly 62 distinct matrices per prefill, no GPU calls
in decode and complete initialization of the resident slots. At
the end I compared all 487,587,840 bytes of resident weights with
the prepared host reference. The copy counter covers explicit
weight staging in the benchmark. Activation staging, reading the
weights on Mali and copying output back to the graph still occur.
I did not measure physical DRAM traffic. The cache assumes one
immutable model and a single active request.

## Measurement

I used a ROCK 5B+ running S104-P (patched v7.4-rc4), four A76s
at 2.4 GHz and Mali-G610 at 1 GHz. Rocket stayed unloaded. I
used passive OpenMP waiting and checked the CPU code,
shader hashes, input texts, model and GGML oracle as in the
[earlier graph comparison](GRAPH9.md).

I ran HR, RH, HR on Porto and RH, HR, RH on Queue. I excluded the
first pair per input to keep setup out of the comparison. That
leaves four pairs, two in each order. I cleared the context before
each request. Each timed request covers the 64-token prefill and
16 single-token decode calls. The total is their sum. I measured
process CPU time across threads around those calls. It excludes
other processes and separate kernel threads. I excluded tokenization,
greedy selection and verification from both clocks.

I checked the prompt IDs, all 17 greedy choices per request and
every FP32 output logit at the last prompt position and each decode
step against the original GGML reference. This checks 12 requests
including warmups, 204 choices and 50,657,280 logits byte for byte.

## Replay

Follow the [graph setup](GRAPH9.md#replay) in a fresh private root
under the same guard. From this directory run

    taskset -c 4-7 bash replay.sh oracle "$model" "$root"
    taskset -c 4-7 bash replay.sh resident9 "$model" "$root"

Run `python3 analyze_resident9.py` and `python3 test_resident9.py`
to check the [measurements](resident9.txt). Verified rows follow
the graph format. Copies gives weight bytes staged per request.
Banks gives GPU column count, matrix count and one-time preparation
ms for H and R. I keep model weights and reference logits private.
