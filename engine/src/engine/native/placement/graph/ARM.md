# ARM weight layout for a fresh GGUF request

I tested the original weights on one ROCK 5B+ running S104-P.
I used Cortex-A76 cores 4–7 at 2.4 GHz, four threads, context 2048,
batch and microbatch 128, CPU attention on auto and memory-mapped
GGUF files. I submitted no GPU or Rocket work. I kept the ordinary
CPU backend as the default. These are local builds of the full
GGML graph. They do not use the Vulkan hook or prompt reuse.

## Why the standard packing failed

I first enabled use_extra_bufts against the unmodified CPU library.
The loader selected CPU_REPACK. The following counts are for the
first prompt through the last output, including EOS when reached.
I excluded the candidates from speed comparisons after a mismatch.

| Model | Stock repacked tensors | Different FP32 values | IDs and text |
| --- | --- | ---: | --- |
| lxask Round 4 | 168 Q4_K and 29 Q6_K, 8×4 | 1,063,551 / 1,063,552 | Same |
| Qwen3.5 4B | 249 Q8_0, 4×4 | 4,221,429 / 4,221,440 | Same |
| Gemma 3 4B IT | 239 Q8_0, 4×4 | 4,457,528 / 4,457,536 | Different |

These counts describe this build and these prompts. I compared
FP32 bytes, not a quality score or a tolerance. I did not compare
latency across different quantizations.

## What I changed

I used the [pinned GGML source and license](../../inkling/NOTICE).
The [build script](arm_build.py) checks the source digests.
It links a separate library in the working directory. I relied on
the [loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model.cpp#L1394)
and [CPU buffer selection](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/repack.cpp#L5019)
for eligible matrices. I left other types, including Q6_K, on GGML.

In [the ARM kernels](arm_tile.hpp) I group four output columns.
For Q4_K I transpose the 6-bit scale fields and nibble codes within
each group. I use SDOT lane instructions with four input rows and
keep the [original minimum correction and fused dot order](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/arch/arm/quants.c#L3035).
I leave one-row tails to the matching single-row kernel. Full
packing uses the original byte count and parallelizes large matrices
across four cores. The mapped model can stay resident alongside it.

For Q8_0 I first tried the single-row reduction for every batch.
That changed 4,221,422 Qwen and 4,457,524 Gemma logits. I checked the
dispatch and the AArch64 instructions. [GGML on one row](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/arch/arm/quants.c#L1586)
accumulates even and odd blocks separately. [llamafile on multiple rows](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L1835)
uses one accumulator per result. A tail inside a prompt needs the
batch order. I kept separate multiplies and adds, including in the tail.

I tested three Q8_0 choices. Full packing copies all eligible weights
at load time. Register packing reads four original rows directly and
groups their scales in NEON registers. Activation packing transposes
four quantized input rows at a time into thread-local scratch and
uses the original mapped weights. Both mapped paths keep the GGML
single-token decoder. The original matrix path handles ineligible
shapes. The private library serves one serialized inference graph.

## First request

I used the [same GGUF files and prompts](REQUESTS.md). I ran the date
question on lxask (99 input tokens, six decode steps) and the English
prompt on Qwen (44) and Gemma (45), each with 16 decode steps. I used
greedy sampling and the lxask repeat penalty of 1.1 over 64 tokens.
No generated command ran. I compared against the same binary with
extra buffers and the mapped kernel disabled.

I read the file once into the OS cache. [The runner](arm_first.py)
started a fresh process for every request. Pair zero had to match
before I counted pairs 1–4. The control ran first in pairs 1 and 4.
I checked the SHA-256 digest of the count, IDs, every finite FP32
output vector and the rendered bytes for every process. I kept
the original inputs and temporary output files out of the results.

I added model load and context setup to [request time](arm.cpp).
This includes packing, clearing state, tokenization, prompt evaluation,
sampling, copying logits, decoding and rendering. I excluded process
launch, global backend setup, preallocating the logit buffer and
checking results. This does not measure storage with an empty file
cache. First choice includes setup. CPU seconds sum all threads.
100% means one core. I report arithmetic means and nearest-rank p95,
which is the maximum in these small samples.

I checked the buffer, shape and kernel by tensor on all five candidate
starts. Full packing took 143 ms for 168 lxask matrices (625,508,352
bytes), 654 ms for 249 Qwen matrices (4,467,589,120 bytes) and 620 ms
for 239 Gemma matrices (4,122,388,480 bytes). These are sums of pack
timers inside initialization. Both mapped kernels ran on 244 Qwen
and 235 Gemma matrices. I saw no benefit from copying the full Q8_0
weights once I included startup. The lxask copy saved time even on
the first request but added 590 MiB to mean peak RSS.

I paired each candidate with a control in the same build. Build 4
packs weights, 5 adds register packing and 6 adds activation packing.
The [phase times, rates and peak RSS](../../../../../../docs/measurements.md#gguf-requests)
use these same pairs. I kept the service settings unchanged.

### lxask

| Path | Init s | Through first choice s | Total s (min–p95) | CPU s request | CPU % request | CPU s total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 0.333 | 3.486 | 3.825 (3.816–3.832) | 13.859 | 396.9 | 14.191 |
| Weights | 0.473 | 2.613 | 2.942 (2.940–2.945) | 9.782 | 396.1 | 10.680 |

### Qwen3.5

| Path | Init s | Through first choice s | Total s (min–p95) | CPU s request | CPU % request | CPU s total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 0.660 | 3.864 | 7.659 (7.618–7.696) | 27.651 | 395.1 | 28.309 |
| Weights | 1.312 | 3.987 | 7.718 (7.673–7.745) | 25.259 | 394.3 | 28.520 |
| Control 5 | 0.655 | 3.859 | 7.653 (7.629–7.712) | 27.653 | 395.2 | 28.306 |
| Registers | 0.652 | 3.655 | 7.444 (7.432–7.465) | 26.844 | 395.2 | 27.493 |
| Control 6 | 0.648 | 3.851 | 7.642 (7.616–7.657) | 27.644 | 395.2 | 28.289 |
| Activations | 0.648 | 3.313 | 7.101 (7.094–7.111) | 25.491 | 395.1 | 26.137 |

### Gemma 3

| Path | Init s | Through first choice s | Total s (min–p95) | CPU s request | CPU % request | CPU s total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control 4 | 0.633 | 3.366 | 6.709 (6.695–6.725) | 23.988 | 394.8 | 24.613 |
| Weights | 1.266 | 3.595 | 6.855 (6.809–6.881) | 22.021 | 394.0 | 25.125 |
| Control 5 | 0.630 | 3.359 | 6.725 (6.711–6.735) | 24.069 | 394.9 | 24.696 |
| Registers | 0.628 | 3.243 | 6.576 (6.552–6.596) | 23.497 | 395.0 | 24.122 |
| Control 6 | 0.639 | 3.372 | 6.718 (6.689–6.767) | 24.013 | 395.0 | 24.650 |
| Activations | 0.631 | 3.094 | 6.434 (6.418–6.457) | 22.902 | 394.7 | 23.531 |

## Fresh contexts with the models loaded

I checked both prompts against the CPU graph with byte comparisons
of every output logit, all IDs and rendered text. I cleared state
between requests. I also checked 1, 4 and 7 input rows. Each main
row below averages eight requests, four balanced pairs per prompt.
I tested 64 decode steps separately on each 4B prompt, once after
checking each pair. The 128 and 256 cases cycle the first prompt IDs
and stop after the first choice. They each have one measured pair
after verification. I use those cases to check shapes. I excluded
two Qwen graph runs with gaps of 2.07 and 2.70 s in clock samples.
I repeated the comparison with two sampling threads. I used the
same 2 s maximum interval throughout.

Build 2 used serial packing (250 ms on lxask) and the earlier SDOT
loop. Build 6 uses parallel packing for lxask and mapped weights
with activation packing for both 4B files. Graph CPU time excludes
setup. I did not combine this with prefix hits.

| File | Build | Case | Path | Prefill s | In tok/s | Decode s | Out tok/s | Request s | p95 s | CPU s |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lxask | 2 | Main | Control | 3.190 | 31.51 | 0.383 | 18.28 | 3.584 | 3.693 | 14.230 |
| lxask | 2 | Main | Weights | 2.392 | 42.02 | 0.380 | 18.41 | 2.783 | 2.882 | 11.034 |
| lxask | 2 | 128 | Control | 4.056 | 31.56 | 0.000 | – | 4.059 | 4.059 | 16.159 |
| lxask | 2 | 128 | Weights | 3.029 | 42.26 | 0.000 | – | 3.033 | 3.033 | 12.057 |
| lxask | 2 | 256 | Control | 8.150 | 31.41 | 0.000 | – | 8.154 | 8.154 | 32.464 |
| lxask | 2 | 256 | Weights | 6.096 | 41.99 | 0.000 | – | 6.100 | 6.100 | 24.255 |
| lxask | 6 | Main | Control | 3.194 | 31.47 | 0.384 | 18.25 | 3.589 | 3.700 | 14.240 |
| lxask | 6 | Main | Weights | 2.167 | 46.38 | 0.377 | 18.55 | 2.556 | 2.651 | 10.117 |
| lxask | 6 | 128 | Control | 4.056 | 31.56 | 0.000 | – | 4.059 | 4.059 | 16.154 |
| lxask | 6 | 128 | Weights | 2.738 | 46.74 | 0.000 | – | 2.742 | 2.742 | 10.888 |
| lxask | 6 | 256 | Control | 8.157 | 31.39 | 0.000 | – | 8.160 | 8.160 | 32.461 |
| lxask | 6 | 256 | Weights | 5.520 | 46.38 | 0.000 | – | 5.523 | 5.523 | 21.928 |
| qwen | 6 | Main | Control | 3.194 | 13.62 | 3.799 | 4.21 | 7.008 | 7.043 | 27.603 |
| qwen | 6 | Main | Activations | 2.675 | 16.26 | 3.808 | 4.20 | 6.499 | 6.518 | 25.579 |
| qwen | 6 | Long | Control | 3.191 | 13.63 | 15.225 | 4.20 | 18.461 | 18.507 | 72.605 |
| qwen | 6 | Long | Activations | 2.675 | 16.26 | 15.240 | 4.20 | 17.960 | 17.986 | 70.621 |
| qwen | 6 | 128 | Control | 9.071 | 14.11 | 0.000 | – | 9.077 | 9.077 | 35.927 |
| qwen | 6 | 128 | Activations | 7.717 | 16.59 | 0.000 | – | 7.723 | 7.723 | 30.524 |
| qwen | 6 | 256 | Control | 18.156 | 14.10 | 0.000 | – | 18.162 | 18.162 | 71.914 |
| qwen | 6 | 256 | Activations | 15.464 | 16.55 | 0.000 | – | 15.470 | 15.470 | 61.097 |
| gemma | 6 | Main | Control | 2.842 | 16.36 | 3.360 | 4.76 | 6.224 | 6.320 | 24.503 |
| gemma | 6 | Main | Activations | 2.471 | 18.82 | 3.346 | 4.78 | 5.840 | 5.873 | 22.990 |
| gemma | 6 | Long | Control | 2.841 | 16.37 | 13.416 | 4.77 | 16.311 | 16.421 | 64.159 |
| gemma | 6 | Long | Activations | 2.469 | 18.83 | 13.355 | 4.79 | 15.878 | 15.886 | 62.483 |
| gemma | 6 | 128 | Control | 7.734 | 16.55 | 0.000 | – | 7.746 | 7.746 | 30.661 |
| gemma | 6 | 128 | Activations | 6.554 | 19.53 | 0.000 | – | 6.567 | 6.567 | 25.924 |
| gemma | 6 | 256 | Control | 15.535 | 16.48 | 0.000 | – | 15.547 | 15.547 | 61.501 |
| gemma | 6 | 256 | Activations | 13.169 | 19.44 | 0.000 | – | 13.181 | 13.181 | 52.022 |

## Reproduction

I used [GGML at the pinned revision](../../inkling/README.md) with
OpenMP, CPU repacking and a Ninja compilation database. I used
build 6 for the final graph runs. The current sources include all
three choices. The hashes in [the records](arm_runs.txt) identify
the individual builds used for measurement.

In a fresh private directory set K to the absolute parent of src and
build in the GGML tree. Set src to this graph directory,
model to the GGUF path, label
to lxask, qwen or gemma and system_file to the single-line lxask
system prompt (ignored for the other two). Under the board guard run
one model and layout at a time. Use a new directory for each run.

    export K MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    unset RK_ARM_MAPPED LD_PRELOAD
    bash "$src/arm.sh"
    python3 -IB "$src/arm_build.py" "$K/build"
    # Leave unset for packed weights. For Q8_0 register packing use 1.
    # For Q8_0 activation packing use the following line.
    if [ "$label" != lxask ]; then export RK_ARM_MAPPED=2; fi
    taskset -c 4-7 env LD_PRELOAD="$PWD/libggml-cpu.so.1" \
        python3 -IB "$src/arm_first.py" ./arm "$model" "$label" "$system_file"
    taskset -c 4-7 python3 -IB "$src/arm_watch.py" graph.freq env LD_PRELOAD="$PWD/libggml-cpu.so.1" \
        ./arm "$model" "$label" "$system_file" full > graph.log
    grep -qx identity graph.log

For the stock comparison omit the private library, unset RK_ARM_MAPPED
and use probe in place of full. Reject any mismatch or missing
verification. I required ten matched processes for first and a final
identity line for full. I checked kernel logs separately. For lxask I used the original [sampler](../../bonsai/a76.py)
with one sampling thread. The runner and sampler complement the external thermal, memory and swap guard.

In the records, run gives series, model, method and build. Start
and matched give pair number and path. In first, packed means the
candidate, including either mapped mode. Init gives the extra-buffer
flag, load wall and CPU time, cumulative setup wall and CPU time
and peak RSS. Arm gives prompt index, forced row count (0 for text),
output limit, repetition, candidate flag, prompt and decode counts,
prefill, decode and request wall times, the same three CPU times,
wall time through first choice from request start and peak RSS.
All times are in ns and RSS in KiB. Graph runs hold both contexts,
so I only take per-process memory from first.
