# Single-stream decode on the ROCK 5B+

I used four Cortex-A76 cores (4–7, 2.4 GHz), Mali-G610 at 1 GHz
and S104-P with Rocket unloaded. I used the [same GGML revision](README.md#reproduction),
one loaded GGUF per process, a fresh context per request, context
2,048 and batch and microbatch 128. I kept all paths experimental.

## What I tested

- ARM uses the normal GGML single-row CPU path. The default work
  chunk is 64 output rows before the scheduler adjusts for shape.
- 256 rows changes the chunk size for single-row matrix products
  and routed expert products. I left the scheduler's small matrix
  and NUMA checks intact.
- 16 rows + Q8 tile reduces the chunk and tries a four-output
  [ARM dot kernel](arm_tile.hpp) on eligible contiguous Q8_0
  matrices. It keeps the even and odd accumulators separate.
  The tile count shows where it actually ran. With zero hits the
  comparison only tests scheduling.
- Mali + 4 uses the [compact 50% split](DOT.md). Mali + 2 keeps
  the same GPU work. Worker zero submits and waits on the fence.
  Workers one and two compute the other half. Worker three waits
  at a blocking barrier. All four work on other operations.
  I changed the number of workers only for the selected pairs.
  I rejected the first completed GPU output in a separate request
  and checked CPU recovery on it and the next request.

I used [the two prompts and sampling rules](ARM.md) on Gemma,
Qwen3.5 and lxask. I kept four-row ARM prefill for both 4B files.
I ran lxask without prefix reuse or weight repacking to isolate
decode. I never executed generated commands. For Inkling I used
the first seven IDs of each text and eight decode steps. I used
the full texts and up to 16 decode steps on the smaller dense files.
These are different scenarios. I compared paths within each file.
I checked the IDs, every finite FP32 output logit byte and rendered
text against the ARM result for each prompt.

## Timing

I ran a qualification round before timing, then three rounds on
two inputs per path. The first Gemma run had four rounds. I rotated
the starting path and reversed the order on the other text. Qwen3.5
had five paths and three rotations. I ran Gemma again with just
the control and the two splits. I used process CPU time across
threads. I measured elapsed time through the last output, including
tokenization, clearing state, sampling, logit capture and rendering.
I excluded loading, checking results, the first upload and recovery.
I report means in seconds. The nearest-rank p95 is the maximum
of six or eight observations. Wins count paired decode times lower
than ARM. CPU % is for decode with 100% per core.

| Model | Path | Prefill | Decode | Decode p95 | Request | Decode CPU | Request CPU | CPU % | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 | ARM | 2.499 | 3.352 | 3.364 | 5.873 | 13.167 | 22.956 | 392.9 | – |
| Gemma 3 | 256 rows | 2.458 | 3.338 | 3.358 | 5.819 | 13.112 | 22.887 | 392.8 | 7 |
| Gemma 3 | 16 rows + Q8 tile | 2.458 | 3.660 | 3.690 | 6.140 | 14.315 | 24.076 | 391.1 | 0 |
| Gemma 3 | Mali + 4 | 2.456 | 3.294 | 3.340 | 5.773 | 12.869 | 22.641 | 390.7 | 8 |
| Gemma 3 (park) | ARM | 2.456 | 3.338 | 3.355 | 5.817 | 13.128 | 22.907 | 393.3 | – |
| Gemma 3 (park) | Mali + 4 | 2.457 | 3.274 | 3.287 | 5.754 | 12.830 | 22.608 | 391.9 | 6 |
| Gemma 3 (park) | Mali + 2 | 2.458 | 3.402 | 3.417 | 5.883 | 10.534 | 20.307 | 309.6 | 0 |
| Qwen3.5 | ARM | 2.664 | 3.801 | 3.818 | 6.480 | 14.934 | 25.518 | 392.9 | – |
| Qwen3.5 | 256 rows | 2.663 | 3.796 | 3.816 | 6.475 | 14.910 | 25.495 | 392.8 | 3 |
| Qwen3.5 | 16 rows + Q8 tile | 2.663 | 4.175 | 4.186 | 6.854 | 16.332 | 26.907 | 391.2 | 0 |
| Qwen3.5 | Mali + 4 | 2.662 | 3.741 | 3.754 | 6.419 | 14.611 | 25.187 | 390.5 | 6 |
| Qwen3.5 | Mali + 2 | 2.662 | 3.902 | 3.910 | 6.580 | 11.669 | 22.255 | 299.0 | 0 |
| lxask | ARM | 3.200 | 0.389 | 0.451 | 3.600 | 1.513 | 14.262 | 389.2 | – |
| lxask | 256 rows | 3.199 | 0.379 | 0.438 | 3.590 | 1.477 | 14.225 | 389.4 | 6 |
| lxask | 16 rows + Q8 tile | 3.200 | 0.412 | 0.473 | 3.622 | 1.598 | 14.345 | 388.2 | 0 |
| Inkling Unsloth | ARM | 1.610 | 2.481 | 2.497 | 4.111 | 9.698 | 16.068 | 390.9 | – |
| Inkling Unsloth | 256 rows | 1.611 | 2.443 | 2.456 | 4.074 | 9.531 | 15.903 | 390.1 | 6 |
| Inkling Unsloth | 16 rows + Q8 tile | 1.611 | 2.613 | 2.626 | 4.245 | 10.200 | 16.573 | 390.4 | 0 |
| Inkling ISTA | ARM | 1.813 | 2.520 | 2.527 | 4.353 | 9.861 | 17.038 | 391.4 | – |
| Inkling ISTA | 256 rows | 1.810 | 2.479 | 2.490 | 4.309 | 9.680 | 16.851 | 390.6 | 6 |
| Inkling ISTA | 16 rows + Q8 tile | 1.811 | 2.642 | 2.655 | 4.474 | 10.322 | 17.496 | 390.7 | 0 |
| SmolLM2 135M | ARM | 0.129 | 0.142 | 0.145 | 0.276 | 0.553 | 1.069 | 389.1 | – |
| SmolLM2 135M | 256 rows | 0.129 | 0.141 | 0.143 | 0.274 | 0.551 | 1.066 | 390.8 | 4 |
| SmolLM2 135M | 16 rows + Q8 tile | 0.130 | 0.154 | 0.157 | 0.288 | 0.601 | 1.118 | 389.3 | 0 |
| SmolLM2 360M | ARM | 0.356 | 0.339 | 0.345 | 0.701 | 1.334 | 2.746 | 393.3 | – |
| SmolLM2 360M | 256 rows | 0.355 | 0.341 | 0.348 | 0.702 | 1.329 | 2.749 | 389.8 | 1 |
| SmolLM2 360M | 16 rows + Q8 tile | 0.356 | 0.371 | 0.375 | 0.732 | 1.450 | 2.869 | 391.2 | 0 |
| Qwen2.5 0.5B | ARM | 0.376 | 0.446 | 0.453 | 0.830 | 1.716 | 3.248 | 384.9 | – |
| Qwen2.5 0.5B | 256 rows | 0.376 | 0.447 | 0.453 | 0.831 | 1.722 | 3.254 | 385.2 | 2 |
| Qwen2.5 0.5B | 16 rows + Q8 tile | 0.377 | 0.493 | 0.499 | 0.878 | 1.899 | 3.428 | 385.4 | 0 |

## Where the time went

I timed worker zero from the start of a node through the closing
barrier on the two qualification requests. I grouped each fused
operation under its first node. The figures below are approximate
ms per decode step for the ARM control. They exclude time between
graphs and are separate from the uninstrumented timing rounds.
Attention here counts matrix products with attn in the weight
name. Other operations include attention outside these products.
I grouped MUL_MAT_ID separately, including the routed experts.

| Model | Output | Gate/up | Down | Attention | SSM | Routed | Other products | Other ops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 | 34.684 | 93.274 | 47.885 | 28.379 | 0.000 | 0.000 | 0.000 | 5.057 |
| Gemma 3 (park) | 34.716 | 93.018 | 47.724 | 28.445 | 0.000 | 0.000 | 0.000 | 5.154 |
| Qwen3.5 | 32.831 | 79.211 | 39.586 | 58.890 | 13.729 | 0.000 | 0.000 | 12.786 |
| lxask | 11.223 | 21.685 | 14.159 | 5.133 | 0.000 | 0.000 | 0.000 | 3.123 |
| Inkling Unsloth | 16.882 | 2.880 | 0.000 | 69.137 | 0.000 | 173.307 | 17.658 | 27.422 |
| Inkling ISTA | 16.723 | 3.001 | 0.000 | 77.719 | 0.000 | 169.716 | 17.617 | 26.140 |
| SmolLM2 135M | 1.479 | 2.911 | 1.466 | 1.638 | 0.000 | 0.000 | 0.000 | 1.011 |
| SmolLM2 360M | 2.457 | 8.365 | 4.126 | 4.326 | 0.000 | 0.000 | 0.000 | 1.589 |
| Qwen2.5 0.5B | 7.013 | 10.994 | 5.542 | 2.521 | 0.000 | 0.000 | 0.000 | 1.309 |

## Reproduction

I used a clean build directory on the board, the [GGML build and
MIT notice](README.md#reproduction), glslangValidator and SPIRV-Tools.
Set src to this graph directory, K to the parent of the GGML source
and build trees, model to the GGUF file and system to the private
single-line lxask system prompt (ignored for other files). I used
the labels gemma, qwen, lxask, unsloth, ista, smol135, smol360 and
qwen05. Use an empty frequency log for each run by choosing a new
file name.

    export K MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    bash "$src/stream.sh"
    taskset -c 4-7 python3 -IB "$src/stream_watch.py" native.freq env \
      LD_PRELOAD="$PWD/libggml-cpu.so.1" ./stream "$model" "$label" "$system" > run.log
    grep -qx identity run.log

Append all after the system argument for Qwen3.5 and park for the
second Gemma test. These are private builds for a single serialized
graph. I checked the guard, clocks, affinity and state readback.
I excluded a Gemma pilot where the one-row tile never ran, two
Qwen runs where the clock monitor failed, and an Unsloth load
stopped by swap activity. I released clean page cache for unused
model files before retrying. I kept the files on disk.

[Individual runs and digests](stream_runs.txt) use ns and KiB.
Build 2 covers the initial Gemma and lxask comparisons. Build 3
adds the blocking barrier and the two-worker option. Init gives
extra buffers, load wall and CPU time, cumulative setup wall and
CPU time and peak RSS. Tiles gives text, mode, round and single-row
Q8 tile calls. Stream starts with text, mode, round, input and
decode counts, GPU jobs and uploads. Then come prefill, decode
and request wall times, the same CPU times, process peak RSS and
eight node group totals in microseconds in profile table order.
Round zero includes qualification and recovery. Modes 0, 1, 2,
3 and 6 follow the order above. Modes 4 and 5 test recovery.

I counted 3,824 calls on Gemma and 3,984 on Qwen3.5 in the first
tile qualification, zero on lxask and 1,872 and 232 on Unsloth
and ISTA. The small Q8_0 files were SmolLM2-135M-Q8_0.gguf,
SmolLM2-360M-Instruct-Q8_0.gguf and qwen2.5-0.5b-instruct-q8_0.gguf.
I recorded the SHA-256 of each local file. I did not verify their
publisher revisions or redistribute them.
