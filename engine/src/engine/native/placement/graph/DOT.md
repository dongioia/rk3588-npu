# Signed integer dots on Mali for Q8_0 decode

I tested the pinned [Gemma and Qwen files](REQUESTS.md) on one ROCK
5B+ running S104-P. I used A76 cores 4–7 at 2.4 GHz and Mali-G610 at
1 GHz. Rocket stayed unloaded. I checked clock samples, CPU affinity,
temperature, available memory and swap activity throughout the tests.
I read the boot and power settings back after each accepted run.

## Full requests

I used the [four-row ARM prefill](ARM.md) on both timed paths.
Single-token ARM still uses GGML's original dot function. I ran two
texts with a fresh context and greedy sampling, four pairs per text,
reversing the order. The [runner](split.inc) uses context 2048,
batch and microbatch 128. It saves 17 logit vectors per request for
16 decode steps. I first checked each text against the unmodified
calculation with both optimizations disabled in the same build.
I compared all finite FP32 output bytes, token IDs and rendered text
again after every request. I rejected the first completed GPU job
on a separate request and checked the CPU result on that request
and the following one.

For the split, one worker quantizes the input and dispatches the first
half of the combined output columns to Mali. All four A76 workers
compute the remaining columns. The submitting worker joins the fence
after its own slice. GGML applies the node scales. I keep the second
projection until its consumer needs it. On Gemma this makes 34 GPU
jobs per step. On Qwen I use 32 gate/up and 24 QKV/gate jobs.
The original GGUF stays mapped. I pack the GPU half once per pair
on first use and check for zero uploads during the timed rounds.
The extra weight payload is 924,800 KiB on Gemma and 1,175,040 KiB
on Qwen, before spare slots and queue allocations.

I report means in seconds. CPU time sums process threads. Decode %
counts 100% per core. The nearest-rank p95 is the maximum of these
eight requests. The request timer includes clearing state, tokenizing,
sampling, copying logits and rendering. I exclude setup, warm-up,
comparison and recovery from the means.

| Model | Path | Prefill | Decode | Decode p95 | Request | Request p95 | CPU prefill | CPU decode | CPU total | Decode % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | A76 | 2.472 | 3.348 | 3.361 | 5.847 | 5.873 | 9.775 | 13.161 | 22.995 | 393.1 |
| Gemma | A76 + Mali 50% | 2.472 | 3.292 | 3.300 | 5.790 | 5.808 | 9.775 | 12.873 | 22.708 | 391.1 |
| Qwen | A76 | 2.676 | 3.808 | 3.827 | 6.503 | 6.527 | 10.579 | 14.944 | 25.575 | 392.5 |
| Qwen | A76 + Mali 50% | 2.677 | 3.743 | 3.765 | 6.440 | 6.470 | 10.579 | 14.603 | 25.235 | 390.1 |

I measured shorter decode in all eight pairs per model. The cut was
1.69% on each model. Decode CPU time fell by 2.19% on Gemma and
2.28% on Qwen. The four workers stayed busy. I kept the ordinary
path because the gain and sample size fall short of the
[placement criteria](PLAN.md#acceptance).

On the first English request with the models loaded, the ARM and
split decode times were 3.339 and 4.240 s on Gemma, 3.795 and 4.932 s
on Qwen. The corresponding request times were 5.810 and 6.716 s,
6.481 and 7.616 s. These single observations include GPU setup on
the split path. Using the warm decode differences as a constant
saving per step, it would take roughly 254 more steps on Gemma
and 283 on Qwen to recover the initial decode gap. I did not test
those context lengths here.

## Isolated pairs

I captured the first decode activation for each of the same two
prompts on layer zero. I replayed real weights and inputs in memory.
All projections have 2,560 input values in 80 blocks of 32. I checked
each result byte for byte against the serial GGML CPU dot function.
I timed 30 rounds per text after a correctness pass. The tables pool
both texts. Each win compares the complete pair with four A76 threads
in the same round. The main runs rotate the starting path and reverse
the order in adjacent rounds. The earlier Gemma pilot rotated the
start every two rounds with a different offset.

I kept one dispatch and one fence per GPU pair. The CPU and GPU read
coherent mapped memory with a compute-to-host barrier before the fence.
All variants preserve the four dot lanes, even and odd accumulators
and final FP32 addition order. I checked SPIR-V with spirv-val and
spirv-dis. The counts below are static instructions in the modules.
I did not inspect the driver's final machine code.

| Path | Weight bytes per block | OpSDot | OpBitFieldSExtract |
| --- | ---: | ---: | ---: |
| [Extract](../transfer/paired.comp), specialized for these files | 36 | 0 | 2 |
| [Signed](dot_build.py), same loop and layout | 36 | 1 | 0 |
| [Unrolled](dot.comp), two blocks at a time | 36 | 8 | 0 |
| [Compact](dot_compact.comp), vector loads and original FP16 scales | 34 | 8 | 0 |

Compact ×2 uses two CPU workers for the remaining columns. All other
splits use four. I tested the ordinary OpenMP settings and passive
waiting with GOMP_SPINCOUNT=0. CPU time includes spinning between
worker calls. I only used OpenMP for the isolated comparison and
weight setup. GGML schedules the full requests.

The pilot shader treated 6,144 outputs as a 72-block Inkling
projection. The 50% Qwen QKV/gate test also has that width. The
byte check caught the mismatch. I discarded that Qwen run and
fixed the input dimension at 80 blocks for these Q8_0 kernels.

Times below are in ms. Pack includes activation quantization.
Submit includes resetting the fence. ARM overlaps GPU execution.
Wait measures remaining fence time. Copy returns the GPU results.
I exclude weight preparation, output poisoning and checking. The
controls use the same timing boundaries. Wait alone cannot tell
how long the shader ran.

### Gemma gate/up · Pilot

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 2.617 | 0.004 | 0.001 | 2.628 | 2.669 | 8.816 | – |
| Extract | 100 | 0.006 | 0.043 | 0.001 | 3.785 | 0.083 | 3.917 | 4.209 | 1.983 | 0 |
| Signed | 25 | 0.006 | 0.038 | 2.581 | 0.023 | 0.021 | 2.669 | 3.487 | 8.963 | 49 |
| Signed | 50 | 0.006 | 0.038 | 2.542 | 0.062 | 0.041 | 2.688 | 3.068 | 9.723 | 24 |
| Signed | 75 | 0.006 | 0.039 | 1.534 | 1.512 | 0.063 | 3.155 | 3.357 | 6.778 | 1 |
| Signed | 100 | 0.006 | 0.040 | 0.001 | 3.454 | 0.085 | 3.586 | 3.863 | 1.217 | 0 |
| Unrolled | 25 | 0.006 | 0.039 | 2.593 | 0.048 | 0.021 | 2.706 | 3.394 | 8.950 | 37 |
| Unrolled | 50 | 0.006 | 0.038 | 2.526 | 0.039 | 0.040 | 2.649 | 2.777 | 9.453 | 26 |
| Unrolled | 75 | 0.006 | 0.038 | 1.600 | 1.408 | 0.064 | 3.116 | 3.290 | 7.190 | 1 |
| Unrolled | 100 | 0.006 | 0.045 | 0.001 | 3.430 | 0.083 | 3.565 | 3.782 | 1.270 | 0 |

### Gemma gate/up · Passive

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 2.765 | 0.007 | 0.001 | 2.778 | 2.906 | 10.053 | – |
| Extract | 100 | 0.006 | 0.046 | 0.001 | 3.852 | 0.084 | 3.990 | 4.142 | 0.184 | 0 |
| Signed | 25 | 0.006 | 0.041 | 2.672 | 0.061 | 0.021 | 2.801 | 3.230 | 9.143 | 37 |
| Signed | 50 | 0.006 | 0.042 | 2.728 | 0.060 | 0.041 | 2.876 | 3.158 | 9.233 | 13 |
| Signed | 75 | 0.006 | 0.041 | 1.612 | 1.540 | 0.065 | 3.263 | 3.464 | 4.459 | 0 |
| Signed | 100 | 0.006 | 0.042 | 0.001 | 3.551 | 0.086 | 3.686 | 3.834 | 0.185 | 0 |
| Unrolled | 25 | 0.006 | 0.041 | 2.732 | 0.070 | 0.021 | 2.869 | 3.342 | 9.130 | 27 |
| Unrolled | 50 | 0.006 | 0.040 | 2.711 | 0.063 | 0.041 | 2.861 | 3.179 | 9.291 | 16 |
| Unrolled | 75 | 0.006 | 0.041 | 1.652 | 1.439 | 0.065 | 3.203 | 3.387 | 4.668 | 1 |
| Unrolled | 100 | 0.006 | 0.042 | 0.001 | 3.561 | 0.084 | 3.694 | 3.906 | 0.183 | 0 |
| Compact | 25 | 0.006 | 0.038 | 2.708 | 0.027 | 0.021 | 2.800 | 3.284 | 9.179 | 41 |
| Compact | 50 | 0.006 | 0.040 | 2.580 | 0.027 | 0.041 | 2.694 | 2.995 | 8.865 | 49 |
| Compact | 75 | 0.006 | 0.039 | 1.927 | 0.772 | 0.064 | 2.808 | 2.951 | 5.458 | 18 |
| Compact | 100 | 0.006 | 0.039 | 0.001 | 3.021 | 0.084 | 3.151 | 3.316 | 0.167 | 1 |
| Compact ×2 | 25 | 0.006 | 0.039 | 2.912 | 0.036 | 0.020 | 3.013 | 3.102 | 5.656 | 1 |
| Compact ×2 | 50 | 0.006 | 0.040 | 2.688 | 0.028 | 0.040 | 2.802 | 2.909 | 5.217 | 19 |
| Compact ×2 | 75 | 0.006 | 0.046 | 2.292 | 0.412 | 0.063 | 2.819 | 2.963 | 4.220 | 20 |

### Qwen QKV/gate · Passive

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 1.677 | 0.006 | 0.001 | 1.690 | 1.820 | 5.934 | – |
| Extract | 100 | 0.006 | 0.043 | 0.001 | 2.348 | 0.054 | 2.452 | 2.646 | 0.135 | 0 |
| Signed | 25 | 0.006 | 0.037 | 1.575 | 0.050 | 0.013 | 1.681 | 2.021 | 5.237 | 43 |
| Signed | 50 | 0.006 | 0.039 | 1.432 | 0.210 | 0.028 | 1.714 | 1.858 | 4.516 | 26 |
| Signed | 75 | 0.006 | 0.037 | 0.787 | 1.193 | 0.041 | 2.064 | 2.227 | 1.981 | 2 |
| Signed | 100 | 0.006 | 0.039 | 0.001 | 2.189 | 0.052 | 2.287 | 2.467 | 0.128 | 0 |
| Unrolled | 25 | 0.006 | 0.038 | 1.600 | 0.038 | 0.013 | 1.694 | 1.977 | 5.128 | 35 |
| Unrolled | 50 | 0.006 | 0.039 | 1.473 | 0.203 | 0.027 | 1.747 | 1.866 | 4.635 | 18 |
| Unrolled | 75 | 0.006 | 0.038 | 0.732 | 1.266 | 0.042 | 2.084 | 2.280 | 1.855 | 1 |
| Unrolled | 100 | 0.006 | 0.040 | 0.001 | 2.206 | 0.054 | 2.306 | 2.460 | 0.133 | 0 |
| Compact | 25 | 0.006 | 0.038 | 1.582 | 0.049 | 0.013 | 1.689 | 1.962 | 5.122 | 37 |
| Compact | 50 | 0.006 | 0.040 | 1.499 | 0.078 | 0.025 | 1.649 | 1.829 | 4.742 | 40 |
| Compact | 75 | 0.006 | 0.039 | 0.888 | 0.817 | 0.041 | 1.790 | 1.883 | 2.195 | 7 |
| Compact | 100 | 0.006 | 0.037 | 0.001 | 1.934 | 0.053 | 2.031 | 2.180 | 0.124 | 3 |
| Compact ×2 | 25 | 0.006 | 0.037 | 1.718 | 0.026 | 0.013 | 1.799 | 1.904 | 3.338 | 4 |
| Compact ×2 | 50 | 0.006 | 0.039 | 1.569 | 0.022 | 0.025 | 1.661 | 1.759 | 3.031 | 34 |
| Compact ×2 | 75 | 0.006 | 0.043 | 1.046 | 0.653 | 0.041 | 1.789 | 1.893 | 1.914 | 7 |

### Qwen gate/up · Passive

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 2.479 | 0.006 | 0.001 | 2.492 | 2.631 | 9.061 | – |
| Extract | 100 | 0.006 | 0.045 | 0.001 | 3.615 | 0.075 | 3.742 | 3.927 | 0.167 | 0 |
| Signed | 25 | 0.006 | 0.039 | 2.350 | 0.084 | 0.019 | 2.498 | 2.872 | 8.287 | 36 |
| Signed | 50 | 0.006 | 0.041 | 2.421 | 0.084 | 0.037 | 2.589 | 2.827 | 8.300 | 16 |
| Signed | 75 | 0.006 | 0.040 | 1.393 | 1.491 | 0.061 | 2.991 | 3.157 | 3.729 | 1 |
| Signed | 100 | 0.006 | 0.042 | 0.001 | 3.305 | 0.078 | 3.432 | 3.596 | 0.176 | 0 |
| Unrolled | 25 | 0.006 | 0.041 | 2.388 | 0.055 | 0.019 | 2.509 | 2.896 | 8.483 | 29 |
| Unrolled | 50 | 0.006 | 0.041 | 2.435 | 0.059 | 0.037 | 2.578 | 2.769 | 8.037 | 16 |
| Unrolled | 75 | 0.006 | 0.041 | 1.485 | 1.380 | 0.060 | 2.972 | 3.139 | 3.801 | 1 |
| Unrolled | 100 | 0.006 | 0.040 | 0.001 | 3.292 | 0.078 | 3.417 | 3.595 | 0.171 | 0 |
| Compact | 25 | 0.006 | 0.039 | 2.440 | 0.103 | 0.019 | 2.607 | 2.944 | 7.793 | 25 |
| Compact | 50 | 0.006 | 0.039 | 2.305 | 0.096 | 0.036 | 2.482 | 2.704 | 7.428 | 36 |
| Compact | 75 | 0.006 | 0.040 | 1.681 | 0.757 | 0.059 | 2.542 | 2.648 | 4.305 | 16 |
| Compact | 100 | 0.006 | 0.039 | 0.001 | 2.730 | 0.077 | 2.853 | 3.017 | 0.158 | 1 |
| Compact ×2 | 25 | 0.006 | 0.039 | 2.658 | 0.025 | 0.018 | 2.746 | 2.826 | 5.133 | 2 |
| Compact ×2 | 50 | 0.006 | 0.040 | 2.443 | 0.026 | 0.036 | 2.552 | 2.615 | 4.696 | 11 |
| Compact ×2 | 75 | 0.006 | 0.045 | 1.965 | 0.473 | 0.057 | 2.546 | 2.697 | 3.547 | 16 |

### Gemma gate/up · Default

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 2.659 | 0.005 | 0.001 | 2.671 | 2.734 | 8.890 | – |
| Extract | 100 | 0.006 | 0.044 | 0.001 | 3.810 | 0.085 | 3.946 | 4.157 | 2.112 | 0 |
| Signed | 25 | 0.006 | 0.039 | 2.625 | 0.034 | 0.021 | 2.725 | 3.442 | 9.151 | 44 |
| Signed | 50 | 0.006 | 0.039 | 2.595 | 0.107 | 0.043 | 2.790 | 3.305 | 9.857 | 17 |
| Signed | 75 | 0.006 | 0.040 | 1.533 | 1.580 | 0.065 | 3.224 | 3.511 | 6.220 | 0 |
| Signed | 100 | 0.006 | 0.041 | 0.001 | 3.525 | 0.085 | 3.658 | 3.884 | 1.160 | 0 |
| Unrolled | 25 | 0.006 | 0.039 | 2.642 | 0.076 | 0.021 | 2.784 | 3.513 | 9.327 | 38 |
| Unrolled | 50 | 0.006 | 0.040 | 2.618 | 0.078 | 0.043 | 2.785 | 3.300 | 9.420 | 19 |
| Unrolled | 75 | 0.006 | 0.041 | 1.491 | 1.597 | 0.066 | 3.201 | 3.394 | 6.288 | 0 |
| Unrolled | 100 | 0.006 | 0.041 | 0.001 | 3.562 | 0.085 | 3.695 | 3.849 | 1.252 | 0 |
| Compact | 25 | 0.006 | 0.039 | 2.619 | 0.056 | 0.021 | 2.741 | 3.507 | 9.142 | 47 |
| Compact | 50 | 0.006 | 0.039 | 2.423 | 0.092 | 0.041 | 2.601 | 3.239 | 8.776 | 50 |
| Compact | 75 | 0.006 | 0.039 | 1.716 | 0.977 | 0.065 | 2.802 | 2.950 | 7.342 | 6 |
| Compact | 100 | 0.006 | 0.039 | 0.001 | 3.018 | 0.086 | 3.150 | 3.350 | 0.530 | 0 |
| Compact ×2 | 25 | 0.006 | 0.040 | 2.837 | 0.020 | 0.020 | 2.923 | 3.006 | 5.484 | 0 |
| Compact ×2 | 50 | 0.006 | 0.041 | 2.602 | 0.022 | 0.041 | 2.713 | 2.772 | 5.079 | 21 |
| Compact ×2 | 75 | 0.006 | 0.055 | 1.883 | 0.814 | 0.065 | 2.822 | 2.963 | 5.344 | 5 |

### Qwen QKV/gate · Default

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 1.719 | 0.006 | 0.001 | 1.732 | 1.852 | 5.105 | – |
| Extract | 100 | 0.007 | 0.047 | 0.001 | 2.368 | 0.053 | 2.476 | 2.666 | 2.323 | 0 |
| Signed | 25 | 0.006 | 0.039 | 1.595 | 0.035 | 0.013 | 1.688 | 2.162 | 4.871 | 49 |
| Signed | 50 | 0.006 | 0.040 | 1.420 | 0.256 | 0.027 | 1.749 | 1.860 | 6.224 | 21 |
| Signed | 75 | 0.006 | 0.039 | 0.711 | 1.282 | 0.040 | 2.078 | 2.200 | 3.401 | 2 |
| Signed | 100 | 0.006 | 0.041 | 0.001 | 2.206 | 0.053 | 2.307 | 2.491 | 1.124 | 2 |
| Unrolled | 25 | 0.006 | 0.039 | 1.606 | 0.063 | 0.014 | 1.726 | 2.305 | 4.935 | 44 |
| Unrolled | 50 | 0.006 | 0.040 | 1.428 | 0.272 | 0.028 | 1.775 | 1.914 | 6.340 | 19 |
| Unrolled | 75 | 0.006 | 0.040 | 0.686 | 1.306 | 0.041 | 2.078 | 2.240 | 3.397 | 2 |
| Unrolled | 100 | 0.006 | 0.041 | 0.001 | 2.193 | 0.053 | 2.294 | 2.448 | 1.058 | 2 |
| Compact | 25 | 0.006 | 0.039 | 1.640 | 0.041 | 0.014 | 1.740 | 2.321 | 5.172 | 46 |
| Compact | 50 | 0.006 | 0.040 | 1.468 | 0.129 | 0.027 | 1.670 | 2.066 | 5.565 | 46 |
| Compact | 75 | 0.006 | 0.040 | 0.872 | 0.897 | 0.042 | 1.856 | 1.988 | 4.205 | 7 |
| Compact | 100 | 0.006 | 0.040 | 0.001 | 1.936 | 0.054 | 2.037 | 2.191 | 0.471 | 2 |
| Compact ×2 | 25 | 0.006 | 0.037 | 1.713 | 0.028 | 0.013 | 1.797 | 1.896 | 3.307 | 4 |
| Compact ×2 | 50 | 0.006 | 0.039 | 1.558 | 0.018 | 0.025 | 1.647 | 1.701 | 2.932 | 41 |
| Compact ×2 | 75 | 0.006 | 0.044 | 0.841 | 0.877 | 0.040 | 1.809 | 1.924 | 3.113 | 10 |

### Qwen gate/up · Default

| Kernel | Mali % | Pack | Submit | ARM | Wait | Copy | Wall | p95 | CPU | Wins / 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARM | 0 | 0.005 | 0.001 | 2.489 | 0.007 | 0.001 | 2.503 | 2.572 | 8.010 | – |
| Extract | 100 | 0.007 | 0.050 | 0.001 | 3.664 | 0.078 | 3.799 | 3.997 | 2.040 | 0 |
| Signed | 25 | 0.006 | 0.043 | 2.492 | 0.028 | 0.019 | 2.588 | 3.184 | 8.657 | 40 |
| Signed | 50 | 0.006 | 0.042 | 2.408 | 0.145 | 0.039 | 2.639 | 3.062 | 9.152 | 13 |
| Signed | 75 | 0.006 | 0.044 | 1.306 | 1.627 | 0.060 | 3.042 | 3.222 | 5.573 | 0 |
| Signed | 100 | 0.020 | 0.043 | 0.001 | 3.290 | 0.077 | 3.431 | 3.601 | 1.107 | 0 |
| Unrolled | 25 | 0.006 | 0.041 | 2.402 | 0.170 | 0.020 | 2.639 | 3.283 | 8.502 | 33 |
| Unrolled | 50 | 0.006 | 0.042 | 2.390 | 0.147 | 0.039 | 2.625 | 3.078 | 8.715 | 17 |
| Unrolled | 75 | 0.006 | 0.041 | 1.360 | 1.523 | 0.060 | 2.989 | 3.182 | 5.757 | 0 |
| Unrolled | 100 | 0.006 | 0.044 | 0.001 | 3.260 | 0.077 | 3.388 | 3.565 | 1.066 | 0 |
| Compact | 25 | 0.006 | 0.041 | 2.472 | 0.070 | 0.019 | 2.608 | 3.247 | 8.755 | 40 |
| Compact | 50 | 0.006 | 0.044 | 2.278 | 0.072 | 0.037 | 2.438 | 2.885 | 8.376 | 51 |
| Compact | 75 | 0.006 | 0.041 | 1.462 | 1.035 | 0.060 | 2.604 | 2.763 | 6.717 | 8 |
| Compact | 100 | 0.006 | 0.041 | 0.001 | 2.757 | 0.078 | 2.883 | 3.063 | 0.513 | 1 |
| Compact ×2 | 25 | 0.006 | 0.039 | 2.620 | 0.039 | 0.019 | 2.723 | 2.788 | 5.121 | 1 |
| Compact ×2 | 50 | 0.006 | 0.041 | 2.403 | 0.023 | 0.036 | 2.509 | 2.584 | 4.624 | 31 |
| Compact ×2 | 75 | 0.006 | 0.048 | 1.652 | 0.828 | 0.059 | 2.592 | 2.685 | 4.957 | 7 |

## Reproduction and data

I used the [pinned GGML build and MIT notice](README.md#reproduction).
In a new private directory set K to the absolute parent of src and
build, src to this graph directory, model to the GGUF path and label
to gemma or qwen. I built on the board. The shader requires the
integer dot product extension and a compiler with GL_EXT_integer_dot_product.
The graph can fall back to CPU. The measurement harness requires
actual GPU coverage before accepting results.

    export K MESA_SHADER_CACHE_DISABLE=true OMP_NUM_THREADS=4
    unset OMP_WAIT_POLICY GOMP_SPINCOUNT
    bash "$src/dot.sh" split
    taskset -c 4-7 python3 -IB "$src/arm_watch.py" pair.freq env \
        LD_PRELOAD="$PWD/pair_cpu.so" ./pair "$model" "$label" gpu > pair.log
    grep -qx identity pair.log
    taskset -c 4-7 python3 -IB "$src/arm_watch.py" graph.freq env \
        LD_PRELOAD="$PWD/libggml-cpu.so.1" ./split "$model" "$label" > graph.log
    grep -qx identity graph.log

I ran each command under the external guard with a separate log.
For passive runs export OMP_WAIT_POLICY=PASSIVE and GOMP_SPINCOUNT=0
before the pair command. The private libraries support one model
with serialized requests. I used the [existing hook](hook.inc)
and [resident descriptors](resident.py) in a separate build.
The source GGML tree and the installed libraries stay unchanged.

[Individual runs and SHA-256 digests](dot_runs.txt) use ns and KiB.
Build 1 is the pilot, 2 the corrected pair test and 4 the graph.
The current script builds both executables. Each run ends in identity.

- Setup gives width, path, GPU columns, queue setup time, weight
  packing wall time and packing CPU time.
- Pair gives width, text index, round, path (−1 for ARM, 0 to 4
  in table order), GPU columns and the seven mean-time fields in
  the table, excluding p95 and wins.
- Graph gives text index, mode, round, prompt tokens, GPU jobs,
  uploads, prefill, decode and request wall times, the same CPU
  times and process peak RSS. Mode 0 is the original calculation,
  1 the ARM control, 2 the split, 3 rejection and 4 recovery.
  Round zero covers qualification and first use.
