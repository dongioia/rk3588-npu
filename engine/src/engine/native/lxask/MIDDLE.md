# T5.19 — Four-token lxask projections on RK3588

I kept the A76 path as the default. Splitting three intermediate
projections increased mean latency by 19.51 ms, or 2.05%. Both
hybrid passes were slower than both CPU passes on each request.

| Resident request | CPU, ms | Hybrid, ms |
| --- | ---: | ---: |
| Date | 584.65 | 611.28 |
| Disk space | 759.89 | 775.35 |
| Top five processes by memory | 1,776.55 | 1,800.01 |
| Kernel version | 743.68 | 752.59 |
| Line count | 900.08 | 923.18 |
| Mean | 952.97 | 972.48 |

The first token took 284.79 ms on CPU and 307.70 ms on the hybrid
path. Subsequent CPU decode rates were 16.76 and 16.85 steps/s,
including the end marker. The decode code was identical. I would
treat the small difference as run variation.

I checked 68 predictions per pass against the original resident
llama.cpp library in C, H, H, C order. All 41,326,592 float32 logits
and 272 token IDs matched bit for bit. [Raw measurements](middle/measurements.json)
include both repetitions. The timed requests used 30 mixed tiles.
Six more tiles came from warmup. I counted 36 Vulkan dispatches,
540 Rocket submissions and 31,104 tasks. The interrupt delta matched
after excluding 141,054 interrupts from the separate qualification.

## Where the time went

| Per mixed projection | Mean ms |
| --- | ---: |
| Prepare and launch | 0.139 |
| Asynchronous Rocket call | 6.554 |
| Wait for device results after CPU work | 4.639 |
| Combine partials on four A76 cores | 2.951 |

In the preliminary Mali test with scalar emulation of the Rocket
dots, moving the reduction from one core to four and using NEON
cut the five-request reduction time from 323.78 to 46.24 ms.
With real hardware, waiting for the two devices and reducing the
partials still costs about 7.59 ms per projection.

The timed Rocket calls covered 196.62 ms of 9,724.81 ms across ten
hybrid requests, or 2.02%. This bounds the share of request time
available for this synchronous Rocket workload. The provider span
includes host work. I found no usable per-engine busy counter in
the client's fdinfo output. I cannot infer hardware occupancy from
the clock rate, task count or worker waits.

The 30 measured Rocket calls represent 849,346,560 useful integer
multiply-accumulates. The next opportunity is to amortize submission
and readback across longer prefill batches or independent requests.
The single-request decode dependency rules out feeding four successive
unknown tokens at once.

I recorded 200 guard checks and 30 independent clock samples on
the T5.17 experimental boot. Both A76 clusters reported 2.4 GHz,
Mali and Rocket 1 GHz. Only CPUs 4 through 7 were eligible. SSH
timed out during collection. I recovered the same boot's saved
results without rerunning the benchmark and checked the return to
the ordinary boot.

## What changed

I moved work from the output head to the Q4_K feed-forward up
projection in blocks 0, 13 and 26. For a batch of at least five
uncached tokens I send the first four to both accelerators. Rocket
computes channels 0 through 4,607 and Mali computes the remaining
4,352. The four A76 cores work on the rest of the batch and then
combine the partials. The CPU handles smaller batches, single-token
decode and the output head. This experiment isolates the intermediate
split from the Q6_K experiment in [T5.18](README.md).

Each Rocket call covers four real activation rows and 48 groups of
32 elements. I removed the zero padding from the earlier output
projection. The two projections have different quantization formats.
Using every input slot says nothing about the fraction of time the
device spends computing.

I unpack the original four-bit codes for integer dot products. The
A76 workers apply each group's original six-bit scale, combine pairs
of groups in integer arithmetic and use fused multiply-add in the
order of the pinned ARM kernel. The minimum correction uses a
separate multiply and subtract. Each worker reduces a disjoint
quarter of the output after the device fences. The native adapter
requires four workers and contiguous inputs. I used the same
llama.cpp revision, model, prompt, sampler and oracle as in T5.18.

## How to read the measurements

I excluded one warm request per pass from timing. The logit checks
and hardware counts include it. C and H mean CPU and hybrid. Request
rows list the question index, prediction count including the end
marker, first token time and total time in milliseconds.

Each profile row lists the measured projection count and cumulative
milliseconds for input preparation and dispatch, the Rocket provider
call, exposed waits for both devices and the parallel reduction.
The provider runs asynchronously and overlaps other phases. Worker
rows give the worker number followed by input packing, command
generation, synchronization, submission, wait and readback in
milliseconds. These are elapsed times on host threads. They include
scheduling and driver costs. Adding them across workers would count
overlapping time more than once.

To repeat the experiment, use the [T5.18 build prerequisites and
guarded runs](README.md#reproduction-on-a-guarded-rock-5b) with
`LX_SPLIT=middle bash build.sh "$PROMPT_RS" "$WORK"` in a fresh
directory. The default build still selects the T5.18 adapter.
The measurements apply to the pinned model and the five short
requests on this board.
