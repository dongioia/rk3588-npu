# T5.26 · Scheduling Rocket reduction on the GGML team

I kept CPU inference as the default. The selector chose the A76s
in all three blocks. No hybrid method beat CPU on both calibration
runs in any block. On the second prompt, CPU also had the lowest
mean in each block. This test covers two prompts and three blocks.

D had the fastest hybrid response at 1,713.17 ms. That was 2.20 ms
slower than the same-boot CPU control. Two runs per prompt cannot
resolve such a small difference reliably. The selected route H was
also CPU only. Its two kernel runs differed by 32.30 ms.

## What moved off the critical path

* Moving reduction from three Rocket workers (N) to the four GGML
  threads (D) cut gate from 48.41 to 37.34 ms. Up rose from 27.00 to
  36.59 ms. The three complete blocks saved 1.70 ms. GGML plus
  separate callback CPU time was 281.98 ms in N. In D the 286.22 ms
  of GGML time already includes the 39.70 ms of reduction CPU time.
  The change moved work between threads without reducing CPU time.
* Reusing the Q8_K prefix (R) still requires interleaving it into the
  GGML layout. The three blocks took 147.76 ms versus 146.04 in D.
  With the same 32 Rocket rows, giving the remainder to Mali (G)
  took 151.06 ms. The shortest Rocket window did not predict
  the fastest response.
* D spent 10.24 ms in team reduction and trailed CPU by 4.02 ms
  across three blocks. Holding all other timings fixed, reduction
  would have to fall below 6.22 ms to beat CPU. That is a target
  for a kernel experiment, not a measured speedup. I would profile
  odd-dot recomputation, minimum correction and output writes
  separately before expanding to more blocks.

## Resident model

C and P are the CPU controls. M and N reduce in Rocket workers.
D, R, G, Y and B use the four GGML threads. The methods table
below gives the exact split.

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

I used C with the hook disabled as the same-boot control. Unmodified
llama.cpp averaged 1,684.95 ms on the ordinary boot with the same model,
warm prefix and A76 affinity. That run supplied the reference logits.
Boot and thermal history differ.

## Placement on the held-out question

I chose PPP for blocks 0, 13 and 26 respectively using the date
question only. I froze those choices before running the kernel question.
H uses the selected route. I compare it only with the kernel runs.

| Mode | Run 1 ms | Run 2 ms | Mean ms | Prefill ms |
| --- | ---: | ---: | ---: | ---: |
| C | 1,772.71 | 1,772.95 | 1,772.83 | 1,297.34 |
| P | 1,772.79 | 1,769.40 | 1,771.10 | 1,298.78 |
| H | 1,766.65 | 1,798.95 | 1,782.80 | 1,291.96 |

## Three full layers

I used P as the CPU timing control. Each row gives the sum across
blocks 0, 13 and 26 averaged over four requests. Gate and up are
wall times. GGML CPU sums time on the four threads during gate and up.
The last column counts reduction CPU time on those same threads in
D/R/G/Y/B. In M and N it counts the separate Rocket workers.

| Mode | Layers ms | vs. P | Gate ms | Up ms | GGML CPU ms | Reduction CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 142.02 | +0.00% | 34.91 | 34.47 | 272.02 | — |
| M | 152.42 | +7.32% | 51.83 | 27.65 | 243.66 | 36.68 |
| N | 147.74 | +4.03% | 48.41 | 27.00 | 248.28 | 33.70 |
| D | 146.04 | +2.83% | 37.34 | 36.59 | 286.22 | 39.70 |
| R | 147.76 | +4.04% | 37.32 | 37.45 | 286.15 | 39.86 |
| G | 151.06 | +6.37% | 48.13 | 30.45 | 280.59 | 41.65 |
| Y | 158.89 | +11.88% | 38.90 | 47.75 | 333.13 | 119.14 |
| B | 146.09 | +2.86% | 37.11 | 35.87 | 281.95 | 20.43 |

Mean layer times by prompt in ms, date / kernel version.

| Mode | 0 | 13 | 26 |
| --- | ---: | ---: | ---: |
| P | 47.49 / 47.69 | 47.05 / 46.78 | 47.40 / 47.62 |
| M | 53.68 / 51.14 | 48.77 / 49.84 | 50.61 / 50.79 |
| N | 49.94 / 49.19 | 48.70 / 49.63 | 49.16 / 48.86 |
| D | 49.50 / 48.77 | 48.36 / 48.07 | 48.74 / 48.63 |
| R | 51.54 / 49.05 | 48.70 / 48.27 | 49.02 / 48.94 |
| G | 51.58 / 50.24 | 49.89 / 51.28 | 49.17 / 49.97 |
| Y | 54.88 / 53.51 | 52.97 / 52.01 | 52.27 / 52.13 |
| B | 49.54 / 49.37 | 48.72 / 47.55 | 48.50 / 48.49 |

## Accelerator times

| Mode | Provider ms | Exposed wait ms | Team reduction ms | Mali ms | Rocket window ms | Window / prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 67.14 | 0.73 | — | 47.84 | 46.03 | 3.51% |
| N | 34.96 | 0.03 | — | — | 10.10 | 0.78% |
| D | 13.90 | 0.03 | 10.24 | — | 10.83 | 0.84% |
| R | 14.65 | 0.03 | 10.81 | — | 10.80 | 0.83% |
| G | 47.05 | 0.12 | 11.91 | 47.58 | 46.21 | 3.55% |
| Y | 17.56 | 0.02 | 30.73 | — | 13.66 | 1.04% |
| B | 9.97 | 0.03 | 5.43 | — | 8.43 | 0.65% |

I checked 306 token IDs and 46,492,416 float32 logits bit for bit
against the stock reference. Before timing I checked 3,010,560 values
from nine complete up projections against GGML and 86,016 padding
values against zero. I counted 306 submissions and 7,344 tasks.
The interrupt delta matched after excluding 141,054 qualification jobs.
I recorded 467 guard checks and 67 independent samples with
both A76 clusters at 2.4 GHz and Mali and Rocket at 1 GHz. Inference
ran on CPUs 4 through 7.

## How I assigned the work

I ranked the measured wall time of each full block, including gate
and up, instead of ranking devices by peak throughput. For each
block I kept CPU as the fallback. I considered only methods faster
than P on both calibration runs, chose the lowest sum and froze the
result before the second question. If a candidate ties CPU on
either run it does not qualify. This is a benchmark policy for two
fixed prefill shapes, not a production scheduler.

| Mode | Rows | Remaining 4,352 columns | Reduction | Reuse Q8_K for CPU remainder |
| --- | ---: | --- | --- | --- |
| C | 0 | All columns on CPU, hook off | — | — |
| P | 0 | All columns on CPU, timing on | — | — |
| M | 32 | Mali | Rocket workers | — |
| N | 32 | A76 | Rocket workers | No |
| D | 32 | A76 | GGML team | No |
| R | 32 | A76 | GGML team | Yes |
| G | 32 | Mali | GGML team | — |
| Y | 64 | A76 | GGML team | Yes |
| B | 16 | A76 | GGML team | Yes |

For each hybrid block I launch the first 4,608 columns of up on
Rocket as gate begins. Mali starts alongside Rocket in M and G.
The A76s handle gate, all other rows, and single-token decoding.
I kept the [T5.25 layer boundaries](COLUMNS.md) and four-row K64
correction. Both prompts recompute 64 real tokens after a warm prefix.

The deferred path uses one weight bank at a time. After output
synchronization the worker records a pointer into the context's
scratch buffer. I join the provider before reading those buffers.
Each GGML thread takes 384 columns from each of three Rocket slices
and reduces into its own output columns. The GGML barrier ends all
reads before the next submission can reuse the scratch. This path
avoids the full float merge copy. It requires a single active graph
and context with no intervening submission or scratch eviction.

For R, Y and B I reuse the previously quantized activation prefix
when the GGML backend prepares the remaining columns. I interleave
the existing Q8_K bytes, scales and block sums for its four-row
kernel. During host verification I compare the packed bytes with
the original GGML quantizer. The unchanged gate and other rows
still use GGML's normal packing. The CPU remainder still needs its
contiguous output scratch. I skip preparing Vulkan inputs when
Mali has no assigned work.

## Reproduction and limits

I followed the [resident build](README.md) with
`LX_SPLIT=team bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
I used write with original libraries, then host and rocket with the
private backend. Host checks simulated integer outputs with real Mali.
I ran the physical cycle before formatting the source and repeated
host on the packaged build on the ordinary boot. The selector runs
only in rocket benchmark mode. Interactive requests stay on CPU.

I used CPMNDRGYB and its reverse on the date question. On the
kernel question I ran H, the reverse sequence, the forward sequence
and H. The placement decision is independent of the kernel question.
Two prompts cannot establish generalization across inputs.

The [log](team/measurements.json) follows [T5.25](COLUMNS.md).
Route lines list three assignments, shared activation rows, team
wall time and team CPU time in ms. The provider timer stops before
deferred reduction but includes direct correction in M and N.
The Rocket window ends at the last output callback and includes
host overhead. It bounds possible NPU work in these projections.
I did not measure per-core busy cycles or memory bandwidth.
