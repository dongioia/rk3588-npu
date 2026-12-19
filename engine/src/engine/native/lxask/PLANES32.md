# T5.27 · Native K32 partials and Q4_K corrections on RK3588

I kept lxask on the A76s. None of the seven hybrid modes beat the
same-boot CPU mean for a complete request. The fastest hybrid, D,
took 1,711.18 ms versus 1,709.42 ms for C. The 1.76 ms gap is too
small for a reliable ranking from four requests. The selector chose
CPU in all three blocks before the second prompt.

## Where the time went

* R reduced the time spent combining K64 results from 8.90 to
  7.55 ms across three blocks, a 15.2% saving against D on this boot.
  The three blocks still took 143.21 ms versus 141.86 ms on P.
  Holding all other costs constant, R would need less than 6.19 ms
  for reduction to win. R saved time in the blocks but had a higher
  whole-request mean than D.
* K32 removed the repeated dots. M took 11.18 ms to reduce, N took
  10.95 ms and staging in G brought it down to 9.44 ms. Even G took
  longer than R. Doubling partial output outweighed the benefit in
  this comparison. I cannot isolate memory stalls from task overhead.
* B took 6.20 ms for only 16 rows. The earlier 6.22 ms target was
  for 32 rows. B left more work on the CPU and lost 4.96 ms across
  the three blocks against P.
* The exposed wait was at most 0.03 ms on average. Y had the longest
  Rocket window at 1.88% of prefill and the slowest hybrid response.
  A longer queue alone offers little benefit here. I would first
  test exact pair accumulation before writing partials to memory.

## How I split the up projection

I measured complete resident requests. Only the up projections in blocks
0, 13 and 26 can use Rocket. Each core handles 1,536 of the first 4,608
output channels. The four A76s handle the rest, including any remaining
rows of the 64-token prefill. They also run decode. I kept Mali clocked
and left its queue idle to isolate the cost of reading Rocket results.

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

For adjacent dot products x and y with integer scales a and b,
D and R compute a(x+y) + (b−a)y. M, N, G, Y and B get x and y
separately from Rocket and compute ax + by. This removes the second
dot product on the A76s. Both paths use one floating-point FMA per
pair in GGML order and subtract the minimum correction separately.
I disabled implicit FP contraction. Each 32-element activation sum fits
in signed 16 bits even at −128 × 32. I multiply by the six-bit minima
and accumulate into signed 32 bits. Four GGML threads each reduce
384 channels per core after the CPU tail, writing directly to GGML.

At 32 rows each projection produces 13.5 MiB of INT32 partials for
K64 and 27 MiB for K32. Both use three submissions per projection.
The number of tasks goes from 72 to 144. These sizes count payload
once and exclude cache effects. I did not measure DRAM bandwidth.

## Resident requests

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

I used C with the hook disabled as the same-boot control. Unmodified
llama.cpp averaged 1,683.76 ms on the ordinary boot with the same model,
warm prefix and A76 affinity. That run supplied the reference logits.
Boot and thermal history differ.

## Placement on the held-out question

I chose PPP for blocks 0, 13 and 26 respectively using the date
question only. I froze those choices before running the kernel question.
H uses the selected route. I compare it only with the kernel runs.

| Mode | Run 1 ms | Run 2 ms | Mean ms | Prefill ms |
| --- | ---: | ---: | ---: | ---: |
| C | 1,764.49 | 1,767.26 | 1,765.88 | 1,292.70 |
| P | 1,781.99 | 1,767.99 | 1,774.99 | 1,292.70 |
| H | 1,766.09 | 1,766.58 | 1,766.34 | 1,292.95 |

## Three full layers

I used P as the CPU timing control. Each row gives the sum across
blocks 0, 13 and 26 averaged over four requests. Gate and up are
wall times. GGML CPU sums time on the four threads during gate and up.
The last column counts reduction CPU time on those same threads in all hybrid modes.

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

Mean layer times by prompt in ms, date / kernel version.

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

## Accelerator times

| Mode | Provider ms | Exposed wait ms | Team reduction ms | Mali ms | Rocket window ms | Window / prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 16.41 | 0.03 | 11.18 | — | 13.86 | 1.06% |
| N | 18.09 | 0.03 | 10.95 | — | 15.30 | 1.17% |
| D | 13.49 | 0.03 | 8.90 | — | 10.92 | 0.84% |
| R | 13.56 | 0.03 | 7.55 | — | 9.60 | 0.74% |
| G | 15.07 | 0.03 | 9.44 | — | 13.30 | 1.02% |
| Y | 26.93 | 0.02 | 25.43 | — | 24.56 | 1.88% |
| B | 12.43 | 0.03 | 6.20 | — | 9.51 | 0.73% |

I checked 306 token IDs and 46,492,416 float32 logits bit for bit
against the stock reference. Before timing I checked 4,558,848 values
from nine complete K64 up projections and nine K32 first banks against GGML and 86,016 padding
values against zero. I counted 333 submissions and 12,960 tasks.
The interrupt delta matched after excluding 141,054 qualification jobs.
I recorded 469 guard checks and 69 independent samples with
both A76 clusters at 2.4 GHz and Mali and Rocket at 1 GHz. Inference
ran on CPUs 4 through 7.

## Separate quantization screen

For each adjacent pair I divided its two integer scales by their
greatest common divisor (one for two zeros). I multiplied the original
four-bit codes by these reduced scales. In 72,027 of 331,776 pairs
(21.71%), the resulting range was at most 255. Those pairs
could fit one signed byte per weight after a common offset. Recovering
the integer dot still needs an activation-sum correction. This test
does not establish that whole tiles can use one dot.

I also reconstructed weights from the existing Q4_K file and rounded
them to symmetric INT8 with a maximum magnitude of 127. I kept Q8_K
activations and compared 32 rows × 288 channels per block to the
captured GGML projection. I took channel 16i + (i mod 16) for i from
0 to 287. These trials ran outside the timed graph. They measure local
projection error, not output quality, latency or accuracy against
original floating-point weights.

| INT8 group | Planes | Payload at 32 rows | Relative L2 block 0 | Block 13 | Block 26 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 48 | 27 MiB | 0.468% | 0.521% | 0.502% |
| 64 | 24 | 13.5 MiB | 0.533% | 0.585% | 0.580% |
| 128 | 12 | 6.75 MiB | 0.570% | 0.645% | 0.647% |

Payload assumes one INT32 plane per group and no internal accumulation.
All three formats changed the projection. I excluded them from routing.
The log gives RMSE, relative L2 and maximum absolute error in that order.
## Reproduction and limits

I followed the [resident build](README.md) with
`LX_SPLIT=planes32 bash build.sh "$PROMPT_RS" "$WORK"` in a fresh directory.
I ran write with the original libraries, then host and rocket with the
private backend. Host simulates integer products. I repeated host after
formatting and packaging the source. Interactive inference stays on CPU.

I ran CPMNDRGYB and its reverse on the date question. A candidate had
to beat P twice on the same full block. I picked the lowest sum among
qualifying candidates, otherwise P. I ran H, the reverse sequence,
the forward sequence and H on the kernel question. Two prompts and
two runs per prompt give limited evidence about small differences.

The [log](planes32/measurements.json) records the route, shared rows
(always zero), reduction wall time and summed reduction CPU time.
The provider timer excludes reduction. The Rocket window includes
host work up to the last output callback. It gives an upper bound
on time spent executing these projections on Rocket during prefill.
I did not measure hardware busy cycles. See [T5.26](TEAM.md) for
the previous scheduling experiment. Mode letters are local to each test.
