# Contiguous accumulators saved 19.69 ms per Bonsai gate

On the first 2,304 columns of the 9B prefill gate, changing the
state layout beat the direct baseline in all eight timed pairs.
The paired saving ranged from 7.97 to 30.90 ms. Packed A76 still
finished in about one eighth of the time. I kept Rocket experimental.

| Projection | Mean ms | Median ms | Range ms |
| --- | ---: | ---: | ---: |
| A · packed A76 | 15.757 | 15.562 | 15.536–16.439 |
| V · Mali | 29.826 | 29.968 | 28.316–30.783 |
| r · Rocket direct | 143.585 | 142.425 | 138.256–151.061 |
| l · four columns per vector | 140.822 | 142.593 | 126.465–151.666 |
| t · contiguous state | 123.893 | 126.835 | 112.142–136.908 |
| R · direct with clocks | 143.574 | 144.210 | 136.898–147.734 |
| L · four columns with clocks | 139.680 | 142.284 | 121.888–151.635 |
| T · contiguous with clocks | 123.745 | 123.860 | 108.891–131.753 |

The lane change alone had mixed results. The median paired difference
was +1.38 ms. Making the state contiguous then saved 16.93 ms on
average against that lane variant. Across the three Rocket variants
the mean effect of adding clocks ranged from −1.14 to −0.01 ms.
The paired differences had both signs. I cannot resolve timer cost
from that spread.

| Reduction per worker | Mean elapsed ms | Mean thread CPU ms |
| --- | ---: | ---: |
| R | 57.08 | 56.21 |
| L | 51.60 | 50.83 |
| T | 41.74 | 41.18 |

I checked all 147,456 FP32 values against GGML byte for byte in all
80 projections, including warmups. No differences. This test gives
no new full prefill, generation or whole request times.

## How I checked the two changes

I used the [same snapshots and dimensions](MEMORY.md) on the same
ROCK 5B+ running v7.4-rc4 with the local patch series. I kept all
512 INT32 planes, 288 MiB per gate. I changed the A76 reduction
after each worker had waited for its output buffer.

- R reads four columns from each of four dot lanes, writes them
  interleaved to the stack with ST4 and updates one vector per column.
- L uses one vector per lane across four columns. I multiply the
  weight and activation scales in the same order, then update each
  lane in the original sequence. I add lanes (0 + 1) and (2 + 3)
  before the final sum. The A76 assembly uses FMUL and FADD with
  no ST4 in this loop.
- T uses L with the state indexed by column group and then row.
  This makes successive updates contiguous instead of 36 KiB apart.

I timed each path with worker clocks on (uppercase) and off
(lowercase). The clock readings span the reduction and exclude the
buffer wait. I averaged the three workers within each projection.
They overlap, so adding them would overstate elapsed time.
A and V repeat the packed CPU and Mali controls. I ran five rounds
on each of two inputs and reversed the order each round and across
inputs. I excluded the first round per input. The projection includes
activation preparation, dispatch, synchronization and reconstruction.
I excluded resident weight setup and verification.

For the host check, use the [gate instructions](PANELS.md#reproduction)
with `BONSAI_LANES=1 bash build_gate.sh "$root/snapshot" "$root/lanes"`.
I used the same guarded run for the board. To check the
[records](lanes.txt), run `python3 -B analyze_lanes.py`.
Compare rows list input, round, path, milliseconds and mismatches.
Each lanes row gives input, round and path followed by elapsed and
thread CPU nanoseconds accumulated over 64 blocks for each worker.

All 41 joint samples showed both A76 clusters at 2.4 GHz and Mali
and the NPU at 1 GHz. I restricted benchmark threads to CPUs 4–7.
I counted 11,520 submissions and 92,160 interrupts across the three
cores (30,800, 30,712 and 30,648). I verified the return to my usual kernel.
