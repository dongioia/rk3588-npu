# Reusing A76 weights on Mali

The [first split experiment](GATE.md) measured GPU setup, packing
and execution separately. I wanted to know what happens on a cache
miss with an existing Vulkan queue and the A76 expert already packed.

I tried two layouts. Split transposes the CPU panels into the order
used by the original Mali shader. Direct keeps the CPU panel order
and changes the shader indexing. Both copy only the first 1,024
columns into mapped Vulkan storage. Neither shares a live CPU weight
allocation with a driver. The rest of the 50-row expert and all of
the 109-row expert stay on A76. The activation stays on A76 too.

## What a miss costs

| Layout | Packed CPU ms | GPU bank hit ms | Miss, one packing thread ms | Miss, four packing threads ms |
| --- | ---: | ---: | ---: | ---: |
| Split | 7.709 | 6.899 | 8.307 | 8.040 |
| Direct | 8.060 | 7.719 | 8.124 | 8.169 |

These are medians over 32 calls per mode. Each layout has its own CPU
control. All outputs matched the same two GGML fixtures bit for bit.
On a miss I overwrote the bank with the other expert before timing
the required refill and execution. This simulates a different resident
bank. It excludes any scheduler overhead and the cost of obtaining a
packed CPU expert in the first place.

For split, the four-thread refill took 1.207 ms and a warm hit saved
0.810 ms. Two comparable calls would cover that refill if the bank
stays resident. A single miss was slower than CPU. Copying the CPU
layout directly took only 0.383 ms with one thread but reduced the
benefit of a hit to 0.341 ms. The two GPU objects took 17.94 and
18.27 ms to create before any bank fill. I would reuse a queue across
experts and keep one-off work on CPU. There is no full-model claim.

The two measurements answer different questions. [First use](GATE.md)
includes Vulkan setup and decoding the original weights. This trial
assumes a live queue and already decoded CPU panels, and measures the
additional work to use them on Mali. The measured reuse threshold is
specific to this shape and memory layout.

## Reproduction

Use the [same two fixtures and prerequisites](GATE.md) and run
bash run_reuse.sh with the input directory and a fresh output directory
under the board guard. The generators specialize split.cpp. The
first generator also describes the earlier separate unpacking path.
The final two builds differ in their shader and weight layout.
I built both before timing to avoid any compiler gap between samples.
The test logs D for CPU, H for a hit, S for a serial refill and P for
a four-thread refill. Two warm-up rounds precede 32 measured rounds.
Run python3 trials_report.py reuse.txt to replay the [timings](reuse.txt).
