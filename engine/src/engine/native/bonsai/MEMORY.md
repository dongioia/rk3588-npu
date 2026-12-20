# Copying the gate partials cost 44.88 ms

I measured the first Bonsai 9B gate slice on my ROCK 5B+ running
Linux v7.4-rc4 with the [local patches](../../../../../kernel/README.md).
Copying lost all eight pairs. It added 32.96 to 57.95 ms per projection.
I will keep reading the synchronized mapping directly and test the
NEON loop that rearranges the partials.

| Projection | Mean ms | Median ms | Range ms |
| --- | ---: | ---: | ---: |
| A · packed A76 | 14.774 | 14.655 | 14.643–15.139 |
| V · Mali | 29.213 | 29.108 | 28.644–29.903 |
| R · Rocket direct | 145.175 | 145.012 | 135.497–156.743 |
| C · Rocket with copy | 190.059 | 192.104 | 182.419–196.289 |
| W · both reductions, immediate RAM read | 306.619 | 307.143 | 288.002–321.286 |
| E · both with cache pressure | 667.782 | 670.285 | 658.842–673.765 |

All 147,456 FP32 values matched GGML byte for byte on every pass,
including warmups. This isolates a prefill operation. I did not
time prompt processing, generation or whole requests here.

## What changed with the read order?

| Interval | Wall ms | CPU ms | M cycles | M instructions | M cache misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| W direct | 71.07 | 70.04 | 149.46 | 80.59 | 7.71 |
| W copy | 23.39 | 23.13 | 49.44 | 12.60 | 0.73 |
| W RAM | 73.33 | 72.36 | 154.52 | 80.59 | 7.65 |
| E direct | 88.45 | 86.97 | 186.04 | 80.59 | 7.71 |
| E copy | 24.42 | 24.21 | 51.76 | 12.60 | 0.73 |
| E RAM | 91.31 | 89.79 | 192.03 | 80.59 | 7.65 |

These are means across 24 worker observations per row. In W,
RAM took 5.75 ms longer when I ran direct first and 1.24 ms less
when I ran RAM first. With cache pressure the differences were
+3.14 and +2.59 ms. I cannot isolate arithmetic from stalls with
these measurements. I found no consistent saving from ordinary RAM.

## How I measured it

I used the [same two snapshots](PANELS.md#reproduction), the first 2,304
columns of gate 0 on 9B, M64 K4096, Q2_0 weights and Q8_0 activations.
Each of three workers reads eight planes of 768 × 64 signed 32-bit
partials for each of 64 blocks. That is 288 MiB per projection.
A copy adds a 288 MiB destination write and a 288 MiB read from RAM.
These are logical counts. I did not measure DRAM traffic.

I ran five rounds per input and excluded round zero for each.
I reversed the order each round and started the second input in
reverse order. A, V, R and C time the packed A76, Vulkan, direct
Rocket and copy plus RAM projections with no inner timers. They
include the buffer waits where applicable. I excluded weight setup
and GGML verification. I held worker count, lane order and scales
fixed between R and C.

In W and E I ran both reductions before reusing the synchronized
buffer. Each had independent accumulators. I checked the copy
byte for byte and compared both results with GGML. In W the RAM
read immediately follows the copy. In E each worker touched one
byte per 64 bytes of an 8 MiB scratch array before each reduction.
That adds cache pressure. I cannot guarantee a cold cache.
I excluded those touches and the byte check from worker intervals.
The full W and E times include both consumers and these extra checks.
Their difference from R includes more work than the cost of timing.

I checked user PMU access on CPU 4 with
`taskset -c 4 perf stat -e cycles:u,instructions:u,cache-misses:u true`.
I read these events as a group per thread. The counts include
measurement overhead and the generic cache event has no DRAM byte
interpretation. I did not correct for potential multiplexing.

To reproduce the host check, follow the [build steps](PANELS.md#reproduction)
in a fresh directory with `BONSAI_MEMORY=1 bash build_gate.sh "$root/snapshot" "$root/memory"`.
Use the same guarded board procedure for the hardware run.
Run `python3 -B analyze_memory.py` and `python3 -B test_memory.py`
to check [the records](memory.txt). Each compare row gives input,
round, mode, ms and mismatch count. Each memory row gives input,
round, mode, column slice and three groups for direct, copy and RAM.
Each group holds elapsed ns, thread CPU ns, cycles, instructions
and cache misses summed over 64 blocks. Worker intervals overlap.

All 63 joint samples showed both A76 clusters at 2.4 GHz and Mali
and the NPU at 1 GHz. I restricted benchmark threads to CPUs 4–7.
I counted 7,680 submissions and 61,440 interrupts across three cores
(20,512, 20,480 and 20,448). I verified the return to my usual kernel.
