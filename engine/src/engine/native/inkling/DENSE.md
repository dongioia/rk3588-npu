# Exact dense projection on RK3588

I isolated the first attention gate of Inkling 2 Mini using the 128-token A
input, its actual normalized activations and the original Q8_0 weights.
The operation has 128 rows, 2,304 inputs, 3,072 outputs and 72 scale
groups. This tests a wider operation than the [routed experts](TRIAD.md).
The experiment does not enable device execution in the session.

## Numerical contract

The pinned GGML build uses llamafile for this batch. Its ARM matrix path
accumulates four lanes in group order, then sums adjacent pairs and
combines them. The standalone vector dot splits odd and even groups. It
gave different low bits and was rejected as an oracle. Each device pass
keeps bytes 4L through 4L+3 and 16+4L through 19+4L in each group for lane
L. All other activation bytes are zero. I use the original quantizer and
FP16 block scales. The CPU multiplies each signed partial by the combined
scale in GGML order. No tolerance, requantized weights or approximate
summation are used.

On Mali, one recorded Vulkan dispatch covers all groups for a lane.
On Rocket, [planes.py](planes.py) generates an isolated translation unit
from the pinned rocket-userspace provider. The additional gather keeps
each group separate. Three workers use the existing batched submission
API. No chained tasks or driver changes are needed. This follows the
grouped submission idea discussed in [TRIAD.md](TRIAD.md). No code
from the comparison projects was imported.

## Results

Three trials per backend, milliseconds. Each trial compared all 393,216
output words against the full GGML matrix operation. The SHA-256 digest
of the resulting float32 array was
`712297a302f122478173871ba4e55abe37f04a9fb33f77216564af47b66514bd`.

| Path | Device call times | Projection times | Median ms |
| --- | --- | --- | ---: |
| GGML, four A76, Mali session | — | 17.500 / 17.147 / 17.040 | 17.147 |
| Mali-G610 | 129.491 / 128.905 / 129.040 | 475.740 / 478.617 / 472.219 | 475.740 |
| GGML, four A76, Rocket session | — | 17.488 / 17.052 / 17.035 | 17.052 |
| Rocket | 249.341 / 250.177 / 248.233 | 581.527 / 567.256 / 568.973 | 568.973 |

Device calls include waits and applicable provider work. Projection
times include masking, dispatch, readback and reduction. They exclude
initial activation quantization, weight preparation, allocations and
device setup. GGML computes from float inputs including quantization.
Even with this advantage the device calls alone exceed CPU time.
The 180 successful Rocket submissions represented 10,368 tasks and
exactly 10,368 additional interrupts. A group plane set takes 108 MiB,
reused four times. Moving 432 MiB of partial results per projection
is a major cost. Keep this shape on CPU. A useful next experiment
would have to reduce on the device before readback while preserving
the accumulation order. These data do not establish device performance
for other shapes or complete inference.

## Reproduction

Use the [provider build](ROCKET.md) and [pinned GGML](README.md).
Run `bash build_dense.sh MODEL INPUT NEW_DIRECTORY` under the CPU guard
with OUT and INKLING_GGML set. Keep the fixture private. Only inside a
qualified Rocket session with clocks, memory, temperature, interrupts
and restoration monitored, run the same binary with OMP_NUM_THREADS=4
using `taskset -c 4-7 ./dense rocket gate.routed rocket.f32`.
Compare the file against gate.f32 and the task count against the IRQ
delta. The binary itself does not configure or guard hardware.

The device monitor recorded 871 samples at 1 GHz, peaking at 70.23 °C.
The provider returned to 200 MHz with an empty restoration error list.
On the first return to the ordinary kernel the guard stopped for a
boot-time audit suppression. No CPU benchmark ran on that boot. A
fresh ordinary boot passed the unmodified guard before CPU validation.

## Clock check

A second Mali run with 25 ms polling returned the same output hash.
All 60 observations showed a GPU devfreq value of 1 GHz, the highest
advertised step, with minimum and maximum both set to 1 GHz. Projection
times were 474.168, 477.702 and 461.580 ms. The NPU operating-point
table also ends at 1 GHz. During the dedicated Rocket run the monitor
checked the SCMI clock and devfreq bounds, reusing readings between
polls. The 871 records are not 871 independent frequency reads.
Each backend was qualified separately. These measurements do not
establish simultaneous sustained peak frequency on all three devices.
