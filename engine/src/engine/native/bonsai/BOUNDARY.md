# Which partial sums can I merge?

I checked five synthetic Q2_0 by Q8_0 products against GGML on the
ROCK 5B+ A76 cores. I used the 4,096-element dot function and padded
the unused positions with zeros. Each final FP32 result matched byte
for byte. This is a CPU check of the representation. I have yet to
verify a scaled DPU accumulator on this hardware.

| Case | What I changed | GGML |
| --- | --- | ---: |
| first | A dot of 127 in the first half, scale 1 | 127 |
| second | The same dot moved to the second half, scale 2 | 254 |
| tie | Add 1 to 2²⁴ in lane 0 and subtract 2²⁴ | 0 |
| separate | Put the 1 in lane 1, keep cancellation in lane 0 | 1 |
| extremes | Alternate −128 and 127 against code 3 (weight 2) | −32 |

In the first pair both scale arrays and the unscaled K64 sum are
identical. A single integer sum cannot distinguish them. In the next
pair even the two half sums agree for each block. FP32 rounds the
tie in lane 0 to 2²⁴, while lane 1 can retain 1. I therefore reject
both shortcuts. The [Inkling integer bound](../placement/ACCUMULATE.md)
does not apply here.

[Intermediate states](boundary.txt) give the four scalar reference
lanes after each half of the two active blocks in hexadecimal floating
point. I compared the final value with GGML. Its internal lanes were
not observable through the dot interface.

I used the [same GGML build](PANELS.md#reproduction) and ran this
check on CPUs 4–7 under the board guard. From a fresh build directory,
with K set to the GGML source tree and src to this directory, I used

```sh
g++ -std=c++17 -O3 -mcpu=cortex-a76 -ffp-contract=off -Wall -Wextra \
  -I"$K/src/ggml/include" "$src/boundary.cpp" -L"$K/build/bin" \
  -Wl,-rpath,"$K/build/bin" -lggml -lggml-cpu -lggml-base -o boundary
taskset -c 4-7 python3 -IBu "$src/a76.py" cpu.freq ./boundary
```
