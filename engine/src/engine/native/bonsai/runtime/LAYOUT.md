# Interleaved Q2_0 on Mali

I transpose the sixteen two-bit codes in each 32-bit word once
when I upload weights. A shift and a mask pick the four codes
for one signed dot product. I changed the prefill reader too.
The CPU layout, GGUF, buffer sizes and accumulation order stay
the same. The plugin contains both the packer and its shaders.

I tested one ROCK 5B+ running S104-P with A76 cores 4–7 at
2.4 GHz and Mali-G610 at 1 GHz. Rocket was unloaded. For each
size I ran joint decode in two fresh processes, original order
first. I used the same worker, libraries and launcher. I ran
one untimed 64+16 check before timing one pass over four 9B
texts or two 27B texts. The first text also served as the check.

| Model | Order | Prefill s | Decode s | Decode range s | Steps/s | Forward s | CPU prefill s | CPU decode s | CPU forward s | Decode cores |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B | Original | 6.4239 | 3.8811 | 3.8054–4.0012 | 4.123 | 10.3050 | 21.1183 | 10.8661 | 31.9844 | 2.80 |
| 9B | Interleaved | 6.4183 | 3.1583 | 3.1383–3.1751 | 5.066 | 9.5766 | 21.1049 | 11.1497 | 32.2546 | 3.53 |
| 27B | Original | 22.1792 | 10.8311 | 10.8124–10.8497 | 1.477 | 33.0103 | 78.7640 | 39.1090 | 117.8730 | 3.61 |
| 27B | Interleaved | 22.1628 | 10.6493 | 10.6244–10.6742 | 1.502 | 32.8121 | 78.6651 | 39.3243 | 117.9894 | 3.69 |

9B, 4/4 faster decodes. Mean decode time changed by -18.62%, decode CPU time by +2.61% and forward time by -7.07%.

27B, 2/2 faster decodes. Mean decode time changed by -1.68%, decode CPU time by +0.55% and forward time by -0.60%.

I report means of forward passes only. CPU seconds sum worker
time across cores. I excluded loading, packing, sampling and
audit work. I did not measure cold requests or HTTP latency.
The fixed order and small sample limit the comparison. I keep
the original build as the default.

I checked all 17 choices and SHA-256 over 17 × 248,320 FP32
logits per request against stock GGML. I counted 120 submissions
per 9B step and 240 per 27B step. With [fault injection](reject_single.cpp)
after the first decode fence, I checked CPU recovery and the
next CPU request against two vectors each on both models.

## Reproduction

Follow the [9B build](README.md#build-and-run) or [27B build](WIDE.md).
Save the original plugin, then rebuild in the same tree with
`BONSAI_INTERLEAVE=1 TARGET=bonsai bash engine/build.sh`.
Use the original plugin for base and the rebuilt one for layout.
For recover, point BONSAI_TEST_PLUGIN at the rebuilt plugin and
install the rejection shim as mali.so in a separate worker copy.

Run from this directory with OMP_NUM_THREADS=4 and
MESA_SHADER_CACHE_DISABLE=true. Set size to 9 or 27, mode to
base, layout or recover and supply the matching stock oracle
from the length or wide panel. The checker verifies its digest.

    taskset -c 4-7 python3 -IBu layout_check.py "$bin" "$model" "$oracle" "$size" "$mode" ../../placement/graph/stream_watch.py

[Run data](layout_runs.txt) list binary hashes and model size,
mode, text index and steps. Timed rows append wall prefill,
wall decode, CPU prefill and CPU decode in nanoseconds.
