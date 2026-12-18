# Gemma 3 4B IT weight quality on RK3588

I measured the effect of replacing all 238 projection matrices in the
F16 GGUF. For each of 3,208,642,560 weights I packed a signed W4 code,
decoded it with its row scale and rounded back to F16. All other bytes,
including the shared embedding and normalization gains, stayed fixed.
I checked the direct reconstruction against a separate readback of the
exported Safetensors checkpoint. The fitted run only used a temporary
in-memory GGUF. [Jiaxing Hu's Charsiu](CHARSIU.md) inspired the scale
search. The implementation and measurement code here are independent.

I ran llama.cpp on four Cortex-A76 cores on a ROCK 5B+ with Rocket
unloaded. This isolates weight error. Activation quantization, integer
accumulation, the Rust graph and NPU throughput are outside this test.

## Decision

| Weights | Perplexity | Change vs F16 | Top-1 hits |
| --- | ---: | ---: | ---: |
| F16 source | 23.7663 | — | 903 |
| W4 max absolute value divided by seven | 42.1791 | +77.47% | 865 |
| W4 fitted per row | 30.0062 | +26.26% | 813 |

I rejected the fitted variant for deployment. It reduced perplexity by
28.86% against direct W4 and improved six windows, yet lost 52 hits.
In the single greedy probe the last 13 of 16 fitted tokens were identical
to one another. The JSON records the final run length for each variant.
I will keep direct W4 as a control only. The next comparison should
isolate projection families and test selective W8 on a separate sample
before repeating this evaluation on held-out text.

## Protocol

I used the first 4,096 tokens of WikiText-2 raw test, without special
tokens or a chat template. I cleared memory between eight disjoint
512-token windows. With the true prefix I scored positions 257 through
511 inclusive (zero-based). A hit means the most likely token equals
the corpus token. Perplexity is exp(total negative log likelihood / 2040).
I required lower pooled perplexity and at least as many hits as direct
W4 to advance the fit to another test. This small, contiguous sample
cannot establish general quality. A separate greedy continuation after
128 tokens checks generation only.

## Reproduce

Use Linux with NumPy, a CPU build of llama.cpp at
5f436dddb440a288ee5611d7d1eca564a6aca9f4 and enough RAM for a second
GGUF in memory. Set K to that checkout and GEMMA_F16 and CORPUS to
absolute paths. Check the SHA-256 values in [the results](gemma_quality.json).
Run from this directory. Keep input.i32 and the generated token IDs private.

```sh
set -eu
g++ -std=c++17 -O3 -I"$K/include" -I"$K/ggml/include" score_text.cpp \
  -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -o score_text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir source direct fit
(cd source && taskset -c 4-7 ../score_text "$GEMMA_F16" "$CORPUS" 8 > data.log)
for mode in direct fit; do
  (cd "$mode" && taskset -c 4-7 python3 -IB ../reconstruct.py \
    "$GEMMA_F16" "$mode" ../score_text "$CORPUS" 8 > data.log)
  cmp source/input.i32 "$mode/input.i32"
done
python3 -IB quality_report.py gemma_quality.json
```

The last command recomputes the published aggregates. Compare fresh
window lines with the corresponding index, NLL and hits in the JSON.
Greedy hashes use decimal IDs joined with one ASCII space and no newline.
