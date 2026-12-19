# Ternary Bonsai candidates on RK3588

I added two PrismML text models to the evaluation queue on 19 December
2026. Neither has a board benchmark or a validated engine path here.
I used file listings for sizes in decimal GB. These are base files,
excluding speculative heads, external draft models and vision adapters.

| Priority | Candidate and publisher | Q2_0 | PQ2_0 | PTQ1_0 | First test |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | [Ternary Bonsai 2 9B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) · [files](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/tree/main) | 2.56 | 2.42 | 2.00 | CPU reference and one projection |
| 2 | [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) · [files](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/main) | 7.67 | 7.25 | 5.99 | Resident memory and decode bandwidth |

Both repositories list Apache-2.0. I would start with Q2_0 because
PrismML documents support in upstream llama.cpp. The board checkout
declares GGML_TYPE_Q2_0. I still need to verify architecture support,
tensor types, transforms and tokenizer on the actual files. I would
test PQ2_0 and PTQ1_0 separately against the publisher's runtime.

The Q2_0 files occupy about 2.38 and 7.14 GiB. Both fit the earlier
[13.12 GiB file allowance](moe-memory.md). That estimate reserves
5 GiB for applications and 3 GiB for runtime overhead. I will recheck
available RAM under load, pin file revisions and hashes, measure peak
memory including state and caches and compare complete logit vectors
before timing. A full INT8 copy of a 27B model alone would exceed
the board's memory. I will keep the source packed and test bounded
tiles. The lxask Q4_K expansion does not apply to these formats.
