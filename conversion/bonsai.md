# Ternary Bonsai candidates on RK3588

I ran [both resident comparisons](../engine/src/engine/native/bonsai/README.md)
on the ROCK 5B+ with a resident model. The two files below are base
models without speculative heads, external drafts or vision adapters.
Sizes are decimal GB.

| Priority | Candidate and publisher | Q2_0 | PQ2_0 | PTQ1_0 | First test |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | [Ternary Bonsai 2 9B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) · [files](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/tree/main) | 2.56 | 2.42 | 2.00 | CPU reference and one projection |
| 2 | [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) · [files](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/main) | 7.67 | 7.25 | 5.99 | Resident memory and decode bandwidth |

I used Q2_0 for compatibility with the pinned GGML backend. The 9B
file reported qwen35 with 32 layers, 202 Q2_0 tensors and 225 F32
tensors. The 27B file reported qwen35, 64 layers, 402 Q2_0 tensors and
449 F32 tensors. The PQ2_0 and PTQ1_0 files need their own runtime checks.

| Model | Revision | SHA-256 of base Q2_0 |
| --- | --- | --- |
| 9B | 82265ccc78ddaac4700286a35e9badcc32376dd9 | 1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d |
| 27B | 28a7093cc25bc151cc2b284c5570f12ce343fdcf | 84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa |

The base files occupy about 2.38 and 7.14 GiB. Keep the weights
packed and check free RAM against the [system and scratch
allowances](moe-memory.md) before each test.
