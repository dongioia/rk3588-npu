# Converting weight matrices

The service uses 4-bit weights that I [recalibrated for Italian and English](w4a8/README.md), or the checkpoint they come from. This page covers my earlier direct converter, which I use to check formats.

I started from Qwen/Qwen3.5-4B revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a.
For the first text block only the second safetensors shard is required.
Use Python 3.11 or later with PyTorch, NumPy and safetensors. Run from this directory.

```sh
python3 convert_layer.py "$SHARD2" layer.safetensors > local.json
python3 check_source.py "$SHARD2" layer.safetensors
python3 -m unittest discover -s . -p test_conversion.py
```

I used a symmetric scale per output row, max absolute weight divided by
7 or 127. Zero rows use scale one. Float32 division and nearest-even rounding
produce signed codes. The checkpoint stores offset binary fields starting
at the low end of each little-endian 32-bit word. The engine transposes
the matrix. Its native W4 tiles store even K in the high nibble and
use two's complement.

I ran the following CPU check on a ROCK 5B+ with NumPy and a C++17 compiler.
C7 points to the installed mixed precision checkpoint. This check needs
neither accelerator access nor a kernel change.

```sh
K=../engine/src/kernels
c++ -std=c++17 -O2 -shared -fPIC -I"$K/include" -I"$K/src" pack_check.cpp "$K/src/rk_npu_i4_cpu.cpp" -o pack.so
python3 verify_layer.py layer.safetensors local.json "$C7" pack.so
```

I converted eight matrices twice and obtained byte-identical layer files.
An [independent calculation](independent.json) checked 112,885,760 codes
and all scales. The other six tensors stayed unchanged. The [ARM check](arm.json)
matched the native packer on every byte for all six W4 matrices in each
file. I verified the two W8 matrices at the checkpoint boundary only.

The [direct conversion](report.json) has a relative Frobenius error of
18.22% across the eight weight matrices. The deployed C7 recipe folds
normalization gains, rotates the residual basis and uses calibrated QQQ.
All eight code hashes differ between the two recipes. Do not mix the
two sets of layers. The service benchmarks apply only to C7.

## Text checkpoint

I used both official shards and the original config.json from the revision
above. Keep the upstream filenames in a single directory. The destination
must be new. No model data is included here.

```sh
OMP_NUM_THREADS=2 python3 qwen_text.py "$SOURCE" text "$SOURCE/config.json"
```

The converter emits 32 decoder shards, one embedding and norm shard,
one output shard, the tensor index, configuration and a [manifest](qwen_manifest.json).
It leaves the input embedding in its original precision and derives a
separate W8 output projection from the same tied source weights. The W8
policy also covers the two small recurrent projections and the down
projection in layers 1, 14 and 28. I verified every scale and code with
PyTorch against the shared NumPy codec, then reopened the files. Both
runs produced identical weight files and index. I corrected the compressed
status field in the second configuration.

| Scope | Result |
|---|---:|
| W4 / W8 projections | 197 / 52 |
| Quantized weights including the output projection | 4,204,789,760 |
| Stored tensors | 925 |
| Bytes including configuration and index, excluding manifest | 3,736,675,867 |

The output covers the text weights only. I excluded vision and optional
multi-token prediction. The output configuration retains upstream fields
describing those components. I did not load it as an inference service.
The tokenizer and template are separate inputs. To compare against the
resident service, check the following SHA-256 digests of its assets before
using them. They identify the deployed files, not a check of their origin.

| File | SHA-256 |
|---|---|
| tokenizer.json | 5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 |
| tokenizer_config.json | 316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8 |
| chat_template.jinja | a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715 |

## Gemma 3 matrix portability

I used the same block codec on a local Gemma 3 4B IT F16 GGUF v3 derived
from BF16. The [input and result hashes](gemma_check.json) identify the run.
Build pack.so as above, then run on the board with NumPy.

```sh
OPENBLAS_NUM_THREADS=1 python3 gguf_check.py "$GEMMA_F16" pack.so
python3 -m unittest discover -s . -p test_gguf_source.py
python3 -m unittest discover -s . -p test_matrix_codec.py
```

I mapped the input read-only and converted 238 projections across 34 blocks
to W4, plus the embedding to W8. The verifier decoded all 3,879,895,040
codes and checked the half-step error bound. For each W4 matrix it also
compared the native ARM64 packer against the NumPy layout. Hashes follow
sorted tensor names, with scales and packed bytes in row order. The native
digest covers the concatenated binary SHA-256 digests of the W4 tiles.

This is a streaming check. It leaves the original GGUF unchanged and
does not save a new Gemma checkpoint. Gemma attention, normalization,
tokenization and generation still require model-specific runtime work.

## Optional scale search

See the [Charsiu comparison and attribution](CHARSIU.md) for the
three-model experiment and its limits. To opt in for a W4 matrix,
use `blocks(matrix, 4, optimize=True)`. The default path is unchanged.

## Gemma 3 text checkpoint

I exported the same F16 Gemma 3 4B IT GGUF to a new directory. The output
contains 238 W4 projections, 205 floating normalization vectors and one
shared F16 embedding. I preserved the GGUF query and key row order and
the effective norm gains. Adding one to those gains again would change
the graph. See the [export manifest](gemma_export.json).

```sh
python3 gemma_export.py "$GEMMA_F16" gemma-direct
python3 verify_export.py "$GEMMA_F16" gemma-direct 4a2b06ccfa7dd53f2f8dc0a09dd97f7804068ca373c4862d4db12e924bcd3a44
```

The digest is specific to the source file in the manifest and the default
scale policy. I compared the embedding and all normalization vectors to
the original, decoded the stored W4 projections and recovered the exact
GGUF digest used in the direct CPU evaluation. The optional exporter flag
`--fit` chooses scales by row and produces a different digest.

This adapter targets the 34-block Gemma 3 4B text layout. The configuration
assumes a 1,024-token local window, every sixth block global, local RoPE
base 10,000 and global base 1,000,000 with linear scaling by eight.
I checked these values against the source GGUF and llama.cpp 5f436dd.
Shape checks alone cannot validate a different model's RoPE policy.
Use pretokenized input for these checks. The export does not package a
tokenizer, stop-token policy, chat template or vision tower.

[Gemma 3 weight quality, CPU protocol and measurements](gemma-quality.md)

[Memory budget and MoE candidates for RK3588](moe-memory.md)

[Inkling 2 Mini on ARM, CPU measurements](inkling-cpu.md)
