# Converting weight matrices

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
