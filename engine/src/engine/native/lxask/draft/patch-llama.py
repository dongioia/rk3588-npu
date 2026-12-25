#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Make llama.cpp's scores independent of the number of rows in a pass, and faster on the A76: patch-llama.py LLAMA_CPP

1. The four-row Q4_K and Q6_K kernels for Arm become the ones in a76-gemm.inc.
2. Flash attention no longer splits the sum of a single row between threads once the cache holds 512 cells.
"""
import sys
from pathlib import Path

cpu = Path(sys.argv[1]) / "ggml/src/ggml-cpu"
kernels = (Path(__file__).parent / "a76-gemm.inc").read_text()
edits = {cpu / "arch/arm/repack.cpp": [(f"\nvoid {name}(", f"\n[[maybe_unused]] static void upstream_{name}(")
                                       for name in ("ggml_gemm_q4_K_8x4_q8_K", "ggml_gemm_q6_K_8x4_q8_K")],
         cpu / "ops.cpp": [("const bool use_split_kv_path = !use_ref", "const bool use_split_kv_path = false && !use_ref")]}
texts = {path: path.read_text() for path in edits}
if kernels in texts[cpu / "arch/arm/repack.cpp"]:
    print("already patched")
    raise SystemExit(0)
for path, pairs in edits.items():
    for old, new in pairs:
        if texts[path].count(old) != 1:
            raise SystemExit(f"{path.name}: {old.strip()!r} not found once. Use a clean checkout of the tested llama.cpp.")
        texts[path] = texts[path].replace(old, new)
texts[cpu / "arch/arm/repack.cpp"] += "\n" + kernels
for path, text in texts.items():
    path.write_text(text)
print("patched", sys.argv[1])
