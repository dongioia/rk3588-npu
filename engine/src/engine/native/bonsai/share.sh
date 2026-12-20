# SPDX-License-Identifier: AGPL-3.0-only
set -eu
python3 -IB share.py
for src in gate pair_rows; do
    glslangValidator -V "$src.comp" -o "$src.spv"
    spirv-val --target-env vulkan1.0 "$src.spv"
    spirv-dis "$src.spv" >"$src.asm"
    grep -q 'LocalSize 64 1 1' "$src.asm"
    grep -q NoContraction "$src.asm"
    sha256sum "$src.spv"
done
glslangValidator -V pair_rows.comp --vn pair_spv -o pair_spv.h
