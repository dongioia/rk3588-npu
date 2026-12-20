#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p specialized
cp "$src/../transfer/build.sh" specialized/
sed -e 's/if(n==6144)/if(n!=17920)/' -e 's/g<72/g<(n==6144?72:80)/' "$src/../transfer/paired.comp" >specialized/paired.comp
sed -i "s|\$src/../../inkling|$src/../../inkling|g" specialized/build.sh
cp "$src/../transfer/paired.cpp" specialized/
bash specialized/build.sh
glslangValidator -V "$src/mixed.comp" -o mixed.spv
spirv-val --target-env vulkan1.0 mixed.spv
glslangValidator -V "$src/mixed.comp" --vn mixed_spv -o mixed_spv.h
python3 -IB "$src/resident.py"
sed -e '/^int main(/,$d' -e 's/block_q8_0 \*p,int \*dst,int stride)/block_q8_0 *p,int *dst,int stride,int blocks)/' -e 's/b<72/b<blocks/' "$src/../transfer/paired.cpp" >pair_core.inc
python3 -IB "$src/adapt.py" "$K/build" "${1:-}"
g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -I. -I"$K/src/include" \
 -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/session.cpp" \
 -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-cpu -lggml-base -lvulkan -ldl -o session
