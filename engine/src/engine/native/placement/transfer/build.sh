#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
glslangValidator -V "$src/paired.comp" -o paired.spv
spirv-val --target-env vulkan1.0 paired.spv
spirv-dis paired.spv >paired.asm
grep -q NoContraction paired.asm
glslangValidator -V "$src/paired.comp" --vn triad_spv -o triad_spv.h
sed 's/sizes\[2\]=size_t(rows)\*cols\*4;/sizes[2]=size_t(rows)*cols*4*(cols==17920?12:1);/' "$src/../../inkling/integer_queue.inc" >paired_queue.inc
grep -Fq 'cols==17920?12:1' paired_queue.inc
g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -I. -I"$src/../../inkling" \
 -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/paired.cpp" \
 -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lggml-cpu -lggml-base -lvulkan -o paired
