#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
python3 -IB "$src/dot_build.py"
function compile_shader(){
    local name=$1 source=$2
    glslangValidator -V --target-env vulkan1.1 "$source" -o "$name.spv"
    spirv-val --target-env vulkan1.1 "$name.spv"
    spirv-dis "$name.spv" >"$name.asm"
    grep -q NoContraction "$name.asm"
    if [[ $name != triad ]]; then grep -q OpSDot "$name.asm"; fi
    glslangValidator -V --target-env vulkan1.1 "$source" --vn "${name}_spv" -o "$name.h"
}
compile_shader triad legacy.comp
compile_shader dot signed.comp
compile_shader tile "$src/dot.comp"
compile_shader compact "$src/dot_compact.comp"
python3 -IB "$src/adapt.py" "$K/build"
g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -fopenmp -I. -I"$K/src/include" \
 -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/dot.cpp" \
 -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-cpu -lggml-base -lvulkan -ldl -o pair
if [[ ${1:-} == split ]]; then
    cp libggml-cpu.so.1 pair_cpu.so
    python3 -IB "$src/split_build.py" "$K/build"
    g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -DSPLIT_GRAPH -I. -I"$K/src/include" \
      -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/dot.cpp" \
      -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-cpu -lggml-base -lvulkan -ldl -o split
fi
