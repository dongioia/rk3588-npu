#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
K=$(realpath "${K:?set K to the pinned GGML tree containing src and build}")
mkdir -p "$1"
dest=$(realpath "$1")
tmp=$(mktemp -d "$dest/.bonsai.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
cp "$src"/{ssm9.py,qkv9.py,down9.py,ops9.py,ops9.inc,length_inputs.py,length9.py,resident9.py,graph9.py,bench.cpp,adapt.py,ternary.inc,panels.inc,panels.py,gate.comp,pair_rows.comp,joint.py,joint.inc} .
cp "$src"/../inkling/integer_queue.inc "$src"/runtime/{split,pair,recurrent}.inc .
python3 -IB "$src/runtime/prepare.py"
python3 -IB panel_build.py "$K/build"
mkdir bonsai-runtime
mv libggml-cpu.so.1 bonsai-runtime/
for lib in libllama libggml libggml-base; do
    cp -L "$K/build/bin/$lib.so.1" bonsai-runtime/
done
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I. -I"$K/src/include" -I"$K/src/ggml/include" -I"$K/src/vendor")
g++ "${flags[@]}" "$src/runtime/worker.cpp" -L"$K/build/bin" -lllama -lggml -lggml-base -ldl -lcrypto -pthread -o bonsai-runtime/worker
if [[ ${BONSAI_CPU_ONLY:-0} != 1 ]]; then
    layout=()
    if [[ ${BONSAI_INTERLEAVE:-0} == 1 ]]; then layout=(-DTB_INTERLEAVE=1); fi
    for name in four down; do
        glslangValidator -V "${layout[@]}" "$name.comp" -o "$name.spv"
        spirv-val --target-env vulkan1.0 "$name.spv"
        spirv-dis "$name.spv" >"$name.asm"
        grep -q 'LocalSize 64 1 1' "$name.asm"
        grep -q NoContraction "$name.asm"
        glslangValidator -V "${layout[@]}" "$name.comp" --vn "${name}_spv" -o "${name}_spv.h"
    done
    for blocks in 64 192; do
        name=single$blocks
        args=(-V "${layout[@]}" --target-env vulkan1.1 -DBLOCKS="$blocks" "$src/runtime/single.comp")
        glslangValidator "${args[@]}" -o "$name.spv"
        spirv-val --target-env vulkan1.1 "$name.spv"
        spirv-dis "$name.spv" >"$name.asm"
        grep -q OpSDot "$name.asm"
        grep -q NoContraction "$name.asm"
        glslangValidator "${args[@]}" --vn "$name" -o "$name.h"
    done
    g++ "${flags[@]}" "${layout[@]}" -fPIC -shared "$src/runtime/mali.cpp" -lvulkan -o bonsai-runtime/mali.so
fi
rustc --edition 2024 -O "$src/../../src/bin/bonsai.rs" -o bonsai
mkdir -p "$dest/bonsai-runtime"
if [[ ! -f bonsai-runtime/mali.so ]]; then rm -f "$dest/bonsai-runtime/mali.so"; fi
mv bonsai-runtime/* "$dest/bonsai-runtime/"
mv bonsai "$dest/"
