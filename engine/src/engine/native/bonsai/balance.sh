#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true OMP_WAIT_POLICY=PASSIVE
python3 -IB "$src/balance.py"
for name in gate pair_rows quad; do
    file="$src/$name.comp"
    if [[ $name == quad ]]; then file=quad.comp; fi
    glslangValidator -V "$file" -o "$name.spv"
    spirv-val --target-env vulkan1.0 "$name.spv"
    spirv-dis "$name.spv" >"$name.asm"
    grep -q 'LocalSize 64 1 1' "$name.asm"
    grep -q NoContraction "$name.asm"
    glslangValidator -V "$file" --vn "${name}_spv" -o "$name.h"
done
g++ -std=c++17 -mcpu=cortex-a76 -O3 -ffp-contract=off -fopenmp -Wall -Wextra -Wno-missing-field-initializers -D_GLIBCXX_ASSERTIONS \
    -I"$K/src/ggml/include" balance.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -o balance
sha256sum balance *.spv "$K"/build/bin/libggml{,-base,-cpu}.so.1
python3 -IBu "$src/a76.py" porto.freq ./balance "$1"
