#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Standalone Mali experiment. External CPU/GPU guard required.
set -euo pipefail
umask 077
ulimit -c 0
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
model=$(realpath "$1")
mkdir "$2"
cd "$2"
echo "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657  $model" | sha256sum -c -
export OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1 MESA_SHADER_CACHE_DISABLE=true
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset OMP_PLACES OMP_PROC_BIND
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I"$k/include" -I"$k/ggml/include" -I"$k/ggml/src")
libs=(-L"$k/build/bin" -lggml -lggml-cpu -lggml-base)
g++ "${flags[@]}" "$src/greedy.cpp" -L"$k/build/bin" -lllama "${libs[@]}" -o greedy
glslangValidator -V "$src/vector.comp" --vn triad_spv -o triad_spv.h
g++ "${flags[@]}" -I. -D_GLIBCXX_ASSERTIONS -DINKLING_MALI_GATE "$src/generate.cpp" \
    "${libs[@]}" -lvulkan -o generate
for t in porto queue;do
    taskset -c 4-7 ./greedy "$model" "$src/$t.txt" "$t"
done
sha256sum -c <<'HASH'
f5dceb987149defbf926eeea7fe636a1814d512c4ed4b83fcfab5d4d0acee806  porto.i32
285d393ee4857355e7e9e8ff1339c185c6849a5f24cefd13943987cd083324b0  queue.i32
44145c8f2a16985e95d711c3ee520ed60606e2e2db9646875552db53172e5d0b  porto.bin
bcc1245927cb6d537c84310112169979483926a27e54b6401a3f36eab25262fe  queue.bin
HASH
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
for t in porto queue;do
    taskset -c 0-7 python3 -IBu "$src/check_generation_clocks.py" ./generate "$model" "$t" 96 012210
    mv freq "$t.freq"
done
