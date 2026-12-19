#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Only prepare the binary and exercise the host path here.
set -euo pipefail
umask 077
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
d=$(realpath "${ROCKET_OBJECTS:?}")
inputs=$(realpath "$1")
mkdir "$2"
cd "$2"
cp "$src"/{pair.cpp,same.cpp,gate.comp,shapes.py} .
cp "$src"/../inkling/{stream.cpp,tiles.inc,fused.inc,integer_queue.inc,a76.py} .
printf '%s  %s\n' 53e0496bc5b7aadb9446dd9f28bb087a195b9bf1fd8ed9e59844d654fcbb3a96 "$d/libw8-provider.a" \
 098038889d90a514b326b929b756941c936efe4856841648bcc7d8f7497b72f2 "$d/w8-ledger.o" | sha256sum -c -
python3 -IB shapes.py "$inputs/gpu.routed"
glslangValidator -V gate.comp --vn triad_spv -o triad_spv.h
for name in same pair;do
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -DINKLING_ROCKET -I. \
 -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers -D_GLIBCXX_ASSERTIONS \
 "$name.cpp" "$d/w8-ledger.o" "$d/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
 -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o "$name"
done
taskset -c 4-7 python3 -IBu a76.py host.freq ./same host "$inputs"
taskset -c 4-7 python3 -IBu a76.py pair.freq ./pair "$inputs"
