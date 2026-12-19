#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
inputs=$(realpath "$1")
mkdir "$2"
cd "$2"
cp "$src"/{split.cpp,small.py,split.comp,direct.comp,refill.py,reuse.py,trials.py} .
cp "$src"/../inkling/{stream.cpp,tiles.inc,fused.inc,integer_queue.inc,a76.py} .
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
for step in small refill reuse trials;do python3 -IB "$step.py";done
for shader in split direct;do
    extra=()
    if test "$shader" = direct;then extra=(-DDIRECT_PACK);fi
    glslangValidator -V "$shader.comp" --vn triad_spv -o triad_spv.h
    g++ "${extra[@]}" -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -D_GLIBCXX_ASSERTIONS -I. \
        -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers \
        trials.cpp -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o "gate-$shader"
done
for shader in split direct;do
    echo run "$shader"
    taskset -c 4-7 python3 -IBu a76.py "$shader.freq" "./gate-$shader" "$inputs"
done | tee timings.txt
python3 -IB "$src/trials_report.py" timings.txt
