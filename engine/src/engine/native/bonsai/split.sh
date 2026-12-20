#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
python3 -IB split.py
glslangValidator -V split.comp --vn triad_spv -o triad_spv.h
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -ffp-contract=off -D_GLIBCXX_ASSERTIONS -I.  -I"$K/src/ggml/include" -I"$K/src/ggml/src" split.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin"  -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o split
sha256sum split
python3 -IBu a76.py porto.freq ./split split "$1"
echo complete
