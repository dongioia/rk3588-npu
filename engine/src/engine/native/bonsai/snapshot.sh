#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
python3 -IB capture.py
g++ -std=c++17 -O3 -mcpu=cortex-a76 -I"$K/src/include" -I"$K/src/ggml/include" capture_bench.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml -lggml-base -ldl -o bench
export LD_LIBRARY_PATH="$K/build/bin"
python3 -IB capture_build.py "$K/build"
sha256sum bench libggml-cpu.so.1 porto.txt queue.txt
export LD_LIBRARY_PATH="$PWD:$K/build/bin"
python3 -IBu a76.py native.freq ./bench "$1" "$2" check
sha256sum porto.q8 queue.q8 gate.q2
echo complete
