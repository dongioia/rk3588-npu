#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4 OMP_WAIT_POLICY=PASSIVE
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
python3 -IB length_inputs.py
g++ -std=c++17 -O3 -mcpu=cortex-a76 -I"$K/src/include" -I"$K/src/ggml/include" length_oracle.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml -lggml-base -ldl -o bench
export LD_LIBRARY_PATH="$K/build/bin"
sha256sum bench porto.txt queue.txt garden.txt chart.txt "$K/build/bin/libggml-cpu.so.1"
dir=$(mktemp -d /dev/shm/bonsai-oracle.XXXXXXXX)
python3 -IBu a76.py "$dir/native.freq" ./bench "$1" oracle.bin write
mv "$dir/native.freq" native.freq
rmdir "$dir"
sha256sum oracle.bin
echo complete
