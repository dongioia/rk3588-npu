#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run with the CPU guard. Use the outputs of verify_adaptive.sh and verify_long.sh.
set -euo pipefail
umask 077
ulimit -c 0
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
model=$(realpath "$1")
input=$(realpath "$2")
adaptive=$(realpath "$3")
corpus=$(realpath "$4")
mkdir "$5"
cd "$5"
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" \
    0691623de39fe4ddb0c3639a2e995ab6aa3ab93e9bc8445af185f45386b6a594 "$corpus/long.i32" | sha256sum -c -
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1
for tool in decode_bench context;do
    g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
        -I"$k/ggml/include" -I"$k/ggml/src" "$src/$tool.cpp" \
        -L"$k/build/bin" -lggml -lggml-cpu -lggml-base -o "$tool"
done
for ids in "$input" "$adaptive/b.i32";do
    taskset -c 0-7 ./decode_bench "$model" "$ids"
done | tee decode.log
taskset -c 0-7 ./context "$model" "$corpus" | tee context.log
