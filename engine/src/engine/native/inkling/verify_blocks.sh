#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Requires the CPU test input and reference directory from verify.sh.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?set INKLING_GGML first}")
model=$(realpath "$1")
input=$(realpath "$2")
reference=$(realpath "$3")
work=$(realpath -m "$4")
device=
if [[ $# == 5 ]]; then device=$(realpath "$5"); fi
mkdir "$work"
cd "$work"
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" | sha256sum -c -
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
    -I"$k/ggml/include" -I"$k/ggml/src" "$here/blocks.cpp" \
    -L"$k/build/bin" -lggml -lggml-cpu -lggml-base -o blocks
args=("$model" "$input")
if [[ -n $device ]]; then
    cmp "$device/down.i32" "$device/paired.i32"
    args+=("$device")
fi
taskset -c 0-7 ./blocks "${args[@]}" | tee results.log
test "$(grep -Ec '^(gate|down) rows 109 max 0 rel 0 control ' results.log)" -eq 2
for step in 0 1 2; do
    for tensor in logits l_out-{0..47}; do
        file=128_${step}_$tensor
        cmp "$file" "$reference/$file"
    done
done
echo 'Exact match for 144 states and 600174 logits'
