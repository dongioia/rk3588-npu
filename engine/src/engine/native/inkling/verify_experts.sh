#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Requires the CPU test input and 128_0_logits from verify.sh.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?set INKLING_GGML first}")
model=$(realpath "$1")
input=$(realpath "$2")
reference=$(realpath "$3")
work=$(realpath -m "$4")
mkdir "$work"
cd "$work"
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" | sha256sum -c -
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
compile() {
    g++ -std=c++17 -O3 -mcpu=cortex-a76 -D_GLIBCXX_ASSERTIONS "$here/calibrate.cpp" \
        -I"$k/ggml/include" -L"$k/build/bin" -lggml -lggml-cpu -lggml-base "$@"
}
compile -o calibrate
compile -DINKLING_REPLAY -o replay
taskset -c 0-7 ./calibrate "$model" "$input" >screen.log
cmp calibration.f32 "$reference"
python3 -IB "$here/screen.py" screen.log >screen.json
taskset -c 0-7 ./replay "$model" "$input" 11 >replay.log
cmp calibration.f32 "$reference"
grep '^replay ' replay.log
