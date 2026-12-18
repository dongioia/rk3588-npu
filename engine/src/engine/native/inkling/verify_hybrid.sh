#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under the board guard. Model, token file, oracle directory, new work directory.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?point at the pinned GGML source}")
model=$(realpath "$1")
input=$(realpath "$2")
reference=$(realpath "$3")
work=$(realpath -m "$4")
mkdir "$work"
cd "$work"
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
    -I"$k/ggml/include" -I"$k/ggml/src" "$here/hybrid.cpp" \
    -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -o hybrid
i=0
for threshold in 0 40 40 0 16 16; do
    mkdir "run$i"
    (
        cd "run$i"
        taskset -c 0-7 ../hybrid "$model" "$input" "$threshold" | tee timings
        for step in 0 1 2; do
            for tensor in logits l_out-{0..47}; do
                file=128_${step}_$tensor
                cmp "$file" "$reference/$file"
            done
        done
        echo exact
    )
    i=$((i+1))
done
