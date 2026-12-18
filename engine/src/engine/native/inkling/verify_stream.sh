#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under the board guard. Arguments: model, token file, oracle directory,
# fresh working directory, optionally a directory of saved Rocket outputs.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?point at the pinned GGML source}")
model=$(realpath "$1")
input=$(realpath "$2")
reference=$(realpath "$3")
work=$(realpath -m "$4")
device=
if [[ $# == 5 ]]; then device=$(realpath "$5"); fi
mkdir "$work"
cd "$work"
export INKLING_GGML="$k" LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1
bash "$here/verify_blocks.sh" "$model" "$input" "$reference" "$work/source"
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra \
    -I"$k/ggml/include" -I"$k/ggml/src" "$here/stream.cpp" \
    -L"$k/build/bin" -lggml -lggml-cpu -lggml-base -o stream
for f in gate down; do
    taskset -c 4-7 ./stream cpu "$f" "source/$f.routed" "$f.f32" | tee "$f.log"
    if [[ -n $device ]]; then cmp "$f.f32" "$device/$f.f32"; fi
done
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
check_graph() {
    local dir=$1
    shift
    mkdir "$dir"
    (
        cd "$dir"
        taskset -c 0-7 ../source/blocks "$model" "$input" "$@"
        for step in 0 1 2; do
            for tensor in logits l_out-{0..47}; do
                file=128_${step}_$tensor
                cmp "$file" "$reference/$file"
            done
        done
    )
}
check_graph live --fused
check_graph replay --reduced "${device:-$work}"
