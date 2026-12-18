#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
: "${INKLING_GGML:?point at the pinned llama.cpp tree with build/bin}"
k=$(realpath "$INKLING_GGML")
model=$(realpath "$1")
input=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" | sha256sum -c -
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_TARGET_DIR="$work/target" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$here"
cargo test --lib --locked --release --offline
cargo build --locked --release --offline
g++ -std=c++17 -O3 -I"$k/include" -I"$k/ggml/include" oracle.cpp \
    -L"$k/build/bin" -lllama -lggml -lggml-cpu -lggml-base -o "$work/oracle"
cd "$work"
mkdir reference candidate
(cd reference && taskset -c 4-7 ../oracle "$model" "$input")
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
(cd candidate && taskset -c 0-7 ../target/release/inkling-check "$model" "$input" 0 trace)
python3 -IB "$here/compare.py" reference candidate trace
for run in m1 a1 a2 m2 m3 a3; do
    case "$run" in
        m*) cores=0-7; threads=0; places='{4},{5},{6},{7},{0},{1},{2},{3}' ;;
        a*) cores=4-7; threads=4; places='{4},{5},{6},{7}' ;;
    esac
    OMP_PLACES="$places" taskset -c "$cores" target/release/inkling-bench "$model" "$input" "$threads" >"$run"
    hash=$(awk '{print $2}' "$run" | paste -sd' ' - | tr -d '\n' | sha256sum | cut -d' ' -f1)
    test "$hash" = c37a65cb8f317b8b25c4303b1437192bc7e001476e7d07fa6d6a424e488d7fc9
    awk -v mode="$run" 'NR==1 {p=$3;next} {t+=$3} END {print mode, p, 16/t}' "$run"
done
