#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under the same external temperature, memory and swap monitor as verify.sh.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?set INKLING_GGML first}")
model=$(realpath "$1")
corpus=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
cd "$work"
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" | sha256sum -c -
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export INKLING_GGML="$k" CARGO_TARGET_DIR="$work/target" OMP_NUM_THREADS=4
cargo build --manifest-path "$here/Cargo.toml" --locked --offline --release
flags=(-O3 -std=c++17 -mcpu=cortex-a76 -I"$k/include" -I"$k/ggml/include" -L"$k/build/bin")
libs=(-lggml -lggml-cpu -lggml-base)
g++ "$here/window_test.cpp" "${flags[@]}" "${libs[@]}" -o window
g++ "$here/long_oracle.cpp" "${flags[@]}" -lllama "${libs[@]}" -o oracle
taskset -c 4-7 ./window
taskset -c 4-7 ./oracle "$model" "$corpus"
echo '0691623de39fe4ddb0c3639a2e995ab6aa3ab93e9bc8445af185f45386b6a594  long.i32' | sha256sum -c -
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
taskset -c 0-7 target/release/inkling-long "$model" .
