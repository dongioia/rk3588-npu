#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU guard required. Model, primary input, new directory.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?point at the pinned GGML source}")
model=$(realpath "$1")
input=$(realpath "$2")
work=$(realpath -m "$3")
mkdir "$work"
cd "$work"
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_TARGET_DIR="$work/target" OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" | sha256sum -c -
export INKLING_GGML="$k"
cargo test --manifest-path "$here/Cargo.toml" --lib --locked --offline --release
cargo test --manifest-path "$here/Cargo.toml" --lib --locked --offline --release --features adaptive
cargo build --manifest-path "$here/Cargo.toml" --locked --offline --release --features adaptive
g++ -std=c++17 -O3 -I"$k/include" -I"$k/ggml/include" "$here/oracle.cpp" \
    -L"$k/build/bin" -lllama -lggml -lggml-cpu -lggml-base -o oracle
mkdir ref_a ref_b
dd if="$input" of=b.i32 bs=4 skip=126 status=none
dd if="$input" bs=4 count=126 status=none >>b.i32
(cd ref_a && taskset -c 4-7 ../oracle "$model" "$input")
(cd ref_b && taskset -c 4-7 ../oracle "$model" ../b.i32)
g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
    -I"$k/ggml/include" -I"$k/ggml/src" "$here/adaptive.cpp" \
    -L"$k/build/bin" -lggml -lggml-cpu -lggml-base -o adaptive
export OMP_PLACES='{4},{5},{6},{7},{0},{1},{2},{3}' OMP_PROC_BIND=close
taskset -c 0-7 ./adaptive "$model" "$input" b.i32 ref_a ref_b 256 xyaAubvBBvbuAaAbBa | tee times
mkdir rust
(cd rust && taskset -c 0-7 ../target/release/inkling-check "$model" "$input" 0 trace 256)
for f in rust/*;do cmp "$f" "ref_a/$(basename "$f")";done
test "$(ls rust | wc -l)" = 294
taskset -c 0-7 target/release/inkling-bench "$model" "$input" 0 256 >greedy
hash=$(awk '{print $2}' greedy | paste -sd' ' - | tr -d '\n' | sha256sum | cut -d' ' -f1)
test "$hash" = c37a65cb8f317b8b25c4303b1437192bc7e001476e7d07fa6d6a424e488d7fc9
echo exact
