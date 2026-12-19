#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run only under the A76 clock, temperature, memory and affinity checks.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
model=$(realpath "$1")
k=$(realpath "${INKLING_GGML:?}")
mkdir "$2"
cd "$2"
export INKLING_GGML="$k" CARGO_TARGET_DIR="$PWD/target" LD_LIBRARY_PATH="$k/build/bin"
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
cp "$src"/{Cargo.toml,Cargo.lock,*.rs,*.inc,graph.cpp,schedule.comp,placement_oracle.cpp} .
for feature in '' adaptive placement;do
    taskset -c 4-7 cargo test --lib --locked --offline --release --features "$feature"
done
taskset -c 4-7 cargo build --bin inkling-placement --release --locked --offline --features placement
taskset -c 4-7 g++ -std=c++17 -O3 -mcpu=cortex-a76 -I"$k/include" -I"$k/ggml/include" \
    placement_oracle.cpp -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lllama -lggml -lggml-cpu -lggml-base -o reference
run_checked() {
    taskset -c 4-7 python3 -IBu "$src/a76.py" "$@"
}
for t in porto queue chart garden;do
    run_checked "$t.freq" ./reference "$model" "$src/$t.txt" "$t" >"$t.log"
done
run_checked first.freq target/release/inkling-placement "$model" porto queue 4 >first.log
run_checked second.freq target/release/inkling-placement "$model" chart garden 8 >second.log
grep -h '^exact ' first.log second.log >placement.txt
grep -h '^llama ' chart.log garden.log >controls.txt
python3 -IB "$src/report.py" placement.txt controls.txt
