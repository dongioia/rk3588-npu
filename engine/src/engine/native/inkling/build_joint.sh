#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Requires the same external safeguards as build_lanes.sh.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
out=$(realpath "${OUT:?provider build}")
work=$(realpath "$3")
taskset -c 4-7 bash "$src/build_lanes.sh" "$1" "$2" "$work"
cd "$work"
taskset -c 4-7 g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra \
    -DINKLING_ROCKET -D_GLIBCXX_ASSERTIONS -I. -I"$k/ggml/include" -I"$k/ggml/src" \
    -Wno-missing-field-initializers "$src/joint.cpp" p.o "$out/w8-ledger.o" \
    "$out/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
    -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base \
    -lvulkan -pthread -o joint
