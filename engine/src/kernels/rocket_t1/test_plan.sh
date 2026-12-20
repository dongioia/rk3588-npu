#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "${1:?pass the rocket_t1 CMake build directory}")
extra="$src/../../../extra"
flags=(-std=c++17 -O2 -Wall -UNDEBUG -fopenmp -pthread -I"$src" -I"$src/s02"
       -I"$src/../include" -I"$src/../src" -I"$extra/rocket" -I"$extra/uapi" -I/usr/include/libdrm)
g++ "${flags[@]}" "$src/w4_plan_test.cpp" "$build/librk_npu_matmul.a" -ldrm -o "$build/w4_plan_test"
for mode in T1 T3; do
    RK_NPU_ROCKET_MODE="$mode" RK_NPU_ROCKET_PROFILE=1 "$build/w4_plan_test"
done
