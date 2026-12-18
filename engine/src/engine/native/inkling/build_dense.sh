#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU guard only. Produces a standalone qualification binary and private fixture.
set -euo pipefail
umask 077
ulimit -c 0
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
out=$(realpath "${OUT:?provider build}")
engine=$(realpath "$src/../../../..")
r="$engine/third_party/rocket-userspace"
model=$(realpath "$1")
input=$(realpath "$2")
mkdir "$3"
cd "$3"
export OMP_NUM_THREADS=4 MESA_SHADER_CACHE_DISABLE=true
unset OMP_PLACES OMP_PROC_BIND
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    d2b7b84b122572f67d81838f171538e57383941c9d050862fad9bd2354fdedd4 "$input" | sha256sum -c -
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I"$k/ggml/include" -I"$k/ggml/src")
libs=(-L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base)
g++ "${flags[@]}" "$src/gate_input.cpp" "${libs[@]}" -o gate_input
taskset -c 4-7 ./gate_input "$model" "$input"
echo '220ee53f7a988d14aa352e42969a2f0e2a030294641d51d1104627d177b331f2  gate.routed' | sha256sum -c -
glslangValidator -V "$src/triad.comp" --vn triad_spv -o triad_spv.h
python3 -IB "$src/planes.py" "$r/src/rocket_prepacked_int8.c"
cc -I"$r/include" -I"$r/src" -I/usr/include/libdrm -I"$engine/extra/uapi" \
    -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms="$out/w8-syms" planes.o p.o
g++ "${flags[@]}" -I. -fopenmp -DINKLING_ROCKET "$src/dense.cpp" p.o \
    "$out/w8-ledger.o" "$out/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
    "${libs[@]}" -lvulkan -pthread -o dense
taskset -c 4-7 ./dense host gate.routed gate.f32
echo '712297a302f122478173871ba4e55abe37f04a9fb33f77216564af47b66514bd  gate.f32' | sha256sum -c -
