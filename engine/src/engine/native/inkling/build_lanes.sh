#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# External CPU/GPU guard required. Produces a standalone qualification binary and private fixture.
set -euo pipefail
if [[ $(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) != 4-7 ]];then
    [[ ${RK_PINNED:-} != 1 ]] || exit 1
    export RK_PINNED=1
    exec taskset -c 4-7 bash "$0" "$@"
fi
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
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 MESA_SHADER_CACHE_DISABLE=true
export OMP_PLACES='{4},{5},{6},{7}' OMP_PROC_BIND=close
printf '%s  %s\n' fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657 "$model" \
    b5f1cfa311a20345eaf4f23da6c13b2fbe103da73d8545057f62d96fab83c93e "$input" | sha256sum -c -
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I"$k/ggml/include" -I"$k/ggml/src")
libs=(-L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base)
g++ "${flags[@]}" "$src/capture.cpp" "${libs[@]}" -o capture
taskset -c 4-7 ./capture "$model" "$input"
echo 'c64e5bd9c31af40a1a638d8a060f9db1ff5fafb37bf09ba52ef4d3ba394fff61  attention.bin' | sha256sum -c -
glslangValidator -V "$src/vector.comp" --vn triad_spv -o triad_spv.h
python3 -IB "$src/one_planes.py" "$r/src/rocket_prepacked_int8.c"
cc -I"$r/include" -I"$r/src" -I/usr/include/libdrm -I"$engine/extra/uapi" \
    -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms="$out/w8-syms" planes.o p.o
g++ "${flags[@]}" -I. -fopenmp -DINKLING_ROCKET "$src/lanes.cpp" p.o \
    "$out/w8-ledger.o" "$out/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
    "${libs[@]}" -lvulkan -pthread -o lanes
taskset -c 4-7 ./lanes host attention.bin host.f32
echo '8050859b80230aa92be4f81354a772a69cb14e438b3da02936c5102a1d022d74  host.f32' | sha256sum -c -
g++ "${flags[@]}" -D_GLIBCXX_ASSERTIONS -DINKLING_LANE_REPLAY "$src/a76_decode.cpp" "${libs[@]}" -o replay
