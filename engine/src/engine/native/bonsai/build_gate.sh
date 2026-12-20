#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Compile and verify CPU emulation only. Keep the hardware run under the board guard.
set -euo pipefail
umask 077
if [[ $(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) != 4-7 ]];then
    [[ ${RK_PINNED:-} != 1 ]] || exit 1
    export RK_PINNED=1
    exec taskset -c 4-7 bash "$0" "$@"
fi
src=$(cd "$(dirname "$0")" && pwd)
engine=$(realpath "$src/../../../..")
k=$(realpath "${INKLING_GGML:?}")
d=$(realpath "${ROCKET_OBJECTS:?}")
r="$engine/third_party/rocket-userspace"
inputs=$(realpath "$1")
mkdir "$2"
cd "$2"
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
if [[ ${BONSAI_PROFILE:-0} == 1 ]]; then
    python3 -IB "$src/instrument_gate.py"
    provider=bundle.py
else
    cp "$src/gate.cpp" .
    provider="$src/../placement/bundle.py"
fi
flags=()
if [[ ${BONSAI_SHARE:-0} == 1 ]]; then
    BONSAI_CHAIN=1
    export OMP_WAIT_POLICY=PASSIVE
    cp "$src"/{share.py,share.sh,share.inc,pair_rows.comp} .
fi
ledger="$d/w8-ledger.o"
if [[ ${BONSAI_CHAIN:-0} == 1 ]]; then
    BONSAI_LANES=1
    cp "$src/chain.inc" .
    flags+=(-DBONSAI_CHAIN)
fi
if [[ ${BONSAI_LANES:-0} == 1 ]]; then
    [[ ${BONSAI_PROFILE:-0} != 1 && ${BONSAI_MEMORY:-0} != 1 ]] || exit 2
    cp "$src/lanes.inc" .
    flags+=(-DBONSAI_LANES)
fi
if [[ ${BONSAI_MEMORY:-0} == 1 ]]; then
    [[ ${BONSAI_PROFILE:-0} != 1 ]] || exit 2
    cp "$src/memory.inc" .
    flags+=(-DBONSAI_MEMORY)
fi
cp "$src"/{gate.comp,a76.py} .
cp "$src"/../inkling/integer_queue.inc .
sed 's/112/64/g' "$provider" >gate_provider.py
printf '%s  %s\n' 53e0496bc5b7aadb9446dd9f28bb087a195b9bf1fd8ed9e59844d654fcbb3a96 "$d/libw8-provider.a" \
 098038889d90a514b326b929b756941c936efe4856841648bcc7d8f7497b72f2 "$d/w8-ledger.o" | sha256sum -c -
glslangValidator -V gate.comp --vn triad_spv -o triad_spv.h
python3 -IB gate_provider.py "$r/src/rocket_prepacked_int8.c"
if [[ ${BONSAI_CHAIN:-0} == 1 ]]; then
    python3 -IB "$src/chain.py" "$engine/extra/w8-ledger.c"
    if [[ ${BONSAI_SHARE:-0} == 1 ]]; then
        bash share.sh
    fi
    cc -O2 -std=c11 -c chain-ledger.c -o chain-ledger.o
    ledger=chain-ledger.o
fi
cc -I"$r/include" -I"$r/src" -I/usr/include/libdrm -I"$engine/extra/uapi" \
    -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms="$d/w8-syms" planes.o p.o
g++ "${flags[@]}" -DINK_ACCUMULATE -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -DINKLING_ROCKET -I. \
 -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers -D_GLIBCXX_ASSERTIONS \
 -ffp-contract=off gate.cpp p.o "$ledger" "$d/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
 -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o bundled
python3 -IBu a76.py host.freq ./bundled host "$inputs"
