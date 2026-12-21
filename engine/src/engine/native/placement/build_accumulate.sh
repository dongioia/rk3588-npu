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
cp "$src"/{accumulate.inc,bundled.cpp,bundle.py,same.cpp,gate.comp,shapes.py} .
cp "$src"/../inkling/{stream.cpp,tiles.inc,fused.inc,integer_queue.inc,a76.py} .
python3 -IB shapes.py "$inputs/gpu.routed"
printf '%s  %s\n' 53e0496bc5b7aadb9446dd9f28bb087a195b9bf1fd8ed9e59844d654fcbb3a96 "$d/libw8-provider.a" \
 098038889d90a514b326b929b756941c936efe4856841648bcc7d8f7497b72f2 "$d/w8-ledger.o" | sha256sum -c -
glslangValidator -V gate.comp --vn triad_spv -o triad_spv.h
python3 -IB bundle.py "$r/src/rocket_prepacked_int8.c"
ledger="$d/w8-ledger.o"
main=bundled.cpp
if [[ ${INK_GRAPH8:-0} == 1 ]]; then INK_COLUMNS8=1; fi
if [[ ${INK_COLUMNS8:-0} == 1 ]]; then INK_TAIL8=1; fi
if [[ ${INK_TAIL8:-0} == 1 ]]; then INK_PARALLEL8=1; fi
if [[ ${INK_PARALLEL8:-0} == 1 ]]; then
    INK_TIME8=1
    main=parallel8.cpp
    cp "$src/$main" .
    # The persistent team owns the column ranges. Avoid nested OpenMP teams.
    python3 -IB - <<'END'
from pathlib import Path
p=Path('fused.inc')
s=p.read_text()
line='#pragma omp parallel for num_threads(4) schedule(static)'
if s.count(line)!=1: raise ValueError('column loop')
p.write_text(s.replace(line, ''))
END
fi
if [[ ${INK_TIME8:-0} == 1 ]]; then
    [[ ${INK_BASE8:-0}${INK_MIX_DIAG:-0}${INK_PARITY:-0}${INK_PRODUCT_DIAG:-0} == 0000 ]] || exit 2
    INK_DIGIT_CHAIN=1
fi
if [[ ${INK_BASE8:-0} == 1 ]]; then
    INK_MIX_DIAG=1
fi
if [[ ${INK_MIX_DIAG:-0} == 1 ]]; then
    [[ ${INK_PARITY:-0} == 0 ]] || exit 2
    INK_PRODUCT_DIAG=1
fi
if [[ ${INK_PARITY:-0} == 1 ]]; then INK_PRODUCT_DIAG=1; fi
if [[ ${INK_DIGIT_CHAIN:-0} == 1 || ${INK_PRODUCT_DIAG:-0} == 1 ]]; then
    cp "$src"/{digit_chain.h,digit_check.inc,digit_chain.py} "$engine/extra/w8-ledger.c" .
    python3 -IB digit_chain.py
    if [[ ${INK_TIME8:-0} == 1 ]]; then
        cp "$src"/{mixed.h,time8.inc} .
        python3 -IB "$src/time8.py"
        if [[ ${INK_TAIL8:-0} == 1 ]]; then
            cp "$src/tail8.inc" .
            python3 -IB "$src/tail8.py"
            if [[ ${INK_COLUMNS8:-0} == 1 ]]; then
                cp "$src/columns8.inc" .
                sed -i '1i#define INK_COLUMNS8' parallel8.cpp
            fi
        fi
    fi
    if [[ ${INK_PRODUCT_DIAG:-0} == 1 ]]; then
        python3 -IB "$src/products.py"
        if [[ ${INK_MIX_DIAG:-0} == 1 ]]; then
            cp "$src"/{mixed.inc,mixed.h} .
            python3 -IB "$src/mixed.py" "${INK_BASE8:-0}"
        fi
        if [[ ${INK_PARITY:-0} == 1 ]]; then python3 -IB "$src/parity.py"; fi
    fi
    cc -O2 -std=c11 -c w8-ledger.c -o ledger.o
    ledger=ledger.o
fi
cc -I"$r/include" -I"$r/src" -I/usr/include/libdrm -I"$engine/extra/uapi" \
    -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms="$d/w8-syms" planes.o p.o
units=("$main")
if [[ ${INK_GRAPH8:-0} == 1 ]]; then
    cp "$src"/{graph8.h,provider8.cpp,graph8.cpp} "$src"/../inkling/{graph.cpp,adaptive.inc,down.inc} .
    units=(provider8.cpp graph8.cpp)
fi
g++ -DINK_ACCUMULATE -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -DINKLING_ROCKET -I. \
 -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers -D_GLIBCXX_ASSERTIONS \
 "${units[@]}" p.o "$ledger" "$d/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre \
 -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o bundled
if [[ ${INK_GRAPH8:-0} == 1 ]]; then
    python3 -IBu a76.py host.freq ./bundled host "${INK_MODEL:?}" "${INK_REFERENCES:?}"
else
    python3 -IBu a76.py host.freq ./bundled host "$inputs"
fi
