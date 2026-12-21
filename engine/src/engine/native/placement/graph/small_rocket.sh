#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -mcpu=cortex-a76 -O3 -I"$PAIR" -I"$K/src/include" -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/small_capture.cpp" -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-cpu -lggml-base -ldl -o capture
echo "53e0496bc5b7aadb9446dd9f28bb087a195b9bf1fd8ed9e59844d654fcbb3a96  $D/libw8-provider.a"|sha256sum -c -
echo "098038889d90a514b326b929b756941c936efe4856841648bcc7d8f7497b72f2  $D/w8-ledger.o"|sha256sum -c -
python3 -IB "$src/small_planes.py" "$R/src/rocket_prepacked_int8.c"
cc -I"$R/include" -I"$R/src" -I/usr/include/libdrm -I"$E/extra/uapi" -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms=$D/w8-syms planes.o p.o
g++ -std=c++17 -O3 -mcpu=cortex-a76 -ffp-contract=off -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/small_rocket.cpp" p.o "$D/w8-ledger.o" "$D/libw8-provider.a" -Wl,--wrap=g1w8_rocket_submit_tasks_pre -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lggml -lggml-cpu -lggml-base -pthread -o probe
