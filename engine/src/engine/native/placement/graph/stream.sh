#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
bash "$src/dot.sh"
python3 -IB "$src/stream_build.py" "$K/build"
g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -I. -I"$K/src/include" \
 -I"$K/src/ggml/include" -I"$K/src/ggml/src" "$src/stream.cpp" \
 -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-cpu -lggml-base -lvulkan -ldl -o stream
