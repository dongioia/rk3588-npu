#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -eu
src=$(cd "$(dirname "$0")" && pwd)
g++ -O3 -Wall -std=c++17 -mcpu=cortex-a76 -I"$K/src/include" -I"$K/src/ggml/include" \
    "$src/arm.cpp" -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml-base -o arm
