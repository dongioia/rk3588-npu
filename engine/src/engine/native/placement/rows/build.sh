#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
glslangValidator -V "$src/rows.comp" -o rows.spv
spirv-val --target-env vulkan1.0 rows.spv
glslangValidator -V "$src/rows.comp" --vn triad_spv -o triad_spv.h
g++ -O3 -std=c++17 -mcpu=cortex-a76 -Wall -I. -I"$src/../../inkling" "$src/rows.cpp" -lvulkan -o rows_test
