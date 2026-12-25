#!/bin/sh
# SPDX-License-Identifier: MIT
# build.sh LLAMA_CPP OUTPUT: patch a llama.cpp checkout and build ask for the Cortex-A76 cores of the RK3588.
# GCC only: the kernels match the one-row kernels bit for bit as GCC compiles them. The test at the end checks it.
set -eu
here=$(cd "$(dirname "$0")" && pwd); llama=$(cd "$1" && pwd); output=$2; build=$llama/build-ask
python3 "$here/patch-llama.py" "$llama"
flags="-mtune=cortex-a76 -ffp-contract=fast"
cmake -S "$llama" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" -j "$(nproc)" --target llama
link() {
    g++ -std=c++20 -O2 -Wall -Wextra -mcpu=cortex-a76 "$here/$1" -o "$2" -I"$llama/include" -I"$llama/ggml/include" \
        "$build/src/libllama.a" "$build/ggml/src/libggml.a" "$build/ggml/src/libggml-cpu.a" "$build/ggml/src/libggml-base.a" \
        -fopenmp -pthread -ldl
}
link test-kernels.cpp "$build/test-kernels"
"$build/test-kernels"
link ask.cpp "$output"
