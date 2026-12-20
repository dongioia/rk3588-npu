#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build an engine binary on an aarch64 Linux host.
# Needs: cc, clang++, cmake, ninja, cargo, binutils.
#
#   OUT               build directory (default: ./build)
#   TARGET            mtp_bench (default) or server; server builds the
#                     open_rknpu2_lm_infer binary with the serve command
#   TARGET=bonsai     optional resident Bonsai engine, requires K (GGML tree)
#   ROCKET_USERSPACE  rocket-userspace checkout
#                     (default: ./third_party/rocket-userspace)
#   CARGO_FLAGS       extra cargo flags (default: --locked)
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
out=${OUT:-$here/build}
target=${TARGET:-mtp_bench}
rocket=${ROCKET_USERSPACE:-$here/third_party/rocket-userspace}
extra=$here/extra
read -r -a cargo_flags <<< "${CARGO_FLAGS:---locked}"
case $target in
    bonsai) exec bash "$here/src/engine/native/bonsai/runtime/build.sh" "$out/target/release" ;;
    mtp_bench) cargo_select=(--example mtp_bench); out_bin=examples/mtp_bench ;;
    server) cargo_select=(--bin open_rknpu2_lm_infer); out_bin=open_rknpu2_lm_infer ;;
    *) echo "unknown TARGET: $target; use mtp_bench, server or bonsai" >&2; exit 1 ;;
esac
test -f "$rocket/CMakeLists.txt" || {
    echo "rocket-userspace not found: run git submodule update --init" >&2
    exit 1
}
mkdir -p "$out"

# librocketnpu, built against the uAPI header that matches the kernel patches.
uapi="-I$extra/uapi"
cmake -S "$rocket" -B "$out/rocketnpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DROCKETNPU_BUILD_TESTS=OFF -DROCKETNPU_PROVIDER=builtin \
    -DCMAKE_C_FLAGS="$uapi" -DCMAKE_CXX_FLAGS="$uapi"
cmake --build "$out/rocketnpu" --target rocketnpu
lib=$out/rocketnpu/librocketnpu.a

# The W8 path links its own copy of the library under a symbol prefix, with a
# counting wrapper around the submit call.
nm -g --defined-only "$lib" | awk 'NF==3 {print $3, "g1w8_"$3}' | sort -u > "$out/w8-syms"
objcopy --redefine-syms="$out/w8-syms" "$lib" "$out/libw8-provider.a"
cc -O2 -std=c11 -c "$extra/w8-ledger.c" -o "$out/w8-ledger.o"

clang++ -O3 -mcpu=cortex-a76 -std=c++17 -fPIC -c "$extra/gate.cpp" -o "$out/gate.o"
clang++ -O3 -mcpu=cortex-a76 -std=c++17 -ffp-contract=off -fPIC \
    -I"$here/src/engine/native/cpu_kernels" -c "$extra/head.cpp" -o "$out/head.o"

cd "$here/src/engine"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$out/target}
export RK_NPU_MATMUL_ROOT=$here/src/kernels/rocket_t1
export RK_NPU_ENABLE_TRACE=OFF
export RKNPU_PROJECT_NAME=open_rknpu2_lm_infer
cargo rustc --release "${cargo_flags[@]}" "${cargo_select[@]}" -- \
    -C link-arg="$out/gate.o" -C link-arg="$out/head.o" \
    -C link-arg=-Wl,--wrap=g1w8_rocket_submit_tasks_pre \
    -C link-arg="$out/w8-ledger.o" -C link-arg="$out/libw8-provider.a"
echo "built: $CARGO_TARGET_DIR/release/$out_bin"
