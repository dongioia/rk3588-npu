#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true OMP_WAIT_POLICY=PASSIVE
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
extra=
if [[ ${BONSAI_SSM:-0} == 1 ]]; then
    python3 -IB ssm9.py
    extra=down
elif [[ ${BONSAI_QKV:-0} == 1 ]]; then
    python3 -IB qkv9.py
    extra=down
elif [[ ${BONSAI_DOWN:-0} == 1 ]]; then
    python3 -IB down9.py
    extra=down
elif [[ ${BONSAI_OPS:-0} == 1 ]]; then python3 -IB ops9.py; elif [[ ${BONSAI_LENGTHS:-0} == 1 ]]; then python3 -IB length9.py; elif [[ ${BONSAI_RESIDENT:-0} == 1 ]]; then python3 -IB resident9.py; else python3 -IB graph9.py; fi
for name in joint four $extra; do
    glslangValidator -V "$name.comp" -o "$name.spv"
    spirv-val --target-env vulkan1.0 "$name.spv"
    spirv-dis "$name.spv" >"$name.asm"
    grep -q 'LocalSize 64 1 1' "$name.asm"
    grep -q NoContraction "$name.asm"
done
glslangValidator -V joint.comp --vn triad_spv -o triad_spv.h
glslangValidator -V four.comp --vn four_spv -o four_spv.h
if [[ $extra == down ]]; then
    glslangValidator -V down.comp --vn down_spv -o down_spv.h
    sha256sum down.spv
fi
g++ -std=c++17 -O3 -mcpu=cortex-a76 -I"$K/src/include" -I"$K/src/ggml/include" panel_bench.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lllama -lggml -lggml-base -ldl -lvulkan -pthread -o bench
export LD_LIBRARY_PATH="$K/build/bin"
python3 -IB panel_build.py "$K/build"
sha256sum bench libggml-cpu.so.1 porto.txt queue.txt joint.spv four.spv
export LD_LIBRARY_PATH="$PWD:$K/build/bin"
# The sampler creates the log exclusively. Use a private tmpfs directory.
freq_dir=$(mktemp -d /dev/shm/bonsai-graph.XXXXXXXX)
python3 -IBu a76.py "$freq_dir/native.freq" ./bench "$1" "$2" check
mv "$freq_dir/native.freq" native.freq
rmdir "$freq_dir"
echo complete
