#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Test only. Run under the same board guard as the triad experiment.
set -euo pipefail
umask 077
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
inputs=$(realpath "$1")
mkdir "$2"
cd "$2"
cp "$src"/{compare.cpp,gate.comp,small.py,split.cpp,split.comp,shapes.py,shapes.cpp} .
cp "$src"/../inkling/{stream.cpp,tiles.inc,fused.inc,integer_queue.inc,a76.py} .
printf '%s  %s\n' 1f48a67ad4db44bbbb66e3f4a2c4b03d13cd5ef09bb44a30d7c0e435475e4c5f "$inputs/gpu.routed" \
 a2289422e598542cac65ea0eda05d7a897bed58f5f0a29f55b44269ec19b4508 "$inputs/npu.routed" | sha256sum -c -
python3 -IB small.py
python3 -IB shapes.py "$inputs/gpu.routed"
for path in compare split shapes;do
    shader=gate
    if test "$path" = split;then shader=split;fi
    glslangValidator -V "$shader.comp" --vn triad_spv -o triad_spv.h
    g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -D_GLIBCXX_ASSERTIONS -I. \
        -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers \
        "$path.cpp" -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o "$path"
    taskset -c 4-7 python3 -IBu a76.py "$path.freq" "./$path" "$inputs" | tee "$path.log"
done
python3 -IB "$src/summarize_gate.py" compare.log
python3 -IB "$src/analyze_split.py" split.log
python3 -IB "$src/summarize_shapes.py" shapes.log
printf '%s  %s\n' 05db08a50baefa5a80daabbff724875075a50a7f8695526b36de9be3773e6854 "$inputs/cpu.routed" | sha256sum -c -
python3 -IB "$src/holdout.py"
python3 -IB small48.py
glslangValidator -V split.comp --vn triad_spv -o triad_spv.h
g++ -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -D_GLIBCXX_ASSERTIONS -I. \
    -I"$k/src/ggml/include" -I"$k/src/ggml/src" -Wno-missing-field-initializers \
    hold.cpp -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -pthread -o hold
taskset -c 4-7 python3 -IBu a76.py hold.freq ./hold "$inputs" | tee hold.log
python3 -IB "$src/analyze_hold.py" hold.log
