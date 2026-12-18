#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Standalone Mali experiment. External CPU/GPU guard required.
set -euo pipefail
if [[ $(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) != 4-7 ]];then
    [[ ${RK_PINNED:-} != 1 ]] || exit 1
    export RK_PINNED=1
    exec taskset -c 4-7 bash "$0" "$@"
fi
umask 077
ulimit -c 0
src=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
model=$(realpath "$1")
mkdir "$2"
cd "$2"
echo "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657  $model" | sha256sum -c -
export OMP_NUM_THREADS=4 OMP_MAX_ACTIVE_LEVELS=1 MESA_SHADER_CACHE_DISABLE=true
export LD_LIBRARY_PATH="$k/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_PLACES='{4},{5},{6},{7}' OMP_PROC_BIND=close OMP_THREAD_LIMIT=4
sed 's/i<=96/i<=192/' "$src/greedy.cpp" >greedy.cpp
flags=(-std=c++17 -O3 -mcpu=cortex-a76 -I"$k/include" -I"$k/ggml/include" -I"$k/ggml/src")
libs=(-L"$k/build/bin" -lggml -lggml-cpu -lggml-base)
g++ "${flags[@]}" greedy.cpp -L"$k/build/bin" -lllama "${libs[@]}" -o greedy
glslangValidator -V "$src/vector.comp" --vn triad_spv -o triad_spv.h
g++ "${flags[@]}" -I. -D_GLIBCXX_ASSERTIONS -DINKLING_MALI_GATE "$src/a76_decode.cpp" \
    "${libs[@]}" -lvulkan -o generate
for t in porto queue;do
    python3 -IBu "$src/a76.py" "$t.ref.freq" ./greedy "$model" "$src/$t.txt" "$t"
done
sha256sum -c <<'HASH'
f5dceb987149defbf926eeea7fe636a1814d512c4ed4b83fcfab5d4d0acee806  porto.i32
285d393ee4857355e7e9e8ff1339c185c6849a5f24cefd13943987cd083324b0  queue.i32
b5f1cfa311a20345eaf4f23da6c13b2fbe103da73d8545057f62d96fab83c93e  porto.bin
cec74543a8f71178985472fe015f1ebf5c89b22f6cfae578d67ec6c073b05f29  queue.bin
HASH
for t in porto queue;do
    python3 -IBu "$src/a76.py" "$t.freq" ./generate "$model" "$t" 192 012210
done
