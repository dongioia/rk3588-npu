#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_THREAD_LIMIT=4
export MESA_SHADER_CACHE_DISABLE=true
python3 -IB "$src/groups.py"
for width in 32 64 128; do
    sed "s/local_size_x=64/local_size_x=$width/" "$src/gate.comp" >"g$width.comp"
    glslangValidator -V "g$width.comp" -o "g$width.spv"
    spirv-val --target-env vulkan1.0 "g$width.spv"
    spirv-dis "g$width.spv" >"g$width.asm"
    grep "LocalSize $width 1 1" "g$width.asm"
    grep -q NoContraction "g$width.asm"
    python3 -IB - "$width" <<'PY'
import sys,struct,pathlib
w=sys.argv[1]
v=pathlib.Path('g'+w+'.spv').read_bytes()
pathlib.Path('code'+w+'.h').write_text('const uint32_t code'+w+'[]={'+','.join(str(x[0]) for x in struct.iter_unpack('<I',v))+'};\n')
PY
done
g++ -std=c++17 -mcpu=cortex-a76 -O3 -ffp-contract=off -fopenmp -Wall -Wextra -Wno-missing-field-initializers -D_GLIBCXX_ASSERTIONS \
    -I"$K/src/ggml/include" groups.cpp -L"$K/build/bin" -Wl,-rpath,"$K/build/bin" -lggml -lggml-cpu -lggml-base -lvulkan -o groups
sha256sum groups g*.spv "$K"/build/bin/libggml{,-base,-cpu}.so.1
python3 -IBu "$src/a76.py" porto.freq ./groups "$1"
