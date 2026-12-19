#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
if [[ $(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) != 4-7 ]];then
    [[ ${RK_PINNED:-} != 1 ]] || exit 1
    export RK_PINNED=1
    exec taskset -c 4-7 bash "$0" "$@"
fi
src=$(cd "$(dirname "$0")" && pwd)
engine=$(realpath "$src/../../../..")
k=$(realpath "${LX_GGML:?directory containing src and build}")
out=$(realpath "${OUT:?engine provider build}")
r="$engine/third_party/rocket-userspace"
prompt=$(realpath "$1")
mkdir "$2"
cd "$2"
python3 -IB - "$prompt" <<'PY'
from pathlib import Path
import sys
prompt = Path(sys.argv[1]).read_text().split('pub const ANSWER_SYSTEM: &str = "')[1].split('";')[0]
Path('prompt').write_text(prompt.replace(chr(92)+chr(10), '')+'\n')
PY
echo '616e1e8d35d6743ee29a842315b1141b78e334c12d221fd273f3baab736edea9  prompt' | sha256sum -c -
variant="$src"
flags=()
main="$src/lx.cpp"
case "${LX_SPLIT:-head}" in
    paired) variant="$src/paired"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    planes32) variant="$src/planes32"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    team) variant="$src/team"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    columns) variant="$src/columns"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    fence) variant="$src/fence"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    fold) variant="$src/fold"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    tiles) variant="$src/tiles"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    stream) variant="$src/stream"; main="$variant/lx.cpp"; flags=(-ffp-contract=off) ;;
    wide) variant="$src/middle"; flags=(-DLX_MIDDLE -DLX_WIDE -ffp-contract=off) ;;
    middle) variant="$src/middle"; flags=(-DLX_MIDDLE -ffp-contract=off) ;;
    head) ;;
    *) exit 2 ;;
esac
glslangValidator -V --target-env vulkan1.3 "$variant/vector.comp" --vn triad_spv -o triad_spv.h
python3 -IB "$variant/prepare.py" "$src/../inkling" "${LX_SPLIT:-head}"
python3 -IB "$variant/adapt.py" "$k/build" "${LX_SPLIT:-head}"
python3 -IB planes.py "$r/src/rocket_prepacked_int8.c"
cc -I"$r/include" -I"$r/src" -I/usr/include/libdrm -I"$engine/extra/uapi" \
    -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c planes.c -o planes.o
objcopy --redefine-syms="$out/w8-syms" planes.o p.o
g++ "${flags[@]}" -std=c++17 -O3 -mcpu=cortex-a76 -fopenmp -Wall -Wextra -I. \
    -I"$k/src/ggml/include" -I"$k/src/ggml/src" -I"$k/src/include" \
    -Wno-missing-field-initializers "$main" p.o "$out/w8-ledger.o" "$out/libw8-provider.a" \
    -Wl,--wrap=g1w8_rocket_submit_tasks_pre -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" \
    -lllama -lggml -lggml-cpu -lggml-base -lvulkan -pthread -ldl -o lx
sha256sum lx libggml-cpu.so.1 prompt
