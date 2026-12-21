#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run only from a new scratch directory containing copies of the profile sources.
set -euo pipefail
k=$(realpath "${INKLING_GGML:?}")
test ! -e worker.c
python3 -IB instrument.py "$k"
g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS -rdynamic \
  -I"$k/src/ggml/include" -I"$k/src/ggml/src" profile8.cpp \
  -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -o profile8
sha256sum worker.c libggml-cpu.so.1 profile8
export OMP_NUM_THREADS=4 OMP_PLACES='{4},{5},{6},{7}' OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
python3 -IBu a76.py stock.freq ./profile8 "$1" "$2" stock
LD_LIBRARY_PATH="$PWD:$k/build/bin" python3 -IBu a76.py porto.freq ./profile8 "$1" "$2" trace
