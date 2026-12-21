#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under the board guard with CPUs 4-7, absolute paths and verified inputs.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
k=$(realpath "${INKLING_GGML:?}")
model=$(realpath "${INK_MODEL:?}")
refs=$(realpath "${INK_REFERENCES:?}")
mkdir "$1"
cd "$1"
cp "$here"/{a76.py,graph.cpp,adaptive.inc,down.inc,token.inc,token.cpp,Cargo.toml,Cargo.lock,lib.rs,build.rs,bench.rs,check.rs,long.rs,placement.rs} .
export INKLING_GGML="$k/src" LD_LIBRARY_PATH="$k/build/bin"
export OMP_PLACES='{4},{5},{6},{7}' OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_MAX_ACTIVE_LEVELS=1 OMP_THREAD_LIMIT=4
steps=96
watch=a76.py
case ${2:-long} in
    long)
        cp "$here/../placement/graph/arm_watch.py" .
        watch=arm_watch.py
        cargo test --release --locked --offline --lib --features token
        cargo test --release --locked --offline --lib --features adaptive
        ;;
    [1234])
        steps=8
        for ((i=4;i>=$2;--i));do
            patch -s -p1 <"$here/token_runs/p$i.patch"
        done
        ;;
    *) exit 2 ;;
esac
g++ -std=c++17 -O3 -mcpu=cortex-a76 -Wall -Wextra -D_GLIBCXX_ASSERTIONS \
  -I"$k/src/ggml/include" -I"$k/src/ggml/src" token.cpp \
  -L"$k/build/bin" -Wl,-rpath,"$k/build/bin" -lggml -lggml-cpu -lggml-base -o token
sha256sum token
python3 -IBu "$watch" porto.freq ./token "$model" "$refs" "$steps" 01233210 | tee runs.txt
echo complete >>runs.txt
