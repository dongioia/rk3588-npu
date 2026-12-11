#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
base=$(dirname "$here")
out=$here/t_6b3ac488/raw/s02-build
mkdir -p "$out/home"
if [[ ! -d "$out/cargo/registry" ]]; then
    test ! -e "$out/cargo"
    cp -cR "$here/build/cargo" "$out/cargo"
fi
exec docker run --rm --pull=never --network none --platform linux/arm64 --cap-drop=ALL \
  --security-opt no-new-privileges=true --read-only --user builder \
  --tmpfs /tmp:rw,nosuid,nodev,mode=1777 \
  --mount "type=bind,src=$base,dst=/e,readonly" \
  --mount "type=bind,src=$out,dst=/out" \
  --mount "type=bind,src=$here/src,dst=/out/src,readonly" \
  sha256:4e605c7bac817c6c9fa1c56c85a523a349f98390c686733cfe1f4402a3173f68 \
  /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C HOME=/out/home TMPDIR=/tmp CARGO_HOME=/out/cargo \
  CARGO_TARGET_DIR=/out/target RK_NPU_MATMUL_ROOT=/out/src/kernels/rocket_t1 RK_NPU_ENABLE_TRACE=OFF \
  CMAKE_BUILD_PARALLEL_LEVEL=4 CARGO_BUILD_JOBS=4 \
  /usr/bin/timeout --kill-after=5s 510s /bin/bash -euo pipefail -c '
    for p in /dev/accel /dev/dri /dev/kmsg /run/systemd/private; do test ! -e "$p"; done
    cd /out/src/engine
    case "$1" in
      build)
        cargo build --release --locked --offline --bin v812_reference
        elf=/out/target/release/v812_reference
        readelf -h "$elf" | grep AArch64
        nm -C --defined-only "$elf" > /out/nm.txt
        sha256sum "$elf"
        ;;
      adapter|T1)
        case "$2" in ""|-final) ;; *) exit 2;; esac
        export RK_NPU_S02_BACKEND=$1 RK_NPU_S02_FIXTURE=1 RK_NPU_ROCKET_PROFILE=1
        export RK_NPU_ATTN_LUT_EXP=0 RK_NPU_ATTN_PIPELINE=0 RAYON_NUM_THREADS=4 V9_S01=1
        export V812_USEFUL_DEADLINE_NS=9223372036854775807
        g=/e/G1-20261115
        export V812_TUNE_CACHE=$g/collected/G1-20261115/tune-cache
        /out/target/release/v812_reference "$g/model" \
          "$g/collected/G1-20261115/05-open-off-native-tg128-d512/report.json" \
          "/out/gate-$1$2" N gate
        ;;
      *) exit 2;;
    esac
  ' s02 "${1:-build}" "${2:-}"
