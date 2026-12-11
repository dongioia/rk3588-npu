#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Reuse the existing transport syscall fixture; never open a real device.
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")/../../../.." && pwd -P)
cd "$base"
b=T2-ESEC-V6-20261119-r1
k=V9/src/kernels
u=T0-v4-20261116-r1/uapi/batched
r=$k/rocket_t1
host=("$r/transport.cpp" "$r/transport.hpp" "$r/transport_test.cpp" "$r/runtime_test.cpp"
      "$k/src/rocket_linux.cpp" V8-10/call_profile.hpp "$u/drm/rocket_accel.h"
      "$b/cp40-rocket-contract/checkout/src/rk_npu_device_ops_contract.hpp"
      "$b/cp40-rocket-contract/checkout/src/rk_npu_bo_ledger.hpp"
      "$b/cp61-rocket-submit/rocket_submit.hpp" "$b/cp62-rocket-linux/rocket_linux.hpp"
      "$b/cp64-r-iova-zero/rk_npu_device_ops_contract.cpp")
if [[ -f "$r/runtime.hpp" ]]; then host+=("$r/runtime.hpp"); fi
tar --no-xattrs -cf - "${host[@]}" |
    docker exec -i --user 65534:65534 dev-server bash -euo pipefail -c '
      test ! -e /dev/accel && test ! -e /dev/dri
      d=$(mktemp -d /tmp/rocket-t1-runtime.XXXXXXXX)
      cd "$d"
      tar -xf -
      b=$1 k=$2 u=$3 r=$4
      python3 -c "from pathlib import Path; import sys; s = Path(sys.argv[1]).read_text(); prefix, marker, _ = s.partition(\"\nint main(){\"); assert marker; print(prefix)" \
          "$r/transport_test.cpp" > transport_test_io.hpp
      c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I . -I "$r" \
          -I V8-10 -I "$b/cp40-rocket-contract/checkout/src" -I "$b/cp61-rocket-submit" \
          -I "$b/cp62-rocket-linux" -I "$u" -I /usr/include/libdrm \
          "$r/transport.cpp" "$r/runtime_test.cpp" \
          "$k/src/rocket_linux.cpp" "$b/cp64-r-iova-zero/rk_npu_device_ops_contract.cpp" \
          -o rocket-t1-runtime-test
      readelf -h rocket-t1-runtime-test | grep AArch64
      sha256sum "$r/transport.cpp" "$r/transport.hpp" "$r/runtime.hpp" rocket-t1-runtime-test
      off=$(env -u RK_NPU_ROCKET_MODE -u RK_NPU_ROCKET_PROFILE ./rocket-t1-runtime-test off)
      test -z "$off"
      off=$(RK_NPU_ROCKET_MODE=T1 RK_NPU_ROCKET_PROFILE=0 ./rocket-t1-runtime-test off)
      test -z "$off"
      RK_NPU_ROCKET_MODE=T1 RK_NPU_ROCKET_PROFILE=1 ./rocket-t1-runtime-test on
      RK_NPU_ROCKET_MODE=T3 RK_NPU_ROCKET_PROFILE=1 ./rocket-t1-runtime-test T3
      RK_NPU_ROCKET_MODE=t1 RK_NPU_ROCKET_PROFILE=0 ./rocket-t1-runtime-test invalid
      RK_NPU_ROCKET_MODE=T1 RK_NPU_ROCKET_PROFILE= ./rocket-t1-runtime-test invalid
      printf "%s\n" "PASS: defaults, off/on, init snapshot, T3 selection, invalid mode/profile, full-sync ledger, timing reconciliation, retries and error row"
    ' verify "$b" "$k" "$u" "$r"
