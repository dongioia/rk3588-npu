#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")/../../../.." && pwd -P)
cd "$base"
b=T2-ESEC-V6-20261119-r1
k=V9/src/kernels
u=T0-v4-20261116-r1/uapi/batched
src=("$k/rocket_t1/transport.cpp" "$k/rocket_t1/transport.hpp" "$k/rocket_t1/stage_contract_test.cpp"
     "$k/src/rocket_linux.cpp" "$k/rocket_t1/transport_test.cpp" V8-10/call_profile.hpp "$u/drm/rocket_accel.h"
     "$b/cp40-rocket-contract/checkout/src/rk_npu_device_ops_contract.hpp"
     "$b/cp40-rocket-contract/checkout/src/rk_npu_bo_ledger.hpp"
     "$b/cp61-rocket-submit/rocket_submit.hpp" "$b/cp62-rocket-linux/rocket_linux.hpp"
     "$b/cp64-r-iova-zero/rk_npu_device_ops_contract.cpp")
for name in stage.hpp stage.cpp; do
    if [[ -f "$k/rocket_t1/$name" ]]; then src+=("$k/rocket_t1/$name"); fi
done
tar --no-xattrs -cf - "${src[@]}" |
    docker exec -i --user 65534:65534 dev-server bash -euo pipefail -c '
      test ! -e /dev/accel && test ! -e /dev/dri
      cd "$(mktemp -d /tmp/rocket-t1-stage.XXXXXXXX)"
      tar -xf -
      b=$1 k=$2 u=$3
      stage=()
      if [[ -f "$k/rocket_t1/stage.cpp" ]]; then stage+=("$k/rocket_t1/stage.cpp"); fi
      # Use the existing TestIo without compiling its unrelated main.
      copy_fixture() {
          local line
          while IFS= read -r line; do
              if [[ "$line" == "int main(){" ]]; then return 0; fi
              printf "%s\n" "$line"
          done < "$k/rocket_t1/transport_test.cpp"
          return 1
      }
      copy_fixture > transport_fixture.hpp
      c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I . -I "$k/rocket_t1" \
          -I V8-10 -I "$b/cp40-rocket-contract/checkout/src" -I "$b/cp61-rocket-submit" \
          -I "$b/cp62-rocket-linux" -I "$u" -I /usr/include/libdrm \
          "$k/rocket_t1/stage_contract_test.cpp" "${stage[@]}" "$k/rocket_t1/transport.cpp" \
          "$k/src/rocket_linux.cpp" "$b/cp64-r-iova-zero/rk_npu_device_ops_contract.cpp" \
          -o rocket-t1-stage-test
      readelf -h rocket-t1-stage-test | grep AArch64
      sha256sum rocket-t1-stage-test
      ./rocket-t1-stage-test
    ' verify "$b" "$k" "$u"
