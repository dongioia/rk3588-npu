#!/bin/bash
# Offline assembly from a prepared module bundle, or native engine build.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
case "${1:-}:$#" in
  kernel:4)
    receipt="$root/results/v7.4-rc4/kernel-build.txt"
    release=$(sed -n 's/^release=//p' "$receipt")
    [[ "$release" == 7.4.0-rc4-npu-repo ]]
    python3 -B "$root/kernel/check_module_closure.py" "$3/modules-full.dep" \
      "$3/lib/modules/$release/modules.dep" >&2
    python3 -B "$root/kernel/assemble_initramfs.py" "$2" "$3" "$receipt" "$4"
    ;;
  engine:2)
    mkdir -p -- "$2"
    OUT=$(cd -- "$2" && pwd -P)
    export OUT
    TARGET=mtp_bench bash "$root/engine/build.sh"
    TARGET=server bash "$root/engine/build.sh"
    ;;
  *)
    echo "Usage: $0 kernel TEMPLATE BUNDLE NEW_IMAGE | engine BUILD_DIR" >&2
    exit 2 ;;
esac
