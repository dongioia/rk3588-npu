#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
E=${ROCKET_ENGINE:-$(realpath "$src/../../../..")}
R="$E/third_party/rocket-userspace"
D=$(realpath "${ROCKET_OBJECTS:?}")
mkdir "$1"
cd "$1"
echo "53e0496bc5b7aadb9446dd9f28bb087a195b9bf1fd8ed9e59844d654fcbb3a96  $D/libw8-provider.a"|sha256sum -c -
cc -I"$R/include" -I"$R/src" -I/usr/include/libdrm -I"$E/extra/uapi" -DROCKETNPU_DRIVER_NAME='"mainline rocket driver"' -O3 -DNDEBUG -std=gnu11 -fPIC -c "$src/command_audit.c" -o planes.o
objcopy --redefine-syms="$D/w8-syms" planes.o p.o
cc p.o "$D/libw8-provider.a" -lm -pthread -o audit
sha256sum audit
./audit
