#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-only
# Run in a Linux git repository containing the local 7.4-beryllium history.
# Writes an isolated temporary index. Leaves the checkout and boot files alone.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/index" "$tmp/index.lock" "$tmp/change.patch"; rmdir "$tmp"' EXIT
export GIT_INDEX_FILE="$tmp/index"
git read-tree b6a9fa34ce4187cb69d3c588a4bbffc31ce5db8f
for patch in "$here"/patches/00*.patch; do git apply --cached "$patch"; done
test "$(git write-tree)" = e4fb13924f1d768c4736117bd1b5ed33966814c1
# Jonas Karlman, four RFC patches carried on 7.4-beryllium.
for change in \
    6433fba1d3b03edb38844867780f4018991bff66 \
    07187494dc1401a4aad1666089b1ed1e85c2e37f \
    0995107a9e7683224fbba96db5d5b1127525523e \
    a20ade589b8aa1edb3f4d3cd148fc2471f50356b
do
    git format-patch --stdout -1 "$change" >"$tmp/change.patch"
    git apply --cached "$tmp/change.patch"
done
test "$(git write-tree)" = ccdb35a34697e1f3699f56b94387d466e8cdfced
git write-tree
