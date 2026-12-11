#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Verify the candidate ELF, not the standalone test binaries.
set -euo pipefail
elf=$1
file -b "$elf" | grep -F 'ARM aarch64'
nm "$elf" | awk '
 / [Tt] rk_npu_v8_12_gqa_forward$/ { gqa=1 }
 / [Tt] rk_npu_s02_backend_mode$/ { selector=1 }
 END {
   if (!gqa) { print "missing engine GQA entry" > "/dev/stderr"; exit 1 }
   if (!selector) { print "missing S02 runtime selector in engine" > "/dev/stderr"; exit 1 }
 }'
shasum -a 256 "$elf"
