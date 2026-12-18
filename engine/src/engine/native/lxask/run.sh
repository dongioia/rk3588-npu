#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run in the private build directory. Device modes require a guarded boot.
set -euo pipefail
umask 077
ulimit -c 0
if [[ $(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status) != 4-7 ]];then
    [[ ${RK_PINNED:-} != 1 ]] || exit 1
    export RK_PINNED=1
    exec taskset -c 4-7 bash "$0" "$@"
fi
model=$(realpath "$1")
mode=${2:-ask-cpu}
printf '%s  %s\n' 023ee206403c7fc96a9be13e1aec761dd798d73c6d2f876a6c09c392dbf9cbc5 "$model" \
    616e1e8d35d6743ee29a842315b1141b78e334c12d221fd273f3baab736edea9 prompt | sha256sum -c - >&2
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OMP_MAX_ACTIVE_LEVELS=1 ROCKET_CPU_AFFINITY=4-7
export MESA_SHADER_CACHE_DISABLE=true
unset LD_PRELOAD
case "$mode" in
    write) test ! -e refs.bin ;;
    ask-cpu|cpu) ;;
    host|ask|rocket) export LD_PRELOAD="$PWD/libggml-cpu.so.1" ;;
    *) exit 2 ;;
esac
exec ./lx "$model" prompt "$mode" refs.bin
