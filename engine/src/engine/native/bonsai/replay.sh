#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run inside the selected guard. Each stage gets a fresh output directory.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
mode=$1
model=$(realpath "$2")
root=$(realpath "$3")
test "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)" = 4-7
unset BONSAI_OPS BONSAI_DOWN BONSAI_QKV
case "$mode" in
    oracle|scalar|vector|scale|snapshot|split|joint|wide|graph9|resident9|length_oracle|length9|ops9|down9|qkv9) ;;
    *) exit 2 ;;
esac
mkdir "$root/$mode"
cd "$root/$mode"
cp "$src"/{bench.cpp,adapt.py,ternary.inc,a76.py,panels.inc,panels.py,capture.py,split.py,gate.cpp,gate.comp} .
cp "$src"/{joint.inc,joint.py,wide.py} .
cp "$src"/../inkling/{porto.txt,queue.txt,integer_queue.inc} .
case "$mode" in
    oracle) bash "$src/oracle.sh" "$model" ;;
    wide)
        python3 -IB wide.py
        sed 's/python3 -IB joint.py/python3 -IB wide_joint.py/' "$src/joint.sh" >wide.sh
        bash wide.sh "$model" "$root/oracle/oracle.bin" ;;
    length_oracle|length9|ops9|down9|qkv9)
        cp "$src/length_inputs.py" .
        cp "$src"/../inkling/{garden.txt,chart.txt} .
        if [[ $mode == length_oracle ]]; then
            bash "$src/length_oracle.sh" "$model"
        else
            cp "$src"/{length9.py,resident9.py,graph9.py,pair_rows.comp} .
            if [[ $mode == ops9 || $mode == down9 || $mode == qkv9 ]]; then
                cp "$src"/{ops9.py,ops9.inc} .
                if [[ $mode == qkv9 ]]; then
                    cp "$src"/{down9.py,qkv9.py} .
                    export BONSAI_QKV=1
                elif [[ $mode == down9 ]]; then
                    cp "$src/down9.py" .
                    export BONSAI_DOWN=1
                else
                    export BONSAI_OPS=1
                fi
            fi
            BONSAI_LENGTHS=1 bash "$src/graph9.sh" "$model" "$root/length_oracle/oracle.bin"
        fi ;;
    graph9|resident9)
        export BONSAI_LENGTHS=0
        export BONSAI_RESIDENT=0
        if [[ $mode == resident9 ]]; then
            cp "$src/resident9.py" .
            export BONSAI_RESIDENT=1
        fi
        cp "$src"/{graph9.py,pair_rows.comp} .
        bash "$src/graph9.sh" "$model" "$root/oracle/oracle.bin" ;;
    joint) bash "$src/joint.sh" "$model" "$root/oracle/oracle.bin" ;;
    split) bash "$src/split.sh" "$root/snapshot" ;;
    snapshot) bash "$src/snapshot.sh" "$model" "$root/oracle/oracle.bin" ;;
    *)
        if [[ $mode == scalar ]]; then cp "$src/scalar.inc" panels.inc; fi
        if [[ $mode == scale ]]; then sed -i 's/PHHP/PH/g;s/HPPH/HP/g' panels.py; fi
        bash "$src/panels.sh" "$model" "$root/oracle/oracle.bin" ;;
esac
