#!/usr/bin/env bash
# Place and route the engine plus flash reader for area and timing only (not a board design).
# usage: build_core.sh [network=model.ACCEL_NET] [seed=1]   (after source env.sh)
# exit status: 0 = placed, routed and meets 50 MHz; 1 = tool error; 2 = misses 50 MHz
set -euo pipefail
cd "$(dirname "$0")"
net=${1:-$(python3 -c 'import model; print(model.ACCEL_NET)')}; seed=${2:-1}; out=build/core_$net; rc=0
mkdir -p $out
python3 model.py $net $out > $out/model.txt
aw=$(grep -o 'BUF_AW = [0-9]*' $out/layers.vh | grep -o '[0-9]*$'); aw=$(( aw > 15 ? aw : 15 ))
yosys -q -l $out/yosys.log -p "read_verilog -I $out rtl/flash_stream.v rtl/yolo_core.v rtl/yolo_synth_top.v; \
  chparam -set AW $aw yolo_synth_top; synth_ecp5 -top yolo_synth_top -json $out/core.json"
nextpnr-ecp5 --45k --package CABGA381 --speed 6 --json $out/core.json --lpf-allow-unconstrained --freq 50 \
  --seed $seed --report $out/report_seed$seed.json > $out/nextpnr_seed$seed.log 2>&1 || rc=$?
log=$out/nextpnr_seed$seed.log
# nextpnr exits non-zero both on a tool error and when timing fails; tell them apart
if ! grep -q "Max frequency" $log; then grep ERROR $log; exit 1; fi
grep -A40 "Device utilisation" $log | grep -E "TRELLIS_COMB|TRELLIS_FF|DP16KD|MULT18X18D|TRELLIS_RAMW" | tail -5
fmax=$(grep -h "Max frequency" $log | tail -1); echo "$fmax"
if [[ $fmax == *FAIL* ]]; then echo "TIMING FAIL: $net seed $seed misses 50 MHz"; exit 2; fi
[[ ${rc:-0} == 0 ]] || { grep ERROR $log; exit 1; }
