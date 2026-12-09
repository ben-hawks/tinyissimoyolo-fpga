#!/usr/bin/env bash
# Build the Colorlight i9 test bitstreams. usage: yolo/build_i9.sh [flash|psram ...]  (after source env.sh)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for t in "${@:-flash psram extflash}"; do for name in $t; do
  top=i9_${name}_top
  case $name in
    flash) src="rtl/uart_msg.v rtl/crc32.v rtl/flash_stream.v rtl/flash_test.v rtl/$top.v" ;;
    extflash) src="rtl/uart_msg.v rtl/crc32.v rtl/flash_stream.v rtl/flash_test.v rtl/$top.v" ;;
    psram) src="rtl/uart_msg.v rtl/psram_qspi.v rtl/psram_test.v rtl/$top.v" ;;
  esac
  yosys -q -l build/$name.yosys.log -p "read_verilog -I rtl $src; synth_ecp5 -top $top -json build/$name.json"
  nextpnr-ecp5 --45k --package CABGA381 --speed 6 --json build/$name.json --lpf boards/colorlight_i9.lpf \
    --lpf-allow-unconstrained --freq 25 --textcfg build/$name.config --report build/$name.report.json \
    > build/$name.nextpnr.log 2>&1 || { grep ERROR build/$name.nextpnr.log; exit 1; }
  ecppack --compress build/$name.config build/i9_$name.bit
  grep -h "Max frequency" build/$name.nextpnr.log | tail -1
  ls -la build/i9_$name.bit
done; done
