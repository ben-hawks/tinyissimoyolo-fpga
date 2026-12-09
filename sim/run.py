"""Simulate the flash and PSRAM test designs in Icarus. usage: python yolo/sim/run.py (after source env.sh)"""
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RTL = HERE.parent / 'rtl'
OUT = HERE / 'out'
OUT.mkdir(exist_ok=True)


def sim(tb, params, sources):
    vvp = OUT / 'tb.vvp'
    cmd = ['iverilog', '-g2012', '-I', str(RTL), '-I', str(HERE), '-s', 'tb', '-o', str(vvp)]
    cmd += [f'-Ptb.{k}={v}' for k, v in params.items()]
    subprocess.run(cmd + [str(HERE / tb)] + [str(s) for s in sources], check=True)
    return subprocess.run(['vvp', str(vvp)], cwd=OUT, check=True, capture_output=True, text=True).stdout


data = np.random.default_rng(7).integers(0, 256, 4096, dtype=np.uint8)
(OUT / 'flash.hex').write_text('\n'.join(f'{b:02x}' for b in data) + '\n')
want = zlib.crc32(data[0x100:0x100 + 1000].tobytes())
ok = True
common = [RTL / 'uart_msg.v', RTL / 'crc32.v']
for mode in (2, 1, 0):
    out = sim('tb_flash.v', {'MODE': mode}, common + [RTL / 'flash_stream.v', RTL / 'flash_test.v', HERE / 'spiflash_model.v'])
    good = f'RESULT id_ok=1 crc={want:08x}' in out and f'FLASH ID=EF4017 LEN=0003E8 CRC={want:08X}' in out
    print(f'flash MODE={mode}:', 'PASS' if good else 'FAIL'); print(out.strip()); ok &= good
for fault, expect in ((0, 0), (1, 1)):
    out = sim('tb_psram.v', {'FAULT': fault}, common + [RTL / 'psram_qspi.v', RTL / 'psram_test.v', HERE / 'psram_model.v'])
    good = f'RESULT errors={expect} ' in out and 'model_violations=0' in out and f'PSRAM BYTES=001000 ERR={expect:08X}' in out
    print(f'psram FAULT={fault}:', 'PASS' if good else 'FAIL'); print(out.strip()); ok &= good
sys.exit(0 if ok else 1)
