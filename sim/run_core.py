"""Simulate yolo_core against the golden model. usage: python yolo/sim/run_core.py [tiny odd tinyissimo]"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import model  # noqa: E402

RTL = HERE.parent / 'rtl'
ok = True
for name in sys.argv[1:] or ['tiny', 'odd']:
    out = HERE / 'out' / name
    info = model.write(name, out)
    size = 1 << (info['flash_bytes'] - 1).bit_length()
    cmd = ['iverilog', '-g2012', '-I', str(out), '-s', 'tb', '-o', str(out / 'tb.vvp'),
           f'-Ptb.FLASH_BYTES={size}', f'-Ptb.IMAGE_BYTES={info["image_bytes"]}',
           str(HERE / 'tb_core.v'), str(HERE / 'spiflash_model.v'), str(RTL / 'flash_stream.v'), str(RTL / 'yolo_core.v')]
    subprocess.run(cmd, check=True)
    log = subprocess.run(['vvp', str(out / 'tb.vvp')], cwd=out, check=True, capture_output=True, text=True).stdout
    got = (out / 'result.hex').read_text().split()
    want = (out / 'expect.hex').read_text().split()
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    cycles = [l for l in log.splitlines() if l.startswith('CYCLES')]
    print(f'{name}: {"PASS" if bad == 0 else "FAIL"} ({len(want) - bad}/{len(want)} output bytes match), '
          f'{cycles[0] if cycles else log[-300:]}, {info["macs"]} MACs, flash {info["flash_bytes"]} bytes')
    ok &= bad == 0
sys.exit(0 if ok else 1)
