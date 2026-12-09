"""Make a test file for the flash test and print the CRC the FPGA should report.

usage: python yolo/tools/flash_image.py [--len 421632] [--out yolo/build/flash_test.bin]
Write the file to the flash at the test's ADDR (default 0x200000), load the test bitstream,
and compare the CRC= field on the UART. Also prints the CRC of an erased (all 0xFF) region.
"""
import argparse
import zlib
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--len', type=int, default=421632)
ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent.parent / 'build' / 'flash_test.bin')
a = ap.parse_args()
data = np.random.default_rng(2026).integers(0, 256, a.len, dtype=np.uint8).tobytes()
a.out.parent.mkdir(exist_ok=True)
a.out.write_bytes(data)
print(f'{a.out}: {a.len} bytes, expect CRC={zlib.crc32(data):08X}')
print(f'erased flash (all FF) would give CRC={zlib.crc32(bytes([255]) * a.len):08X}')
