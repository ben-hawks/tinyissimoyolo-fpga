# yolo/: TinyissimoYOLO accelerator work

Plan and status: `PLAN.md`. So far this holds the external-memory building blocks and their tests.

| Path | What | State |
|---|---|---|
| `rtl/flash_stream.v` | Sequential SPI NOR reader, plain or dual-output read | Simulated |
| `rtl/psram_qspi.v` | QSPI PSRAM controller (APS6404L-style commands) | Simulated |
| `rtl/flash_test.v`, `rtl/psram_test.v` | Self-checking tests that report over UART | Simulated |
| `rtl/i9_*_top.v`, `boards/colorlight_i9.lpf` | Colorlight i9 v7.2 top levels and pins | Builds; **not run on a board** |
| `sim/` | Behavioral flash and PSRAM models, testbenches, `run.py` | Passing |

The models in `sim/` were written from the datasheets' command descriptions by the same author
as the RTL, so simulation cannot catch a shared misreading. The board test is the real check.

## Simulate and build

```bash
source env.sh
python yolo/sim/run.py        # 4 tests, each prints PASS
yolo/build_i9.sh              # -> yolo/build/i9_flash.bit, yolo/build/i9_psram.bit
```

## Running on the Colorlight i9 (v7.2, with the extension board)

Both tests report on the UART at 115200 baud about once a second, and on LED D2: slow blink
(about 0.7 Hz) is pass, fast blink (about 6 Hz) is fail, steady is still running.

**Check first:** `uart_tx` is on J17, which I believe is the extension board's USB serial port
as on the i5. This is not confirmed for your board. If nothing appears, the LED still works.

Load to SRAM (nothing is written to flash):

```bash
openFPGALoader -b colorlight-i9 yolo/build/i9_flash.bit
```

### Flash test

Reads the JEDEC ID, then 421,632 bytes from offset 0x200000 of the on-board W25Q64JV in
dual-output mode, and prints `FLASH ID=EF4017 LEN=066F00 CRC=xxxxxxxx CYC=xxxxxxxx`.

- With nothing written there, an erased region gives `CRC=6B1ACCAD`.
- For a real data check, write a known file there first. **This writes to the flash** at 2 MB,
  above the bitstream; leave it out if you would rather not:

```bash
python yolo/tools/flash_image.py          # prints the expected CRC (13E770E7)
openFPGALoader -b colorlight-i9 -f -o 0x200000 yolo/build/flash_test.bin
```

- `CYC` is 25 MHz clock cycles for the read; simulation predicts about 3.8 million (152 ms).

### PSRAM test

There is no PSRAM on the i9, so this needs a part on a breakout (APS6404L-3SQR or similar, 3.3 V)
wired to header P2 with short wires:

| PSRAM pin | Signal | FPGA ball |
|---|---|---|
| 1 | CE# | G20 |
| 2 | SO / SIO1 | L18 |
| 3 | SIO2 | L20 |
| 4 | VSS | GND |
| 5 | SI / SIO0 | J20 |
| 6 | SCLK | K20 |
| 7 | SIO3 | M18 |
| 8 | VCC | 3V3 |

Pin numbers are the APS6404L SOP-8 pinout from memory; check them against the datasheet of the
part you use. The test writes and reads back 8 MB in 32-byte bursts and prints
`PSRAM BYTES=800000 ERR=00000000 CYC=xxxxxxxx`. For a 16 MB part, build with `BYTES` set to
`25'h1000000` in `rtl/i9_psram_top.v` (the BYTES field then prints as 000000).
