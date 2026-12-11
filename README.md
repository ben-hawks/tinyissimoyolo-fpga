# TinyissimoYOLO on an ECP5-45F

A time-multiplexed CNN engine for TinyissimoYOLO-style networks on a Lattice LFE5U-45F with open tools
(Yosys, nextpnr-ecp5, Icarus), the external-memory blocks it needs, and the training code. Plan and
status: `PLAN.md`.

The accelerator runs `tinyissimo_deep4` (`model.ACCEL_NET`), a deeper
14-convolution variant chosen for accuracy (run R9: 51.0% mAP, 233 ms per frame in simulation);
the paper's five-convolution layout as we reconstructed it is `tinyissimo`. See `docs/PAPER_COMPARISON.md`.

The FPGA tools are expected in `tools/oss-cad-suite` (OSS CAD Suite; `source env.sh` puts it on PATH). Started inside the ECP5 bench in [ben-hawks/ecp5-hls4ml](https://github.com/ben-hawks/ecp5-hls4ml).

| Path | What | State |
|---|---|---|
| `model.py` | Integer golden model, flash image writer, layer table generator | Used by the sims |
| `rtl/yolo_core.v` | The CNN engine | Simulated bit-exact with the trained weights; places and routes above 50 MHz (`docs/DESIGN.md`) |
| `rtl/flash_stream.v` | Sequential SPI NOR reader: plain, dual- or quad-output read | Simulated |
| `rtl/psram_qspi.v` | QSPI PSRAM controller (APS6404L-style commands) | Simulated |
| `rtl/flash_test.v`, `rtl/psram_test.v` | Self-checking tests that report over UART | Simulated |
| `rtl/i9_*_top.v`, `boards/colorlight_i9.lpf` | Colorlight i9 v7.2 top levels and pins | Builds; **not run on a board** |
| `train/` | Dataset preparation, training, quantization-aware training, export | Runs; accuracy still being improved, see `train/README.md` |
| `sim/` | Behavioral flash and PSRAM models, testbenches, `run.py` | Passing |

The models in `sim/` were written from the datasheets' command descriptions by the same author
as the RTL, so simulation cannot catch a shared misreading. The board test is the real check.

## Documentation

| File | What |
|---|---|
| `PLAN.md` | Stages and status |
| `docs/PAPER_COMPARISON.md` | Every choice against the original paper: stated, inferred, ours or different; open questions for the authors |
| `docs/EXPERIMENTS.md` | Every training run: command, data, result, diagnosis |
| `docs/DESIGN.md` | Arithmetic, memory and flash formats, output decoding, what is verified and how |
| `docs/versions.txt` | Tools, libraries, dataset sources |
| `train/README.md` | How to prepare data and train |

## Simulate and build

```bash
source env.sh
python sim/run.py        # memory tests: 5 lines, each PASS
python sim/run_core.py   # engine vs. golden model on two small networks (seconds)
python sim/run_core.py tinyissimo   # the full network (about 2 minutes)
python sim/run_core.py trained:0    # the accelerator's trained weights (R9) on test image 0, about 10 minutes
python sim/run_core.py trained@tinyissimo:0   # another exported network, here R4's
./build_i9.sh              # -> build/i9_{flash,psram,extflash}.bit
```

## Running on the Colorlight i9 (v7.2, with the extension board)

All three tests report on the UART at 115200 baud about once a second, and on LED D2: slow blink
(about 0.7 Hz) is pass, fast blink (about 6 Hz) is fail, steady is still running.

**Check first:** `uart_tx` is on J17, which I believe is the extension board's USB serial port
as on the i5. This is not confirmed for your board. If nothing appears, the LED still works.

Load to SRAM (nothing is written to flash):

```bash
openFPGALoader -b colorlight-i9 build/i9_flash.bit
```

### Flash test

Reads the JEDEC ID, then 421,632 bytes from offset 0x200000 of the on-board W25Q64JV in
dual-output mode, and prints `FLASH ID=EF4017 LEN=066F00 CRC=xxxxxxxx CYC=xxxxxxxx`.

- With nothing written there, an erased region gives `CRC=6B1ACCAD`.
- For a real data check, write a known file there first. **This writes to the flash** at 2 MB,
  above the bitstream; leave it out if you would rather not:

```bash
python tools/flash_image.py          # prints the expected CRC (13E770E7)
openFPGALoader -b colorlight-i9 -f -o 0x200000 build/flash_test.bin
```

- `CYC` is 25 MHz clock cycles for the read; simulation predicts about 3.8 million (152 ms).

### External flash test (breakout on header P2, quad mode)

`i9_extflash.bit` reads the JEDEC ID and 421,632 bytes from offset 0 in quad-output mode. It
expects a W25Q128JV (`ID=EF4018`; a W25Q64JV reports EF4017 and the LED then blinks fast even
though the read works). A blank part gives `CRC=6B1ACCAD`. Quad mode needs the quad-enable bit,
which -IQ parts ship with; if the CRC is wrong but the ID is right, that bit is the first suspect.
Simulation predicts `CYC` of about 2.1 million.

| Flash pin (SOIC-8) | Signal | FPGA ball |
|---|---|---|
| 1 | CS# | P18 |
| 2 | DO / IO1 | T17 |
| 3 | WP# / IO2 | M17 |
| 4 | GND | GND |
| 5 | DI / IO0 | U17 |
| 6 | CLK | U18 |
| 7 | HOLD# / IO3 | P17 |
| 8 | VCC | 3V3 |

There is no way yet to write the external flash from the FPGA, so this checks the ID, the quad
read path and its speed, not stored data. A writer comes with stage Y5.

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
