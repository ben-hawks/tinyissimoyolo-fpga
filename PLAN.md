# TinyissimoYOLO on the LFE5U-45F

A side project to the alkaid/XLS bench: run TinyissimoYOLO (Moosmann et al., arXiv:2306.00001)
on a bare 45F with weights streamed from QSPI NOR flash and feature maps in block RAM. This is a
hand-built, time-multiplexed accelerator; neither bench flow can unroll a network this size.

## The network (reconstructed, not confirmed)

The paper gives no layer table. It states: 88x88x3 input, 3x3 convolutions only, 16 channels
at the input rising to 128, stride-2 max pooling after every convolution, one 256-unit fully
connected layer, a 4x4 output grid, 8-bit weights, 422k parameters. The only layout I found
that satisfies all of that is below, and it comes to **421,584 parameters with biases**:

| Layer | Input | Output (after 2x2 pool) | Parameters | MACs |
|---|---|---|---|---|
| conv1 3x3 | 88x88x3 | 44x44x16 | 448 | 3.35 M |
| conv2 3x3 | 44x44x16 | 22x22x32 | 4,640 | 8.92 M |
| conv3 3x3 | 22x22x32 | 11x11x64 | 18,496 | 8.92 M |
| conv4 3x3 | 11x11x64 | 5x5x128 | 73,856 | 8.92 M |
| conv5 3x3 | 5x5x128 | 2x2x128 | 147,584 | 3.69 M |
| fc1 | 512 | 256 | 131,328 | 0.13 M |
| fc2 (WiderFace head, 4x4x11) | 256 | 176 | 45,232 | 0.05 M |
| Total | | | 421,584 | 34.0 M |

We build the **three-class head** (4x4 grid x (5 + 3) = 128 outputs, as the paper's PascalVOC
variant): fc2 is 256 -> 128 and the total is 409,248 parameters. One class is the fallback.

Cross-check: the paper reports 5.5 ms at 50 MHz and about 107 MACs per cycle on the MAX78000,
which is about 29 M MACs. Padding 1, ReLU, and whether batch norm is folded are assumptions.
The public ETH-PBL/TinyissimoYOLO repository holds later, different variants (v1.3, v5, v8).
No pretrained weights for the original were found, so real weights mean training it ourselves.

## Budgets on the 45F

- **Feature maps:** the largest pair is conv1's input (23 kB) and output (31 kB). Two ping-pong
  buffers of 32 kB each are 0.5 Mbit of the 1.94 Mbit of block RAM. (Since 2026-12-09 each buffer
  is sized to its largest map: 23,232 and 30,976 bytes, 28 block RAMs.)
- **Weights:** 422 kB, read from flash once per frame in layer order. The loop order is one
  output filter at a time, so only one filter (at most 1,152 bytes) is held on chip.
- **Compute:** 34 M MACs. With 16 multipliers at 50 MHz that is about 42 ms; with 64, about 11 ms.
- **Flash read time:** measured in simulation at 9 clock cycles per byte in dual mode, so 152 ms
  at the test's 25 MHz clock and SCK = 12.5 MHz. This, not compute, sets the frame rate. A
  faster system clock, SCK at the full clock rate, and quad mode on the PCB are the levers.
  (2026-12-10: quad mode and overlapping the load with compute are done; see Y4b.)

## Stages

- [x] **Y0. Memory tests in simulation.** Flash reader (plain, dual- and quad-output read) and QSPI
      PSRAM controller, each with a test design and a behavioral model. `python sim/run.py`.
- [ ] **Y1. Memory tests on the Colorlight i9.** Bitstreams build (`build_i9.sh`); needs
      Ben and the board. See `README.md`. Gate: flash CRC matches, PSRAM reports 0 errors.
- [x] **Y2. Golden model.** `model.py`: integer model (unsigned 8-bit activations, signed
      8-bit weights, 32-bit biases, one shift per layer, saturating), random weights with
      calibrated shifts, flash image writer, and the layer table for the RTL.
- [x] **Y3. Conv engine in simulation.** `rtl/yolo_core.v`: 16 output channels at a time,
      one feature-map byte per cycle against 16 weights, fused 2x2 max pool, dense layers as 1x1
      convolutions, weights streamed from the flash model. **Bit-exact** on two small networks
      and on the full network with random weights (128/128 output bytes);
      `python sim/run_core.py tiny odd tinyissimo`.
- [x] **Y4. Place and route** (45F, core plus flash reader): first pass, one seed, 8,187
      `TRELLIS_COMB` (18%), 1,878 FF, 47 of 108 block RAMs, 18 of 72 multipliers, 51.3 MHz against a
      50 MHz target on CABGA256 and CABGA381. With per-network buffers and a four-stage MAC
      pipeline (2026-12-09, five seeds, CABGA381): 8,038 `TRELLIS_COMB`, 2,163 FF, 43 block RAMs,
      53.7 to 55.3 MHz. A 112x112 input was studied and not adopted: 59 block RAMs, 53.2 to
      54.9 MHz (it missed 50 MHz before the pipeline change); `docs/DESIGN.md`, "Input size study". Frame time from simulation: 5.79 M cycles with
      dual-mode flash, so 116 ms at 50 MHz; about 64% of that is reading weights.
- [x] **Y4b. Quad flash and overlapped weight loading** (2026-12-10, Ben's go-ahead): flash
      reader at 4 clocks per byte in quad mode, two filter banks so loading overlaps compute.
      Simulated bit-exact; 3.13 M cycles = 63 ms at 50 MHz for 88x88, 118 ms for R7's network.
      Placed and routed, five seeds: 8,670 LUT cells, 3,026 FF, 58 block RAMs, 54.1 to 55.5 MHz.
      `docs/DESIGN.md`, "Quad flash and overlapped weight loading".
- [ ] **Y5. On the i9:** weights in flash, image in over UART, detections out over UART. The
      camera PMOD (OV2640) can replace the UART image input afterwards.
- [ ] **Speed, when it matters:** SCK at the full clock rate, a PLL above 50 MHz once the tap
      address path is pipelined, and more multipliers per output group.
- [ ] **Y6. Real weights** (in progress; see `train/README.md`). Three classes (person, chair,
      car) as in the paper. Float training, quantization-aware training and export all run, and
      the exported integer model matches the quantized network on every VOC2007 test output.
      Run R4's weights are in `weights/` (37.0% mAP quantized) and the engine reproduces the
      exported output on a test image in simulation. Run R7 (deeper network `tinyissimo_deep`,
      same engine) reaches 44.3% quantized and is also exported and simulated bit-exact; it
      doubles frame time, so which network the accelerator uses is Ben's call. Run R8
      (`tinyissimo_deep3`, 11 convolutions) reaches 49.1% quantized, bit-exact in simulation,
      176 ms per frame on the engine with quad flash and overlapped loading. Run R9
      (`tinyissimo_deep4`, 14 convolutions) reaches 51.0% quantized, 233 ms per frame, bit-exact in
      simulation and placed and routed; **Ben chose it as the accelerator's network on
      2026-12-11** (`model.ACCEL_NET`). Distillation (R10) added only 0.5 points to R8. The paper
      reports 58.5%, under a protocol it does not give; not comparable.
- [ ] **Y7 (optional). alkaid for conv1.** Its 432 weights are constants and conv1 is 10% of the
      MACs; a `da` kernel fed by line buffers could run it while the camera streams. Low priority.

## Decided with Ben (2026-12-09)

- He has the i9 extension board, plus breakouts of the PCB's PSRAM and NOR flash for a breadboard.
- Y5 takes the image over UART first; the camera PMOD comes later.
- Three classes if feasible, one class as the fallback.

Still open: whether `uart_tx` on J17 is right for his extension board.
