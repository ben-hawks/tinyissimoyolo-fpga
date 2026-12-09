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

Cross-check: the paper reports 5.5 ms at 50 MHz and about 107 MACs per cycle on the MAX78000,
which is about 29 M MACs. Padding 1, ReLU, and whether batch norm is folded are assumptions.
The public ETH-PBL/TinyissimoYOLO repository holds later, different variants (v1.3, v5, v8).
No pretrained weights for the original were found, so real weights mean training it ourselves.

## Budgets on the 45F

- **Feature maps:** the largest pair is conv1's input (23 kB) and output (31 kB). Two ping-pong
  buffers of 32 kB each are 0.5 Mbit of the 1.94 Mbit of block RAM.
- **Weights:** 422 kB, read from flash once per frame in layer order. The loop order is one
  output filter at a time, so only one filter (at most 1,152 bytes) is held on chip.
- **Compute:** 34 M MACs. With 16 multipliers at 50 MHz that is about 42 ms; with 64, about 11 ms.
- **Flash read time:** measured in simulation at 9 clock cycles per byte in dual mode, so 152 ms
  at the test's 25 MHz clock and SCK = 12.5 MHz. This, not compute, sets the frame rate. A
  faster system clock, SCK at the full clock rate, and quad mode on the PCB are the levers.

## Stages

- [x] **Y0. Memory tests in simulation.** Flash reader (plain and dual-output read) and QSPI
      PSRAM controller, each with a test design and a behavioral model. `python yolo/sim/run.py`.
- [ ] **Y1. Memory tests on the Colorlight i9.** Bitstreams build (`yolo/build_i9.sh`); needs
      Ben and the board. See `yolo/README.md`. Gate: flash CRC matches, PSRAM reports 0 errors.
- [ ] **Y2. Golden model.** Integer model of the table above in the style of `bench/spec.py`
      (8-bit weights and activations, per-layer shifts), random weights first, with test vectors
      and a flash image writer.
- [ ] **Y3. Conv engine in simulation.** One engine: filter buffer, window addressing over a
      stored feature map, N multipliers, accumulate, shift, ReLU, fused 2x2 max pool; the two fully
      connected layers reuse it. Weights from the flash model. Gate: bit-exact on every layer.
- [ ] **Y4. Place and route** for the 45F, CABGA256 and CABGA381: LUTs, block RAM, Fmax, frame time.
- [ ] **Y5. On the i9:** weights in flash, image in over UART, detections out over UART.
- [ ] **Y6. Real weights:** train on WiderFace or a small custom set with QAT, export to the
      golden model's format.
- [ ] **Y7 (optional). alkaid for conv1.** Its 432 weights are constants and conv1 is 10% of the
      MACs; a `da` kernel fed by line buffers could run it while the camera streams. Low priority.

## Open questions for Ben

- Which UART pins and PMOD wiring the i9 setup really has (see `yolo/README.md`).
- Input source for Y5: UART image upload first, OV2640 later?
- One class (faces) or the three-class head?
