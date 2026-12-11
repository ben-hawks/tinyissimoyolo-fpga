# Accelerator design and data formats

What a collaborator needs to reproduce a result bit for bit or to write another implementation.
`model.py` is the definition of correct; if this file and `model.py` disagree, `model.py` wins.

## Which network

The accelerator runs `model.ACCEL_NET` = `tinyissimo_deep4` (Ben's decision, 2026-12-11), with
run R9's weights in `weights/tinyissimo_deep4_voc3.{bin,json}`: 14 3x3 convolutions, two dense
layers, 1,405,536 parameters, 152.1 M MACs, a flash image of 1,410,688 bytes. Simulated at
11,673,358 cycles per frame, 233 ms at 50 MHz with quad flash (`docs/EXPERIMENTS.md`, R9); placed
and routed at 9,222 LUT cells, 3,017 FF, 62 block RAMs, 18 multipliers, 52.5 to 54.5 MHz over 5 seeds. The
engine is generic: `model.py` generates the layer table for any network in `NETS`, and the buffers
are sized from it, so `tinyissimo` (the paper reconstruction, R4) and the other studies still
build and simulate with their own weights. `build_core.sh` and `sim/run_core.py trained` default
to `ACCEL_NET`. The weights fit the on-board 8 MB W25Q64JV at the 0x200000 offset the flash test
uses (they end at 0x358A80). Nothing has run on a board.

## Arithmetic

For every layer, with integer input `x`, weights `w`, bias `b` and one constant `shift`:

```
acc = sum(x * w) + b                 3x3 window with zero padding 1, or all inputs for a dense layer
y   = clamp(acc >> shift, 0, 255)    arithmetic shift (floor); this is ReLU plus saturation
      last layer: clamp(acc >> shift, -128, 127)
then 2x2 max pool, stride 2, if the layer pools; an odd last row or column is dropped
```

| Value | Type | Meaning |
|---|---|---|
| Input pixel | unsigned 8-bit | value / 256 (8 fraction bits); RGB, channel order R, G, B |
| Activation | unsigned 8-bit | value / 2^fa[k], one `fa` per layer boundary |
| Weight | signed 8-bit, -127..127 | value / 2^fw[k] |
| Bias | signed 32-bit | value / 2^(fa[k] + fw[k]) |
| Shift | unsigned 8-bit | fa[k] + fw[k] - fa[k+1], never negative |
| Accumulator | signed 32-bit | the golden model asserts it never overflows |

All scales are powers of two, so the hardware needs no multiplier for rescaling. The scales of a
trained network are in its export report (`weights/*.json`, fields `scales` and `shifts`).

## Feature-map layout

A feature map is stored as bytes in `[channel][row][column]` order: address =
`(c * H + row) * W + column`. The dense layers read the 2x2x128 map in that same order, which is
what PyTorch's `flatten` gives, so no reordering is needed between conv5 and fc1.

## Weight image (flash)

Layers in order. For each layer:

1. one byte: `shift`
2. for each group of P = 16 output channels, in order:
   - weights, tap-major: for each tap `t = (ic * K + ky) * K + kx` (K = 3 for conv, 1 for dense),
     16 bytes, one per output channel of the group
   - 16 biases, 4 bytes each, little endian

The three-class network is 411,511 bytes. `model.py`'s `flash_image()` writes it and
`train/train.py export` produces it from a trained model.

## Network output

128 signed bytes, index = `channel * 16 + gy * 4 + gx`, channels 0..7 = x, y, sqrt(w), sqrt(h),
confidence, person, chair, car. Two encodings exist, recorded as `head` in the export report:

| | `linear` (YOLOv1 loss) | `sigmoid` (CIoU + cross-entropy) |
|---|---|---|
| Fraction bits | 6 (range -2..1.98) | 4 (range -8..7.94) |
| Value v | byte / 64 | sigmoid(byte / 16) |
| Box centre | ((v_x + gx) / 4, (v_y + gy) / 4) of the image | same |
| Box size | (max(v_w, 0)^2, max(v_h, 0)^2) of the image | (v_w^2, v_h^2) |
| Score per class | clamp(v_conf, 0, 1) x clamp(v_class, 0, 1) | v_conf x v_class |

Then per-class non-maximum suppression at IoU 0.5. Decoding is not in the FPGA yet; the
reference is `decode()` and `detections()` in `train/train.py`.

## Engine (`rtl/yolo_core.v`)

- One layer at a time, one group of 16 output channels at a time. For a group: for every output
  pixel walk the taps, one feature-map byte per clock against 16 weights (16 multipliers),
  accumulate, shift, clamp, pool, write 16 bytes.
- Weights are double-buffered (since 2026-12-10). A loader reads the flash stream into one of two
  banks of the filter RAM (2 x 2048 x 128 bits, one write and one read port) together with that
  group's 16 biases and the layer's shift, while the compute side works from the other bank. A
  bank is marked full when loaded and freed when its group finishes, so loading group g+1 overlaps
  computing group g, across layer boundaries too. A group then costs about the larger of its
  compute and its load instead of their sum.
- Two byte RAMs hold feature maps and alternate as source and destination. RAM A holds
  the image; layer 0 writes B. Dense layers run as 1x1 convolutions on a 1x1 map. Each RAM is
  sized to the largest map it ever holds (`BUF_A_BYTES`, `BUF_B_BYTES` in `layers.vh`): A holds
  the image and the outputs of odd-numbered layers, B the outputs of even-numbered ones. For the
  88x88 network that is 23,232 and 30,976 bytes (12 and 16 block RAMs); before commit c2d597d
  both were a fixed 32 kB.
- The layer table (sizes, pooling, offsets) is generated by `model.py` into `layers.vh`.
- Weights are read from flash once per frame, in the order above, so nothing but the current
  and next group's filters is held on chip.

Compute states: idle, per-layer configure, wait for a full bank, then per pixel: MAC, drain
(4 cycles), post-process, write; then group end (frees the bank). Loader states: idle, per-layer
configure, read shift, wait for a free bank, load weights, load biases.

The MAC pipeline takes one tap per clock and has four register stages after the S_MAC cycle that
computes the tap address (since 2026-12-09; it was address, RAM read, multiply-accumulate before):

| Clock | Feature map | Weights |
|---|---|---|
| S_MAC | tap address computed | filter RAM addressed by tap index `t` |
| +1 | address registered, presented to the feature-map RAM | filter RAM data out |
| +2 | feature-map RAM data out | delayed one clock |
| +3 | data registered; 16 products computed | delayed a second clock |
| +4 | products registered; added to the accumulators | |

The address register keeps the tap arithmetic out of the block RAMs' address and write-enable
decode. The data register keeps the read multiplexer (one input per block RAM of a buffer) out of
the multiplier's path. Each costs one clock per output pixel (each of the four pooled positions),
about 0.25% of a frame. The arithmetic is unchanged.

## Memory interfaces

- `rtl/flash_stream.v`: sequential SPI NOR read. `MODE` 0 = plain read (0x03), 1 = dual output
  (0x3B), 2 = quad output (0x6B, needs the quad-enable bit and IO2/IO3 wired). SCK = clk / 2.
  The next byte is shifted in while the previous one waits for `ready`, so a consumer that keeps
  up gets 16, 8 or 4 clocks per byte (17, 9 or 5 before 2026-12-10). The engine testbench and
  `yolo_synth_top.v` use quad mode; `sim/run_core.py --dual` simulates dual. Our i9 designs use the
  on-board flash through the four standard pins only (dual at best; whether its IO2/IO3 reach the
  FPGA is not checked); quad is tested on the external flash breakout (`README.md`) and is meant
  for the PCB.
- `rtl/psram_qspi.v`: QSPI PSRAM (APS6404L-style): reset 0x66 / 0x99, quad write 0x38, fast quad
  read 0xEB with 6 wait clocks, bursts of 32 bytes to respect the 8 us chip-select limit. Not
  used by the engine yet; kept for the PCB that carries a PSRAM.

## hls4ml as a front end (`tools/from_hls4ml.py`)

A network held as an hls4ml model graph can be written out as the engine's flash image and layer
table. hls4ml only parses the model and carries each layer's fixed-point types; no hls4ml backend
or HLS tool is involved, and the engine itself is unchanged. The script refuses anything the
engine cannot run. The mapping:

| Engine | hls4ml configuration |
|---|---|
| Pixels value / 256 | input `result` = `ufixed<8,0>` |
| Weights signed 8-bit at 2^-fw | layer `weight` = `fixed<8, 8 - fw>`; the float weights must be exact in it |
| Activations unsigned 8-bit at 2^-fa, shift then clamp | the ReLU's `result` = `ufixed<8, 8 - fa, TRN, SAT>` |
| Last layer signed 8-bit | its `result` = `fixed<8, 8 - fa, TRN, SAT>`, no ReLU |
| Shift | derived: fa(in) + fw - fa(out) |

Accepted layers: 3x3 convolution with stride 1 and padding 1, or dense, each followed by ReLU
(except the last) and, for convolutions, optionally by 2x2 max pooling. Batch normalisation must
be folded beforehand. hls4ml's Keras front end is channels-last, so convolution weights are
transposed and the first dense layer's inputs are reordered from `[row][column][channel]` to the
engine's `[channel][row][column]`.

Checked with `python tools/test_from_hls4ml.py predict` (hls4ml and Keras versions in
`versions.txt`; Keras front end only, other front ends untried):
- round trip engine weights -> Keras + hls4ml -> engine weights is byte-identical for the small
  random network and for run R4's trained network (411,511 bytes);
- hls4ml's own compiled C++ model of the small network equals `model.py` on 1,024 of 1,024
  outputs over 64 random images, so the two arithmetic definitions agree there. Not run for the
  full network;
- a stride-2 convolution is refused.

Not done: a registered hls4ml backend, per-channel precisions, and training a network in an
hls4ml-supported quantization library and bringing it in this way.

## Input size study (112x112, not adopted)

`tinyissimo112` in `model.py` is the same seven layers on a 112x112x3 image, built only to see
what a larger input costs on the 45F. **It is a study, not a decision to change the
accelerator**; the accelerator is still the 88x88 network, and no 112 network has been trained.
The final map becomes 3x3x128, so fc1 has 1,152 inputs instead of 512.

| | `tinyissimo` (88x88) | `tinyissimo112` (112x112) |
|---|---|---|
| Parameters (three-class head) | 409,248 | 573,088 |
| MACs per frame | 34.0 M | 56.3 M |
| Flash image | 411,511 bytes | 575,351 bytes |
| Feature-map buffers A / B | 23,232 / 30,976 bytes | 37,632 / 50,176 bytes |
| Simulated frame, dual-mode flash | 5,791,413 cycles (116 ms at 50 MHz) | 8,816,981 cycles (176 ms at 50 MHz) |
| `TRELLIS_COMB` (of 43,848) | 8,038 (18%) | 8,536 (19%) |
| `TRELLIS_FF` | 2,163 | 2,174 |
| `DP16KD` block RAMs (of 108) | 43 = 12 + 16 + 15 filter | 59 = 19 + 25 + 15 filter |
| `MULT18X18D` (of 72) | 18 | 18 |
| Max frequency, 5 seeds: median (min to max) | **54.9 MHz** (53.7 to 55.3), all 5 pass 50 MHz | **54.0 MHz** (53.2 to 54.9), all 5 pass 50 MHz |

These figures are for the current engine, with the four-stage MAC pipeline. The 112 network did
not meet 50 MHz with the engine as it was; the history is below.

How these are known (2026-12-09, tools in `docs/versions.txt`):

- Cycles: Icarus simulation, `python sim/run_core.py tiny odd tinyissimo tinyissimo112 trained:0`,
  all PASS with every output byte equal to `model.py` (128 of 128 for the full networks; random
  weights and image, and for `trained:0` run R4's exported weights on VOC2007 test image 0).
- Resources and frequency: placed and routed with `./build_core.sh <net> <seed>`, seeds 1 to 5,
  LFE5U-45F, CABGA381, speed 6, 50 MHz target, core plus flash reader only (not a board design).
  Resource counts are identical across seeds; only frequency varies.
- The block-RAM counts match the paper estimate of 2,048 bytes per `DP16KD` as 2K x 9:
  ceil(37,632 / 2,048) = 19, ceil(50,176 / 2,048) = 25, filter 2,048 x 128 bits = 15.
- Nothing here has run on hardware.

Three engine versions were measured, all on the same day with the same tools:

| Engine | Network | LUT cells | FF | Fmax per seed 1-5 (MHz) | Median | Seeds passing 50 MHz | Frame cycles |
|---|---|---|---|---|---|---|---|
| c2d597d: 2 register stages after S_MAC | 88x88 | 8,032 | 1,879 | 54.68, 53.66, 52.62, 51.13, 52.87 | 52.9 | 5 | 5,762,405 |
| | 112x112 | 8,379 | 1,889 | 46.84, 43.76, 45.08, 40.05, 41.35 | 43.8 | 0 | 8,769,317 |
| + data register after the RAM | 88x88 | 7,977 | 2,017 | 53.71, 54.88, 53.24, 54.55, 52.72 | 53.7 | 5 | 5,776,909 |
| | 112x112 | 8,568 | 2,027 | 49.62, 45.67, 47.33, 45.96, 51.51 | 47.3 | 1 | 8,793,149 |
| + address register (current) | 88x88 | 8,038 | 2,163 | 53.73, 55.01, 54.53, 55.27, 54.86 | 54.9 | 5 | 5,791,413 |
| | 112x112 | 8,536 | 2,174 | 53.17, 53.99, 54.90, 54.61, 53.73 | 54.0 | 5 | 8,816,981 |

Block RAMs (43 and 59) and multipliers (18) were the same in all three.

What it shows:

- **With the original engine the 112 network fit but missed 50 MHz on every seed.** In four
  seeds the critical path ran from a feature-map block RAM's read port, through the read-data
  multiplexer across that buffer's 19 or 25 RAMs, into a multiplier. In the fifth it ran from the
  tap counter `ky`, through the tap address arithmetic, to a buffer-B RAM's write enable. Routing
  was 10.6 to 14.5 ns of each 21 to 25 ns path, because the larger buffers spread over more of the
  die.
- Registering the RAM data removed the first path. The address path then limited every 112 seed:
  from `k3` or `ky` to a buffer-B RAM's write-enable decode, which depends on the address because
  the buffer spans many RAMs. Registering the address removed that too.
- **With both registers, both networks meet 50 MHz on all five seeds**, and the 112 network is
  within 1 MHz of the 88x88 one. In all ten builds the critical path is now the post-processing
  step: `shift`, through the shift, clamp and pooling compare, to the `pmax` clock enable (about
  18.5 ns, two-thirds routing).
- Cost of the two registers: about 150 flip-flops and 0.5% more cycles per frame. LUT counts moved
  by less than 2%, up or down.
- At 50 MHz a 112 frame takes 176 ms against 116 ms for 88x88, 1.52 times as long. About 5.18 M
  cycles of it (59%) are flash reads at 9 cycles per byte. Logic grows 6%; the real cost is 16 more
  block RAMs and 40% more flash and weight traffic.
- The original-engine 88x88 numbers agree with the earlier single-seed result (8,187 LUTs, 1,878 FF,
  47 block RAMs, 18 multipliers, 51.3 MHz), except where the buffer change explains the difference:
  4 fewer block RAMs (12 + 16 instead of 16 + 16) and 155 fewer LUTs (presumably the smaller read
  multiplexer; not checked). 51.3 MHz is within that five-seed range.
- `build_core.sh` exits 0 when the design meets 50 MHz, 2 (printing `TIMING FAIL`) when it does not,
  and 1 on a tool error. Before 2026-12-09 it exited 1 for both failures, since nextpnr itself
  exits non-zero when timing fails.

## Quad flash and overlapped weight loading (2026-12-10)

Two engine changes, agreed with Ben: the flash reader streams without a hold clock per byte and
runs in quad mode, and the engine loads the next group's weights while computing the current one
(see "Engine" above). Same arithmetic; outputs unchanged.

Frame cycles at 50 MHz, Icarus simulation, every output byte equal to `model.py`:

| Network | Old engine, dual flash | New engine, dual flash | New engine, quad flash |
|---|---|---|---|
| `tinyissimo` (R4), random weights | 5,791,413 (116 ms) | 4,490,541 (90 ms) | **3,125,704 (63 ms)** |
| `tinyissimo` with R4's trained weights, test image 0 | 5,791,413 (116 ms) | | **3,125,704 (63 ms)** |
| `tinyissimo_deep` with R7's trained weights, test image 0 | 11,220,999 (224 ms) | | **5,901,234 (118 ms)** |
| `tinyissimo_deep3` (R8 network), random weights | | | **8,787,296 (176 ms)** |
| `tinyissimo_deep4` with R9's trained weights, test images 0-2 | | | **11,673,358 (233 ms)** |

Placed and routed (`./build_core.sh <net> <seed>`, LFE5U-45F CABGA381 speed 6, core plus flash
reader only, quad mode):

| Network | LUT cells | FF | Block RAMs | Multipliers | Fmax (MHz) |
|---|---|---|---|---|---|
| `tinyissimo`, old engine (for reference) | 8,038 | 2,163 | 43 | 18 | 54.9 median, 5 seeds |
| `tinyissimo` | 8,670 | 3,026 | 58 = 12 + 16 + 30 filter | 18 | 54.09, 54.48, 55.13, 54.71, 55.45 (median 54.7); all 5 pass 50 |
| `tinyissimo_deep` | 8,992 | 3,019 | 58 | 18 | 54.51 (seed 1) |
| `tinyissimo_deep3` | 9,029 | 3,018 | 62 = 16 + 16 + 30 | 18 | 54.19 (seed 1) |
| `tinyissimo_deep4` (the accelerator's network) | 9,222 | 3,017 | 62 | 18 | 52.75, 53.95, 52.49, 54.52, 54.01 (median 53.95); all 5 pass 50 |

What it shows:

- The 88x88 frame is 1.85 times faster (116 to 63 ms); R7's network 1.90 times (224 to 118 ms).
  Overlap alone (dual flash) gives 116 to 90 ms; quad gives the rest.
- Cost: 15 more block RAMs for the second filter bank, about 860 more flip-flops (the second set
  of biases) and 630 more LUTs. 58 of 108 block RAMs and 20% of the LUTs are used, leaving room for
  camera capture and the rest of a system design.
- The cycle model used for planning (per group, the larger of compute and 4.08 clocks per weight
  byte) predicted 66, 124 and 182 ms for the three networks; simulation gives 63, 118 and 176.
- The flash reader alone, `python sim/run.py`: 1,000 bytes in 4,082 clocks in quad mode (was
  about 5,000) and 8,082 in dual mode (was about 9,000); all flash and PSRAM tests pass.
- Quad mode needs the flash's quad-enable bit and IO2/IO3 wired; tested so far only against the
  simulation model. **Nothing here has run on a board.**

## Verified, and not

| Claim | Evidence |
|---|---|
| Engine equals the golden model | Icarus simulation, two small networks and the full 88x88 and 112x112 networks with random weights: 128 of 128 output bytes each, with the per-network buffers and the four-stage MAC pipeline (2026-12-09). `python sim/run_core.py tiny odd tinyissimo tinyissimo112` |
| Golden model equals the quantized PyTorch model | `train.py export` on the whole test set: 0 of 274,688 outputs differ (run R1) |
| Engine with trained weights | Icarus simulation of run R4's exported `weights/tinyissimo_voc3.bin` on VOC2007 test image 0: 128 of 128 output bytes equal the output stored at export, 5,791,413 cycles. One image only; re-run after the buffer and pipeline changes. `python sim/run_core.py trained:0` |
| 88x88 fits and meets 50 MHz on the 45F | placed and routed, five nextpnr seeds, new engine with quad flash: 8,670 LUT cells, 3,026 FF, 58 block RAMs, 18 multipliers; 54.7 MHz median, 54.1 MHz worst (old engine: 8,038 / 2,163 / 43 / 18, 54.9 median). Not on a board |
| 112x112 (study only) | placed and routed, five seeds: 8,536 LUT cells, 2,174 FF, 59 block RAMs, 18 multipliers; 54.0 MHz median, 53.2 MHz worst. It missed 50 MHz on all seeds before the MAC pipeline gained two registers. Simulated: 8,816,981 cycles. See "Input size study" |
| Frame time | simulation, new engine with quad flash: 3.13 M clocks = 63 ms at 50 MHz for 88x88 (116 ms on the old engine with dual flash); R7's network 118 ms. See "Quad flash and overlapped weight loading" |
| Flash and PSRAM controllers | simulation only, against models written by the same author from memory of the datasheets. **Nothing has run on a board.** |
| Colorlight i9 pins, UART pin J17, breakout pinouts | from memory of public pinouts; unconfirmed |
