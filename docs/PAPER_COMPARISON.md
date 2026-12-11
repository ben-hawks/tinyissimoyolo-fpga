# This work against the original TinyissimoYOLO paper

Reference: Moosmann, Giordano, Vogt, Magno, "TinyissimoYOLO: A Quantized, Low-Memory Footprint,
TinyML Object Detection Network for Low Power Microcontrollers", arXiv:2306.00001.

This is an independent reimplementation from the paper's text. No code, weights or dataset
scripts for the original network were found (the public ETH-PBL/TinyissimoYOLO repository holds
later, different variants), and we have not been in contact with the authors. Each row says
whether our choice is **stated** in the paper, **inferred** from it, or **ours** (the paper is
silent or we chose differently). Paper values in this file were read from the arXiv text in
December 2026; check them against the paper before quoting.

## What the authors' public repository contains (checked 2026-12-09)

[ETH-PBL/TinyissimoYOLO](https://github.com/ETH-PBL/TinyissimoYOLO) at commit 19bea4b (2025-02-11)
is the code for two later papers, arXiv:2311.01057 (smart glasses, GAP9) and DSORT-MCU. It does
not contain the network of arXiv:2306.00001:

- It is a fork of Ultralytics with four model files: `tinyissimo-v1.yaml`, `-v1-small`, `-v5`, `-v8`.
- `tinyissimo-v1` ("v1.3" in their script) is a different network: 11 3x3 convolutions (32 to 256
  channels; 16 to 128 in the small one), five max pools, then a 1x1 convolution and the
  Ultralytics detection head. There is no dense layer and no 88x88 configuration.
- Training there: Ultralytics' loss and augmentation, SGD, COCO, 256x256 input, 1,000 epochs,
  batch 512 (`a_train_export.py`).
- No trained weights are in the repository, and no licence file; the Ultralytics code it
  includes is marked AGPL-3.0.

So it does not settle any of the open rows below. It does show the direction the authors took
afterwards: a convolutional head, a modern loss, COCO and a larger input.

## Network

| Item | Paper | Here | Status |
|---|---|---|---|
| Input | 88x88x3 | 88x88x3 | stated. A 112x112 variant (`tinyissimo112`) exists in `model.py` as a hardware sizing study only; it is not used or trained (`docs/DESIGN.md`, "Input size study") |
| Convolutions | 3x3 only, 16 channels rising to 128, max pool stride 2 after each | five 3x3 convs with 16, 32, 64, 128, 128 channels, 2x2 max pool after each | inferred: the only layout we found that meets every stated fact |
| Dense layers | one 256-unit fully connected layer, then the output | 512 -> 256 -> output | inferred |
| Parameters | 422k | 421,584 with the 4x4x11 head; 409,248 with the three-class head | inferred; the match to 422k is our evidence for the layout |
| Output | 4x4 grid; VOC variant: one box and three classes per cell | 4x4 x (4 box + 1 confidence + 3 classes) = 128 | stated (B=1 for VOC) |
| Padding, activation | not given | zero padding 1, ReLU | ours |
| Batch norm | not given | after every conv and the first dense layer in float training, folded before quantization | ours |
| Pool on odd sizes | not given | 11 -> 5 and 5 -> 2: last row and column dropped | ours |
| MACs | about 29 M implied (5.5 ms at 50 MHz, about 107 MACs per cycle on MAX78000) | 34.0 M | inferred cross-check; the 15% gap is unexplained |
| Network the accelerator runs | the five-convolution network above | since 2026-12-11, `tinyissimo_deep4` (run R9): 14 convolutions (16, 32, then four each at 64, 128 and 128 channels, the last of each four pooling), dense 256 and 128 output; 1,405,536 parameters, 152.1 M MACs. The rows above describe `tinyissimo`, our reconstruction of the paper's network, which stays in `model.py` | **different**: Ben's choice for accuracy (51.0% against 37.0% for our reconstruction, our protocol); about 3.3 times the paper's parameters and 4.5 times our reconstruction's MACs |

## Data

| Item | Paper | Here | Status |
|---|---|---|---|
| Dataset | Pascal VOC | Pascal VOC 2007 and 2012 | stated (years not given) |
| Classes | person, chair, car | person, chair, car | stated |
| Image filter | at most three objects per image | 1 to 3 objects of the three classes; objects of other classes are not counted; difficult objects count toward the 3 | ours in the details |
| Train / test split | not given | train: VOC2007 trainval + VOC2012 trainval (6,609 images after the filter). test: VOC2007 test (2,146 images) | ours |
| Resize | not given | stretch to square, no letterbox | ours |
| Augmentation | not given | random crop keeping 70-100% of the image, horizontal flip, brightness, contrast and colour gain | ours |
| Extra data | none mentioned | optional: COCO train2017 with the same filter (37,803 images), training only | **different** |

## Training

| Item | Paper | Here | Status |
|---|---|---|---|
| Loss | YOLOv1 | `--head linear`: YOLOv1 (coordinates x5, no-object x0.5, confidence target = IoU, sqrt of width and height). `--head sigmoid`: CIoU box loss and cross-entropy | linear: stated. sigmoid: **different** |
| Optimizer | SGD, learning rate and weight decay 5e-4 | AdamW, one-cycle schedule, peak 2e-3, weight decay 5e-4, batch 64 | **different** |
| Epochs | 350 float + 300 quantization-aware | see `EXPERIMENTS.md` per run | **different** |
| Class sampling | not given | optional oversampling of chair and car images (`--balance`) | ours |
| Pretraining and distillation | none mentioned; trained from scratch | R10 only: distilled from a ResNet-18 teacher (T1) that started from ImageNet weights, so R10 depends indirectly on data outside VOC and COCO. All other runs train from scratch | R10: **different** |
| Framework | ai8x-training (MAX78000 flow) | PyTorch, own script | **different** |

## Quantization

| Item | Paper | Here | Status |
|---|---|---|---|
| Weights | 8-bit | signed 8-bit, power-of-two scale per layer | stated width; scheme ours |
| Activations | set by the MAX78000 flow | unsigned 8-bit, power-of-two scale per layer, saturating; last layer signed | ours |
| Biases | not given | signed 32-bit | ours |
| Method | quantization-aware training | straight-through rounding with the exact hardware arithmetic in the forward pass; scales calibrated once and fixed | ours |

## Evaluation

| Item | Paper | Here | Status |
|---|---|---|---|
| Metric | mAP 58.5% (person 57.4, chair 30.2, car 65.1) | mAP on VOC2007 test after our filter | protocol in the paper **not given** |
| Rule | not given | VOC2010+ rule: area under the interpolated precision/recall curve, IoU >= 0.5, difficult objects ignored, per-class non-maximum suppression at 0.5, score = confidence x class | ours |
| Model scored | not stated whether float or quantized | both; the number we call final is the integer golden model, which is what the FPGA computes | ours |

**Do not compare our mAP with the paper's 58.5% as like for like.** The split, the filter details
and the scoring rule may all differ. As a sanity check from memory (not re-checked): full-size
YOLOv1 scores roughly 64, 36 and 56 AP on these classes on VOC2012 test, which a 422k-parameter
network would not be expected to beat under the same rule.

## Known weaknesses of our protocol

- Runs R1 to R4 chose their checkpoint by test-set mAP, so their test numbers are slightly
  optimistic. From R5 on, 600 VOC training images are held out (`--val 600`, fixed split) to
  choose the checkpoint, and the test set is only reported.
- One seed per run; no variance estimate.
- The network layout is a reconstruction.

## Questions for the original authors

1. The layer table: channel counts, padding, and whether the dense head is 512 -> 256 -> output.
2. Which VOC years and which split for training and for the reported mAP.
3. The exact image filter ("at most three objects": of the three classes, or of any class?).
4. Resize method and augmentation.
5. The scoring rule (IoU threshold, 11-point or area, difficult objects, float or quantized model).
6. Batch norm and bias handling in the MAX78000 flow.
7. Whether weights or the training configuration can be shared.

## Hardware

Not comparable in kind: the paper runs on microcontrollers with accelerators (MAX78000, GAP9 and
others); this is a custom engine on an FPGA. See `DESIGN.md`. Paper figure used above: 5.5 ms per
inference on the MAX78000 at 50 MHz. Ours: 115 ms per frame in simulation at 50 MHz, most of it
reading weights from flash.
