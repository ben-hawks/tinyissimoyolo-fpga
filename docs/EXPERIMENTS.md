# Experiment log

One entry per training run, oldest first. Add an entry for every run, including failed and
stopped ones. Logs for each run are in `train/logs/<id>/` (loss per epoch, test mAP at each
evaluation). Checkpoints are not in the repository.

Common to all runs unless an entry says otherwise:

- Code: `train/train.py`. Seed 0 (`torch.manual_seed(0)` and one generator for shuffling and
  augmentation). Batch 64. Float phase: AdamW, weight decay 5e-4, one-cycle learning-rate schedule
  with 5% warm-up. Quantization-aware phase: Adam, peak 2e-4, batch norm folded, scales fixed
  from calibration on 1,000 training images.
- Test set: VOC2007 test after the filter, 2,146 images (person 2,040, chair 316, car 617 objects
  that are not difficult; 428 difficult). Never trained on.
- mAP: VOC area rule at IoU 0.5, see `PAPER_COMPARISON.md`. Columns are mAP, then AP for
  person, chair, car, in percent.
- R1 to R4: "best" is the highest test mAP among the evaluations (every 5 epochs), which is also
  the checkpoint kept. This selects on the test set, so those numbers are slightly optimistic.
- From R5: 600 VOC training images are held out (`--val 600`, fixed split with seed 1234) and not
  trained on. The checkpoint with the best validation mAP is kept, and the test mAP quoted is
  that checkpoint's. Logs hold both (`val_map`, `map`).
- Machine: 4 cores of an Intel Xeon at 2.1 GHz, no GPU. Versions in `versions.txt`.

Datasets (built by `train/prep_voc.py` and `train/prep_coco.py`, 112x112 stored, 88x88 used):

| Set | Images | person | chair | car | difficult / not trained on | sha256 of the cache file (first 12) |
|---|---|---|---|---|---|---|
| VOC train (07+12 trainval) | 6,609 of 16,551 | 6,461 | 1,313 | 1,694 | 1,200 | a9de8d7d9f3c |
| VOC test (07 test) | 2,146 of 4,952 | 2,040 | 316 | 617 | 428 | 4f4d832abc96 |
| COCO train2017 subset | 37,803 of 118,287 | 43,893 | 7,302 | 2,809 | 5,952 | e6278774abba |

## Summary

| Id | Data | Loss | Epochs | Best float | Quantized (golden model) |
|---|---|---|---|---|---|
| R1 | VOC | YOLOv1 | 300 | 31.4 / 44.7, 3.5, 46.1 | 30.9 / 44.7, 4.4, 43.8 (6 epochs) |
| R2 | VOC + COCO | YOLOv1 | 60 | 34.4 / 53.8, 4.4, 45.0 | not run |
| R3 | VOC + COCO, balanced | YOLOv1 | stopped at 6 of 72 | 32.8 at epoch 5 | not run |
| R4 | VOC + COCO, balanced | CIoU + cross-entropy | 60 | 37.8 / 52.5, 6.5, 54.4 | 37.0 / 52.6, 6.3, 52.2 (10 epochs) |
| R5 | as R4, continued from R4 | CIoU + cross-entropy | 60 + 90 | 37.8 / 53.4, 7.2, 52.8 (final epoch 37.7) | not run |
| R6 | as R4, 112x112 input (`tinyissimo112`) | CIoU + cross-entropy | 60 | 38.0 / 54.4, 7.3, 52.2 (chosen on validation) | not run |
| R7 | as R4, deeper network (`tinyissimo_deep`) | CIoU + cross-entropy | 60 | 44.3 / 58.4, 14.1, 60.5 (chosen on validation) | 44.3 / 58.6, 13.5, 60.9 (10 epochs) |
| R8 | as R4, 11 convolutions (`tinyissimo_deep3`) | CIoU + cross-entropy | 60 | 48.4 / 61.7, 18.8, 64.8 (chosen on validation) | 49.1 / 63.2, 19.1, 65.2 (10 epochs) |
| R9 | as R4, 14 convolutions (`tinyissimo_deep4`); **the accelerator's network since 2026-12-11** | CIoU + cross-entropy | 60 | 51.7 / 64.5, 24.3, 66.5 (chosen on validation) | 51.0 / 64.0, 23.4, 65.5 (10 epochs) |
| T1 | teacher for R10: ResNet-18, ImageNet-pretrained, same output (not for the FPGA) | CIoU + cross-entropy | 10 | 56.8 / 68.0, 30.4, 72.1 (epoch 9, chosen on validation: 52.1) | not applicable |
| R10 | R8 continued 20 epochs, distilled from T1 | CIoU + cross-entropy + distillation | 60 + 20 | 49.7 / 62.2, 21.4, 65.6 (epoch 20, chosen on validation: 42.7) | 49.6 / 62.2, 20.7, 65.9 (10 epochs, with teacher) |
| R10c | R8 continued 20 epochs without a teacher (control for R10) | CIoU + cross-entropy | 60 + 20 | 47.4 (epoch 5, chosen on validation: 40.1); final epoch 48.7 | 49.0 / 62.2, 19.2, 65.5 (10 epochs) |

Paper, for reference and not like for like: 58.5 / 57.4, 30.2, 65.1.

## R1: VOC only, YOLOv1 loss (2026-12-09)

```bash
python train/train.py float --epochs 300 --restart
python train/train.py qat --epochs 6 --eval-every 2 --restart
python train/train.py export
```

- Float: best 31.42% at epoch 185; 30.70% at epoch 300. About 14 s per epoch.
- Diagnosis at epoch 300: on 2,000 training images without augmentation the model scores 60.4%
  (69.7, 41.4, 70.2); on the test set 30.7%. It overfits. At IoU 0.3 the test mAP is 44.7%, at
  0.1 it is 53.1%, so box placement is also loose. In cells that hold an object the class is
  right 94% / 56% / 74% of the time on test.
- Quantization: calibrated scales, activation fraction bits [8,5,5,5,6,6,7,6], weight fraction
  bits [4,8,8,8,9,9,6], shifts [7,8,8,7,9,8,7]. Six epochs only, as a test of the path: 30.94%.
- Export: the integer golden model (`model.py`) gives 30.94% and differs from the quantized
  PyTorch forward pass on 0 of 274,688 output values. Flash image 411,511 bytes.
- Code state: before `--train`, `--balance`, `--head` existed; equivalent to the defaults now.

## R2: VOC + COCO, YOLOv1 loss (2026-12-09)

```bash
python train/train.py float --epochs 60 --train voc,coco --restart
```

- 44,412 training images. Best 34.38% at epoch 55; 33.71% at epoch 60. About 95 s per epoch.
- Diagnosis at epoch 60: first 2,000 training images (all VOC) 37.2%, test 33.7%. No overfitting
  any more; the training loss was still falling, so the fit is the limit. Test mAP at IoU 0.3 is
  47.1%, at 0.1 55.1%.
- Person improved by 9 points over R1, car did not, chair stayed near 4%. The COCO subset is
  mostly people.

## R3: as R2 plus class-balanced sampling, continued from R2 (2026-12-09, stopped)

```bash
python train/train.py float --epochs 72 --lr 1e-3 --train voc,coco --balance 0.5 \
    --init <R2 best checkpoint> --restart
```

- Sampling weights: person 1.0, chair 2.42, car 3.34 (an image takes its rarest class's weight).
- Stopped by hand after epoch 6 to free the CPU for R4. Only evaluation: 32.79% at epoch 5
  (51.3, 5.0, 42.1), during the high-learning-rate part of the schedule. Not a result about
  balancing either way.

## R4: VOC + COCO, balanced, CIoU + cross-entropy (2026-12-09)

```bash
python train/train.py float --epochs 60 --train voc,coco --balance 0.5 --head sigmoid --restart
python train/train.py qat --epochs 10 --eval-every 2 --train voc,coco --balance 0.5 --val 0 --restart
python train/train.py export
python sim/run_core.py trained:0
```

- Same as R2 except the loss and the sampling, so the two changes are not separated.
- Loss: 5 x CIoU on the box, cross-entropy on confidence (target = IoU with the object's box,
  no-object cells weighted 0.5) and on each class. All eight outputs per cell pass through a
  sigmoid; the last layer holds logits with 4 fractional bits.
- 44,412 training images. Best 37.80% at epoch 50 (52.5, 6.5, 54.4); 37.68% at epoch 60
  (53.3, 6.3, 53.4). About 100 s per epoch. Ahead of R2 at every evaluation (23.1% at epoch 5
  and 30.0% at epoch 10 against 12.4% and 20.3%) and 3.4 points ahead at the end.
- Chair is still 6.5%. Not diagnosed further yet (no train-set or lower-IoU scores for this run).
- Run from the earlier tree's `train.py` (no `--val`); the checkpoint was chosen on test.
- Quantization: activation fraction bits [8,4,5,6,6,6,6,4], weight fraction bits
  [4,7,7,8,8,9,5], shifts [8,6,6,8,8,9,7]. Ten epochs, `--val 0` so the checkpoint is again
  chosen on test (the log's `val_map` just repeats `map`): 37.03% at epoch 10 (52.6, 6.3, 52.2),
  0.8 points under float and still rising, so more epochs may recover some of it.
- Export: the integer golden model gives 37.03% and differs from the quantized PyTorch forward
  pass on 0 of 274,688 output values. Flash image 411,511 bytes. These are the files in
  `weights/`.
- Engine: the RTL simulated with this flash image on test image 0 gives the 128 output bytes
  stored at export (5,762,405 cycles). One image; nothing on hardware.
- Diagnosis of the kept float checkpoint (epoch 50), mAP at IoU 0.5 / 0.3 / 0.1:
  2,000 VOC training images 45.0 / 58.0 / 65.7 (chair 20.8 at 0.5); 2,000 COCO training images
  33.8 / 47.6 / 57.3 (chair 12.6); test 37.8 / 49.3 / 56.5 (chair 6.5 / 15.3 / 23.3). In cells
  that hold an object the class is right 90% / 74% / 88% of the time on test, and the mean
  confidence there is 0.38 / 0.18 / 0.35 against 0.05 in empty cells. Reading: the network
  underfits (45% on images it trained on), boxes are loose, and chairs are found with low
  confidence even in training images.
- Logs: `train/logs/R4_voccoco_sigmoid_balanced/` (`float_log.json`, `qat_log.json`,
  `export.json`).

## R5: R4 continued for 90 more epochs (2026-12-09 to 12-10)

```bash
python train/train.py float --epochs 90 --lr 1e-3 --train voc,coco --balance 0.5 --head sigmoid \
    --init train/runs_R4/float.pt --val 0 --runs train/runs_R5
```

- Why: R4's diagnosis shows underfitting, and the paper trains for 350 epochs against our 60.
  Distillation was the planned next step, but a teacher's labels add little to ground truth the
  network already cannot fit, and running a large detector over 44,412 images on 4 CPU cores
  would take most of a day. Longer training tests the cheaper explanation first.
- Starts from R4's kept checkpoint (`train/runs_R4/float.pt`), new one-cycle schedule with peak
  learning rate 1e-3 (R4 used 2e-3).
- `--val 0`: R4 trained on all VOC training images, so a hold-out taken now would not be clean.
  The checkpoint is again chosen on test; the final-epoch score, which involves no selection,
  is reported beside it.
- Result: best 37.79% at epoch 75 (53.4, 7.2, 52.8); final epoch 90, with no selection, 37.66%
  (54.0, 7.3, 51.7). R4 was 37.80%. Test mAP stayed between 34.7% and 37.8% throughout and
  between 37.0% and 37.8% from epoch 25 on, while the training loss fell from 5.03 to 4.70.
- What it shows: 90 more epochs do not help. With this data, loss and 88x88 input the network
  sits at about 37.5 to 38%; the limit is not training length. Chair stays near 7%.
- Stopped once at epoch 71 by the 2-hour limit on background jobs and resumed from
  `float_last.pt` with the same command.
- Not quantized or exported; `weights/` still holds R4.
- Log: `train/logs/R5_r4_continued/float_log.json`.

## R6: 112x112 input (2026-12-10)

```bash
python train/train.py float --epochs 60 --img 112 --train voc,coco --balance 0.5 --head sigmoid \
    --runs train/runs_R6 --restart
```

- Why: R4's diagnosis shows loose boxes and underfitting, and R5 shows longer training does not
  help, so the next lever is what the network can see. The `tinyissimo112` engine configuration
  fits the 45F and meets 50 MHz (see `DESIGN.md`, input size study).
- Network: the same seven layers on a 112x112 image. The last feature map is 3x3x128, so fc1 has
  1,152 inputs (295,168 parameters in fc1; flash image 575,351 bytes). Still a 4x4 output grid.
  **A study: the accelerator remains the 88x88 network unless Ben decides otherwise.**
- Same recipe as R4 otherwise (data, sampling, loss, schedule, 60 epochs from random weights).
- Data: the caches store 112x112 images, so evaluation uses them unscaled, and the crop
  augmentation (70 to 100% of the image) now upsamples slightly where at 88x88 it downsampled.
- First run with the validation hold-out: 600 VOC training images are not trained on and choose
  the checkpoint (`--val 600`, the default). R4 trained on those images and chose on test, so R6
  is at a small disadvantage in the comparison.
- About 155 s per epoch expected (21.8 s on VOC alone), so about 2.6 hours.
- Path check before the run (one epoch each of float and quantization-aware training on VOC,
  then export): the golden model for `tinyissimo112` matched the quantized network on 0 of
  274,688 differing outputs.
- Result: checkpoint chosen on validation (epoch 55, validation 33.3%) scores 37.99% on test
  (54.4, 7.3, 52.2); final epoch 37.91%. R4 at 88x88: 37.80%. About 140 to 160 s per epoch.
  Stopped once at epoch 50 by the 2-hour limit and resumed.
- What it shows: a 112x112 input gives no gain worth its cost (16 block RAMs, 60 ms per frame).
  It learns faster early (34.4% against 31.3% at epoch 20) and ends in the same place.
- Validation (600 VOC 07+12 training images) and test disagree by class: chair 15.4% against
  7.3%, car 34.5% against 52.2%. The sets are small and drawn differently; not looked into.
- Not quantized or exported. Log: `train/logs/R6_112/float_log.json`.

## Error analysis after R6 (2026-12-10)

`python train/error_analysis.py train/runs_R6` (and `train/runs_R4`), VOC2007 test, IoU 0.5.
Columns: mAP / person, chair, car.

| | R6 (112) | R4 (88) |
|---|---|---|
| Model | 38.0 / 54.4, 7.3, 52.2 | 37.8 / 52.5, 6.5, 54.4 |
| Ceiling: ground truth passed through the 4x4 grid, one box per cell | 95.0 / 94.2, 92.7, 98.1 | same |
| True box put in cells that hold an object | 52.1 / 71.8, 15.7, 68.7 | 51.6 / 72.0, 14.2, 68.6 |
| True class put in those cells | 41.8 / 55.1, 15.5, 54.8 | 42.3 / 53.6, 15.9, 57.5 |
| Confidence 1 in those cells, 0 elsewhere | 46.6 / 56.9, 27.1, 55.8 | 44.1 / 53.8, 22.5, 56.1 |

Recall at IoU 0.5 by object size (share of image area), R6, detections scoring over 0.05:

| | under 5% | 5 to 25% | over 25% |
|---|---|---|---|
| person (446 / 800 / 794 objects) | 9.4 | 70.4 | 91.7 |
| chair (79 / 164 / 73) | 12.7 | 45.1 | 45.2 |
| car (159 / 163 / 295) | 17.6 | 65.0 | 88.5 |

Reading:
- The output format is not the limit: the grid could reach 95%. 147 of 2,973 objects share a
  cell with a larger one.
- No single component is the limit either. Perfect boxes give +14 points, perfect confidence
  +9, perfect classes +4; each alone leaves the model near 50% or below. The network's features
  are weak across the board, which fits the underfitting seen on training images.
- Small objects are mostly missed: 684 of the 2,973 test objects cover under 5% of the image and
  about 12% of them are found. A larger input did not change that.
- Chairs are found about as often as medium cars are (45% recall) but score 7% AP, so they are
  ranked below false alarms; with perfect confidence chair reaches 27%.
- With R4 (loss), R5 (length) and R6 (input size) all ending at 37.5 to 38%, the remaining
  suspects are the network's depth and width (five convolutions) and what it starts from
  (random weights, no pretraining or teacher).

## R7: deeper network, 88x88 (2026-12-10)

```bash
python train/train.py float --epochs 60 --net tinyissimo_deep --train voc,coco --balance 0.5 \
    --head sigmoid --runs train/runs_R7 --restart
```

- Why: the error analysis above points at the network's capacity. Ben agreed to try a deeper one.
- Network `tinyissimo_deep` (in `model.py`): a second 3x3 convolution, without pooling, ahead of
  the pooled convolution in stages 3, 4 and 5. Layers: conv 16 p, conv 32 p, conv 64, conv 64 p,
  conv 128, conv 128 p, conv 128, conv 128 p, fc 256, fc 128. Same 88x88 input, widths, head and
  output format as `tinyissimo`. **A study, not a change to the accelerator.**
- Cost, from `model.py` and simulation: 741,344 parameters (paper's network: 409,248 with our
  head), 73.3 M MACs (34.0 M), flash image 744,570 bytes (411,511). The engine runs it unchanged:
  `python sim/run_core.py tinyissimo_deep` passes bit-exact with random weights in 11,220,999
  cycles, so about 224 ms per frame at 50 MHz with dual-mode flash (116 ms now). Not placed and
  routed; the engine and buffers are the same size, so resources should match `tinyissimo`.
- Same recipe as R4 otherwise, with the 600-image validation hold-out choosing the checkpoint.
- Path check before the run (one epoch each of float and quantization-aware training on VOC,
  then export): golden model and quantized network differ on 0 of 274,688 outputs.
- Code: `train/train.py` now builds its network from `model.py`'s layer list (`--net`), so
  training and hardware share one definition. Checked that R4's and R6's checkpoints load and
  score as before (37.80% and 37.99%).

Result:

| | mAP | person | chair | car |
|---|---|---|---|---|
| Float, epoch 55 (best validation 39.3%) | 44.3 | 58.4 | 14.1 | 60.5 |
| Float, final epoch 60 | 44.4 | 58.3 | 14.4 | 60.5 |
| Quantized, after 10 epochs of quantization-aware training | 44.3 | 58.6 | 13.5 | 60.9 |
| Golden model (`model.py`) on the exported file | 44.3 | 58.6 | 13.5 | 60.9 |

```bash
python train/train.py qat --epochs 10 --eval-every 2 --train voc,coco --balance 0.5 \
    --head sigmoid --val 0 --runs train/runs_R7 --restart
python train/train.py export --runs train/runs_R7
```

- Gain over R4: +6.5 points float, +7.3 quantized (R4 quantized 37.0). Every class improved;
  chair roughly doubled. Depth was the limit that R5 (length) and R6 (input size) did not reach.
- Quantization costs nothing measurable here (44.3 float, 44.3 quantized). Golden model and
  quantized network differ on 0 of 274,688 output values.
- Exported to `weights/tinyissimo_deep_voc3.{bin,json}` and `_vectors.npz` (744,570 bytes).
  Engine simulation with these weights: `python sim/run_core.py trained@tinyissimo_deep:N`,
  bit-exact (128/128 bytes) on test images 0, 1 and 2, 11,220,999 cycles each. Simulated,
  not placed and routed, not run on a board.
- Error analysis (`train/logs/R7_deep/error_analysis.txt`), float checkpoint: perfect boxes would
  give 56.4 (R4 51.6), perfect confidence 51.9 (R4 44.1), perfect classes 48.1 (R4 42.3). Small
  objects (under 5% of the image) are still mostly missed: recall 11.2 person, 13.9 chair,
  24.5 car. Chair recall on medium objects rose from 45 to 58.
- Still not like for like with the paper's 58.5 (different data filter, head and loss; see
  `PAPER_COMPARISON.md`).
- Adopting this network as the accelerator's would double frame time (224 ms against 116 ms at
  50 MHz) and flash size; that is Ben's decision. `weights/tinyissimo_voc3.*` (R4) stays the
  default.
- Logs: `train/logs/R7_deep/` (`float_log.json`, `qat_log.json`, `export.json`,
  `error_analysis.txt`).

## R8: 11 convolutions, 88x88 (2026-12-10)

```bash
python train/train.py float --epochs 60 --net tinyissimo_deep3 --train voc,coco --balance 0.5 \
    --head sigmoid --runs train/runs_R8 --restart
```

- Why: R7 showed depth was the limit (+7 points). Ben asked for a deeper network that spends the
  engine speed-up from quad flash and overlapped weight loading (branch `quad-overlap`).
- Network `tinyissimo_deep3`: conv 16 p, conv 32 p, then three 3x3 convolutions in each of the
  22x22, 11x11 and 5x5 stages (64, 128, 128 channels, the last of each pooling), fc 256, fc 128.
  1,073,440 parameters, 112.7 M MACs, 11 convolutions. Same input, head and output format.
- Cost: 8,787,296 cycles = 176 ms per frame at 50 MHz on the new engine (simulated, random
  weights; the cycle model had predicted 182 ms). R7's network takes 118 ms there, 224 ms on the
  old engine. Placed and routed, seed 1: 9,029 LUT cells, 62 block RAMs, 54.2 MHz. Largest filter
  1,152 taps; feature-map buffer A grows from 23,232 to 30,976 bytes (about 4 block RAMs).
- Same recipe as R7 (validation hold-out of 600 chooses the checkpoint).

Result:

| | mAP | person | chair | car |
|---|---|---|---|---|
| Float, epoch 55 (best validation 41.3%) | 48.4 | 61.7 | 18.8 | 64.8 |
| Float, final epoch 60 | 48.3 | 61.6 | 18.4 | 64.7 |
| Quantized, after 10 epochs of quantization-aware training | 49.1 | 63.2 | 19.1 | 65.2 |
| Golden model (`model.py`) on the exported file | 49.1 | 63.2 | 19.1 | 65.2 |

```bash
python train/train.py float ... --runs train/runs_R8        # stopped at the 2 h limit at epoch 45, resumed
python train/train.py qat --epochs 10 --eval-every 2 --train voc,coco --balance 0.5 \
    --head sigmoid --val 0 --runs train/runs_R8 --restart
python train/train.py export --runs train/runs_R8
```

- Gain: +4.1 points float over R7 (44.3), +4.8 quantized (R7 44.3); +12.1 quantized over R4
  (37.0). Chair rose again (13.5 to 19.1 quantized).
- The quantized model scores above the float one. Quantization-aware training is 10 more epochs
  at a low rate on all the training data including the 600 validation images (`--val 0`), and the
  float run had not finished improving; the gain is more training, not quantization. As in R4 and
  R7, the quantized number is the last epoch's, not a selection.
- Golden model and quantized network differ on 0 of 274,688 output values. Exported to
  `weights/tinyissimo_deep3_voc3.{bin,json}` and `_vectors.npz` (1,077,629 bytes).
- Engine simulation with these weights (quad flash, overlapped loading):
  `python sim/run_core.py trained@tinyissimo_deep3:N` passes bit-exact (128/128 bytes) on test
  images 0, 1 and 2, 8,787,296 cycles each (176 ms at 50 MHz). Simulated; not on a board.
- Error analysis (`train/logs/R8_deep3/error_analysis.txt`), float checkpoint: perfect boxes would
  give 60.0, perfect confidence 55.3, perfect classes 51.5. Small objects (under 5% of the image)
  are still mostly missed: recall 14.3 person, 15.2 chair, 31.4 car.
- Not like for like with the paper's 58.5 (see `PAPER_COMPARISON.md`).
- Which network the accelerator uses is Ben's decision; `weights/tinyissimo_voc3.*` (R4) stays the
  default until then.
- Logs: `train/logs/R8_deep3/`.

## R9: 14 convolutions, 88x88 (2026-12-10 to 12-11)

```bash
python train/train.py float --epochs 60 --net tinyissimo_deep4 --train voc,coco --balance 0.5 \
    --head sigmoid --runs train/runs_R9 --restart
```

- Why: R8 (11 convolutions) gained another 4 points over R7; this checks whether one more 3x3
  convolution per stage still helps.
- Network `tinyissimo_deep4` in `model.py`: as `tinyissimo_deep3` with a fourth 3x3 convolution in
  each of the 22x22, 11x11 and 5x5 stages (64, 128, 128 channels, the last of each pooling).
  14 convolutions, 1,405,536 parameters, 152.1 M MACs, largest filter 1,152 taps (as R8). Same
  input, head and output format. **A study, not a change to the accelerator.**
- Same recipe as R7 and R8 (validation hold-out of 600 chooses the float checkpoint).
- Trained in a separate cloud session on its own machine (4 cores, Xeon 2.1 GHz, no GPU, as in
  `versions.txt`) so it did not share CPUs with R10. Same library versions as `versions.txt`.
  133 to 175 s per float epoch.
- Interruptions: the container restarted twice. The float run stopped after epoch 43 and the
  quantization-aware run after epoch 1; each was resumed with the same command without
  `--restart`. That restores model, optimizer, schedule, random-generator state and log, so the
  epochs that follow should be the ones an uninterrupted run would give (not checked bit for
  bit). On resume, quantization-aware training recalibrates its scales from `float.pt`; they came
  out identical to the first attempt's.

Result:

| | mAP | person | chair | car |
|---|---|---|---|---|
| Float, epoch 55 (best validation 44.0%) | 51.7 | 64.5 | 24.3 | 66.5 |
| Float, final epoch 60 | 51.1 | 64.0 | 24.1 | 65.3 |
| Quantized, after 10 epochs of quantization-aware training | 51.0 | 64.0 | 23.4 | 65.5 |
| Golden model (`model.py`) on the exported file | 51.0 | 64.0 | 23.4 | 65.5 |

```bash
python train/train.py float ... --runs train/runs_R9        # stopped by a container restart after epoch 43, resumed
python train/train.py qat --epochs 10 --eval-every 2 --train voc,coco --balance 0.5 \
    --head sigmoid --val 0 --runs train/runs_R9 --restart    # stopped after epoch 1, resumed without --restart
python train/train.py export --runs train/runs_R9
python train/error_analysis.py train/runs_R9 > train/logs/R9_deep4/error_analysis.txt
```

- Gain over R8: +3.3 points float (R8 48.4), +1.9 quantized (R8 49.1); +14.0 quantized over R4
  (37.0). Chair rose most (float 18.8 to 24.3, quantized 19.1 to 23.4).
- Unlike R8, the quantized model scores below the float one here (51.0 against 51.7, against
  51.1 for the float final epoch). The float number is the checkpoint chosen on validation, the
  quantized one the last epoch's, as before. Quantization-aware test mAP was still rising
  (49.4, 50.9, 51.0 at epochs 6, 8, 10). One run, one seed: differences under about a point
  between runs are not established as real.
- Golden model and quantized network differ on 0 of 274,688 output values. Exported to
  `weights/tinyissimo_deep4_voc3.{bin,json}` and `_vectors.npz` (1,410,688 bytes).
- Engine simulation with these weights (quad flash, overlapped loading):
  `python sim/run_core.py trained@tinyissimo_deep4:N` passes bit-exact (128/128 bytes) on test
  images 0, 1 and 2, 11,673,358 cycles each: 233 ms per frame at 50 MHz, as the cycle model
  estimated (R8: 176 ms, +33%). Simulated with Icarus Verilog 12.0 (Ubuntu package; the other
  runs used OSS CAD Suite's 14.0), not placed and routed in this session (OSS CAD Suite not
  installed here), not on a board. The engine and buffers are those of R8, so resources should
  match R8's; not checked.
  Checked again in the main session after merging: image 0 passes with OSS CAD Suite's Icarus 14.0
  (same 11,673,358 cycles), and `./build_core.sh tinyissimo_deep4 1` places and routes at 9,222
  LUT, 3,017 FF, 62 BRAM, 18 multipliers, 52.75 MHz (seed 1; passes 50 MHz, one seed only). Not
  on a board.
- Error analysis (`train/logs/R9_deep4/error_analysis.txt`), float checkpoint: perfect boxes would
  give 62.1 (R8 60.0), perfect confidence 59.3 (R8 55.3), perfect classes 55.2 (R8 51.5). Small
  objects (under 5% of the image) are still mostly missed: recall 16.1 person, 17.7 chair,
  35.2 car (R8 14.3, 15.2, 31.4). Chair recall on medium objects rose from 57.3 to 66.5.
- Data-cache check: the caches rebuilt in this session match the table above in image and object
  counts and in the first 12 hex digits of sha256 (VOC train a9de8d7d9f3c, VOC test 4f4d832abc96,
  COCO e6278774abba); no COCO image failed to download.
- Not like for like with the paper's 58.5 (see `PAPER_COMPARISON.md`).
- **Chosen by Ben on 2026-12-11 as the accelerator's network** (`model.ACCEL_NET` in `model.py`;
  `build_core.sh` and `sim/run_core.py trained` now default to it). R4's weights stay in
  `weights/tinyissimo_voc3.*`.
- Logs: `train/logs/R9_deep4/` (`float_log.json`, `qat_log.json`, `export.json`,
  `error_analysis.txt`, console output of each part, `sim_0..2.txt`).

## T1, R10, R10c: distillation (2026-12-10 to 12-11)

Question: does a stronger teacher improve R8's network without changing the hardware?

- Teacher T1 (`train/teacher.py`): torchvision ResNet-18 with ImageNet weights (`IMAGENET1K_V1`),
  taking the student's 88x88 8-bit input upsampled to 128x128 and ImageNet-normalized; its last
  stage (512 x 4 x 4) goes through conv 3x3 256 + BN + ReLU and conv 1x1 to the same 8 x 4 x 4
  logits as the student. Trained with train.py's loss, data, augmentation, class balancing and
  validation hold-out; AdamW, one-cycle, peak 1e-3, 10 epochs, batch 64.
  ```bash
  python train/teacher.py --runs train/runs_T1 --epochs 10 --restart
  ```
  Result: best validation mAP 52.1% at epoch 9; that checkpoint scores 56.8% on the test set
  (person 68.0, chair 30.4, car 72.1), against R8's 48.4% float. Still rising slowly at epoch 10
  (52.1 validation); about 8.5 minutes per epoch on 4 CPUs. Logs in `train/logs/T1_teacher/`.
  The ImageNet start is the likely reason for most of the gap: the teacher has far more capacity
  and pretraining, so it is an upper reference for this data and protocol, not a candidate for the
  FPGA.
  The ImageNet weights are pretraining on data outside VOC and COCO; the student never sees them
  directly, only the teacher's outputs on our training images.
- Distillation loss (`distill_loss` in `train/train.py`, `--teacher`, `--kd`): on top of the
  usual loss, cross-entropy towards the teacher's confidence in every cell, and towards its classes
  and (squared error, weight 5) its box in each cell, weighted by the teacher's confidence. The
  teacher sees exactly the student's augmented input.
- R10: R8's float checkpoint continued for 20 epochs with the teacher (`--init
  train/runs_R8/float.pt --lr 5e-4 --teacher train/runs_T1/teacher.pt`), then quantization-aware
  training with the teacher, as R8 otherwise.
- R10c, the control: the same 20 epochs without the teacher, since R8 was still improving at its
  last epoch and more training alone could explain a gain.

Commands (training Python: the `.venv-train` environment listed in `versions.txt`):

```bash
# R10: float, then quantization-aware, both with the teacher
python train/train.py float --epochs 20 --net tinyissimo_deep3 --train voc,coco --balance 0.5 \
    --head sigmoid --init train/runs_R8/float.pt --lr 5e-4 --teacher train/runs_T1/teacher.pt \
    --runs train/runs_R10 --restart          # container restart after epoch 15; resumed without --restart
python train/train.py qat --epochs 10 --eval-every 2 --train voc,coco --balance 0.5 --head sigmoid \
    --val 0 --net tinyissimo_deep3 --teacher train/runs_T1/teacher.pt --runs train/runs_R10 --restart
python train/train.py export --runs train/runs_R10
# R10c: the same without --teacher, in train/runs_R10c
```

About 5 minutes per epoch with the teacher (its forward pass doubles the cost), 2.2 without.

Results (test mAP / person, chair, car; validation is the 600-image hold-out):

| | Float, chosen on validation | Float, final epoch | Quantized (golden model) |
|---|---|---|---|
| R8 (start point) | 48.4 (validation 41.3) | 48.3 | 49.1 / 63.2, 19.1, 65.2 |
| R10c, 20 more epochs, no teacher | 47.4 (epoch 5; validation 40.1) | 48.7 (validation 39.7) | 49.0 / 62.2, 19.2, 65.5 |
| R10, 20 more epochs, with teacher | 49.7 / 62.2, 21.4, 65.6 (epoch 20; validation 42.7) | same | **49.6 / 62.2, 20.7, 65.9** |
| R9, 14 convolutions, for comparison | 51.7 | 51.1 | 51.0 |

What it shows:

- Without the teacher, 20 more epochs did nothing useful: the restarted one-cycle schedule first
  pushed validation down from R8's 41.3 (40.1, 38.7, 39.9, 39.7 at epochs 5, 10, 15, 20); quantized, R10c ends 0.1
  below R8. So R10's gain is from the teacher, not from more training.
- With the teacher: +1.3 float, +1.4 on validation, but only +0.5 after quantization (49.6
  against 49.1), and quantized R10 is 0.6 points above R10c. One run and one seed each: a
  quantized difference of half a point is not established as real.
- Error analysis of R10's float checkpoint (`train/logs/R10_distill/error_analysis.txt`) against
  R8's: perfect classes 52.7 (R8 51.5), perfect confidence 57.1 (55.3); small-object recall not
  improved (person 14.1, chair 12.7, car 32.7; R8 14.3, 15.2, 31.4; 79 small chairs, so noisy).
- Depth helps more than this teacher: R9 is 1.4 points above R10 after quantization, at 233 ms
  against 176 ms per frame. Distilling R9 from T1 is untested.
- The teacher (56.8) is far above every student; most of what it knows does not transfer through
  this loss. Things not tried: a larger `--kd`, a teacher trained longer, distilling from the start
  rather than from R8's checkpoint, matching intermediate features.

Checks on R10's quantized network:

- Golden model and quantized network differ on 0 of 274,688 output values; flash image 1,077,629
  bytes (same layout as R8).
- Engine simulation (`python sim/run_core.py trained@tinyissimo_deep3:N`, OSS CAD Suite Icarus
  14.0, quad flash): PASS bit-exact, 128/128 bytes, on test images 0, 1 and 2; 8,787,296 cycles
  each (176 ms at 50 MHz), the same as R8. Simulated only; not on a board. Same network and
  engine as R8, so R8's place-and-route numbers apply.
- R10's export is kept as `weights/tinyissimo_deep3_voc3_R10.{bin,json}` and
  `_R10_vectors.npz`, because `export` writes `weights/tinyissimo_deep3_voc3.*`, which stays
  R8's. To simulate R10, copy those three files over the unsuffixed names first, then restore
  them with `git checkout`. R10c's export was checked (0 values differing) and not kept.

Checkpoint choice for quantization-aware training: with `--val 0` there is no validation set, and
until this run `train.py` then kept the epoch with the best **test** score as `qat.pt`. For R8,
R9 and R10c that was the final epoch anyway, so their numbers are unaffected. For R10 it was epoch
8 (50.1); `qat.pt` was rebuilt from the final epoch (10, 49.6) before export, and the test-chosen
one kept aside, outside git. `train.py` now keeps the final epoch when there is no validation set.
The quantized numbers above are all final epochs.

Logs: `train/logs/T1_teacher/`, `train/logs/R10_distill/`, `train/logs/R10c_control/`.

