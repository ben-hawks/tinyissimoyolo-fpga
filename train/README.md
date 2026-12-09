# Training TinyissimoYOLO for the accelerator

```bash
python -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt
python train/prep_voc.py     # needs data/voc/VOCdevkit/{VOC2007,VOC2012}; writes data/voc_cache
python train/prep_coco.py    # optional: downloads the matching COCO train2017 images; data/coco_cache
python train/train.py float --train voc,coco --balance 0.5 --head sigmoid --epochs 60
python train/train.py qat
python train/train.py export   # -> weights/tinyissimo_voc3.{bin,json}, checked against model.py
```

Runs are resumable (rerun the same command) and checkpoint to `train/runs/` each epoch; `--runs`
picks another directory. About 14 s per epoch on VOC alone and 95 s on VOC + COCO with 4 CPU cores.

## Data

The paper (arXiv:2306.00001) says: Pascal VOC, classes person, chair and car, at most three
objects per image, YOLOv1 loss, one box per cell, 350 float and 300 quantization-aware epochs,
58.5% mAP (person 57.4, chair 30.2, car 65.1). It does not give the split, the resize, the
augmentation or the scoring rule, and no code or weights were published. Our choices:

- Train on VOC2007 + VOC2012 trainval, test on VOC2007 test: 6,609 and 2,146 images after keeping
  images with one to three objects of the three classes.
- Stretch to 88x88; random crop, scale, flip, brightness and contrast when training.
- Score with the VOC rule: area under the precision/recall curve at 50% overlap, difficult
  objects ignored.
- Optional extra training data from COCO train2017 with the same filter: 37,803 images. Objects
  whose shorter side is under 8% of the image are not trained on.

## Results so far (VOC2007 test, float unless noted)

| Run | mAP | person | chair | car |
|---|---|---|---|---|
| VOC only, YOLOv1 loss, 300 epochs | 31.4% | 44.7 | 3.5 | 46.1 |
| same, after 6 epochs of quantization-aware training | 30.9% | 44.7 | 4.4 | 43.8 |
| VOC + COCO, YOLOv1 loss, 60 epochs | 34.4% | 53.8 | 4.4 | 45.0 |

VOC alone overfits (60% mAP on its own training images). With COCO the training and test scores
agree, so the limit is the fit, not the data. At 30% overlap the VOC + COCO model scores 47%.

`--head sigmoid` replaces the YOLOv1 loss with CIoU on the box and cross-entropy on confidence
and class; the last layer then holds logits with 4 fractional bits instead of 6. `--balance`
draws chair and car images more often. A run with both is in progress.

## Fixed point

Matches `model.py`: pixels are value/256, each layer has a power-of-two activation scale and
weight scale, weights are signed 8-bit, biases 32-bit, one right shift per layer, saturation to
0..255 (the last layer to -128..127). Batch norm is folded before quantization-aware training.
`export` runs the integer golden model on the whole test set and reports how many outputs differ
from the quantized network (0 on the runs so far).
