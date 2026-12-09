"""Build the 3-class detection set from Pascal VOC, cached as arrays.

usage: python train/prep_voc.py [--size 112] [--max-objects 3]
Reads data/voc/VOCdevkit (VOC2007 trainval+test, VOC2012 trainval), writes data/voc_cache/{train,test}.npz.

Following the paper where it is specific: classes person, chair, car; at most three objects
per image. Our reading of the parts it leaves open:
- train = VOC2007 trainval + VOC2012 trainval, test = VOC2007 test (the usual "07+12" protocol)
- an image is kept if it has 1..max-objects objects of the three classes, counting difficult ones
- objects marked difficult stay in the arrays with a flag: not trained on, ignored in scoring
- images are stretched to size x size (no letterbox), stored larger than 88 to leave room for crops
Arrays: images uint8 [n, size, size, 3]; boxes float32 [n, max-objects, 6] = class, cx, cy, w, h
(fractions of the image), difficult; class -1 marks an unused slot.
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['person', 'chair', 'car']


def load_split(year, split, size, max_objects):
    base = ROOT / 'data' / 'voc' / 'VOCdevkit' / f'VOC{year}'
    images, boxes, seen = [], [], 0
    for name in (base / 'ImageSets' / 'Main' / f'{split}.txt').read_text().split():
        seen += 1
        root = ET.parse(base / 'Annotations' / f'{name}.xml').getroot()
        W, H = float(root.find('size/width').text), float(root.find('size/height').text)
        objs = []
        for o in root.iter('object'):
            if o.find('name').text not in CLASSES:
                continue
            b = o.find('bndbox')
            x0, y0, x1, y1 = (float(b.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
            objs.append([CLASSES.index(o.find('name').text), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
                         (x1 - x0) / W, (y1 - y0) / H, float(o.find('difficult').text)])
        if not 1 <= len(objs) <= max_objects:
            continue
        arr = np.full((max_objects, 6), -1, np.float32)
        arr[:len(objs)] = objs
        boxes.append(arr)
        images.append(np.asarray(Image.open(base / 'JPEGImages' / f'{name}.jpg').convert('RGB').resize((size, size), Image.BILINEAR)))
    return np.stack(images), np.stack(boxes), seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=112)
    ap.add_argument('--max-objects', type=int, default=3)
    a = ap.parse_args()
    out = ROOT / 'data' / 'voc_cache'
    out.mkdir(parents=True, exist_ok=True)
    for name, parts in (('train', [(2007, 'trainval'), (2012, 'trainval')]), ('test', [(2007, 'test')])):
        loaded = [load_split(y, s, a.size, a.max_objects) for y, s in parts]
        images, boxes = np.concatenate([l[0] for l in loaded]), np.concatenate([l[1] for l in loaded])
        np.savez(out / f'{name}.npz', images=images, boxes=boxes)
        cls = boxes[..., 0]
        counts = {c: int(np.sum((cls == i) & (boxes[..., 5] == 0))) for i, c in enumerate(CLASSES)}
        print(f'{name}: {len(images)} of {sum(l[2] for l in loaded)} images kept, objects (not difficult) {counts}, '
              f'difficult {int(np.sum(boxes[..., 5] == 1))}')


if __name__ == '__main__':
    main()
