"""Add the same three classes from COCO train2017 as extra training data.

usage: python train/prep_coco.py [--size 112] [--max-objects 3] [--workers 32]
Downloads the annotation archive to data/coco, then only the images that pass the filter
(one HTTP request each; the JPEGs are not kept). Writes data/coco_cache/train.npz in the
format of prep_voc.py.

Filter, chosen to match the VOC subset: 1..max-objects objects of person/chair/car in the image.
COCO labels much smaller objects than VOC, so an object whose shorter side is under --min-side
of the image, or that is a crowd region, is flagged difficult (not trained on); an image with
no other object is dropped. This set is for training only: accuracy is still measured on VOC2007 test.
"""
import argparse
import io
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['person', 'chair', 'car']
ANN_URL = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
IMG_URL = 'http://images.cocodataset.org/train2017/{:012d}.jpg'


def fetch(args):
    image_id, size = args
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(IMG_URL.format(image_id), timeout=60).read()
            return np.asarray(Image.open(io.BytesIO(data)).convert('RGB').resize((size, size), Image.BILINEAR))
        except Exception as e:                      # noqa: BLE001 - retried, then reported
            err = e
    print(f'failed {image_id}: {err}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=112)
    ap.add_argument('--max-objects', type=int, default=3)
    ap.add_argument('--min-side', type=float, default=0.08)
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    raw, out = ROOT / 'data' / 'coco', ROOT / 'data' / 'coco_cache'
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    ann_file = raw / 'instances_train2017.json'
    if not ann_file.exists():
        zpath = raw / 'annotations_trainval2017.zip'
        urllib.request.urlretrieve(ANN_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            ann_file.write_bytes(z.read('annotations/instances_train2017.json'))
        zpath.unlink()
    coco = json.loads(ann_file.read_text())
    cat = {c['id']: CLASSES.index(c['name']) for c in coco['categories'] if c['name'] in CLASSES}
    dims = {im['id']: (im['width'], im['height']) for im in coco['images']}
    per_image = {}
    for an in coco['annotations']:
        if an['category_id'] in cat:
            per_image.setdefault(an['image_id'], []).append(an)
    keep = {}
    for image_id, anns in per_image.items():
        if len(anns) > a.max_objects:
            continue
        W, H = dims[image_id]
        objs = []
        for an in anns:
            x, y, w, h = an['bbox']
            difficult = bool(an['iscrowd']) or min(w / W, h / H) < a.min_side
            objs.append([cat[an['category_id']], (x + w / 2) / W, (y + h / 2) / H, w / W, h / H, float(difficult)])
        if any(o[5] == 0 for o in objs):
            arr = np.full((a.max_objects, 6), -1, np.float32)
            arr[:len(objs)] = objs
            keep[image_id] = arr
    ids = sorted(keep)
    print(f'{len(ids)} of {len(dims)} images pass the filter; downloading', flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        images = list(pool.map(fetch, [(i, a.size) for i in ids]))
    ok = [k for k, im in enumerate(images) if im is not None]
    images, boxes = np.stack([images[k] for k in ok]), np.stack([keep[ids[k]] for k in ok])
    np.savez(out / 'train.npz', images=images, boxes=boxes, ids=np.array([ids[k] for k in ok]))
    cls = boxes[..., 0]
    counts = {c: int(np.sum((cls == i) & (boxes[..., 5] == 0))) for i, c in enumerate(CLASSES)}
    print(f'train: {len(images)} images, objects (not difficult) {counts}, difficult {int(np.sum(boxes[..., 5] == 1))}')


if __name__ == '__main__':
    main()
