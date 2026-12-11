"""Train the reconstructed TinyissimoYOLO (PLAN.md) on the 3-class VOC subset.

usage: python train/train.py float [--epochs 150]
       python train/train.py qat   [--epochs 60]     (needs the float run)
       python train/train.py export                  (needs the qat run)
Runs are resumable: each epoch is checkpointed in train/runs/.

Output, as the hardware stores it: 8 channels x 4 x 4 = x, y (offset in the cell), sqrt(w), sqrt(h)
(of the image), confidence, three class scores. Loss is YOLOv1 with one box per cell.
Fixed-point scheme (matches model.py): pixels are value/256; each layer has a power-of-two
activation scale and weight scale, so the hardware needs only one shift per layer.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(__file__).resolve().parent / 'runs'
sys.path.insert(0, str(ROOT))
import model as hw  # noqa: E402

S, NC, IMG = 4, 3, 88
NET, SPEC = 'tinyissimo', None
HEAD = 'linear'         # 'linear': YOLOv1 outputs and squared-error loss. 'sigmoid': logits, CIoU + cross-entropy
OUT_FRAC = 6            # last layer: signed 8-bit with 6 fractional bits, range -2..2 (4 bits, -8..8, for logits)


def set_net(name):
    """The network to train: a key of model.py's NETS. model.ACCEL_NET is the accelerator's
    network; without --net, 88x88 trains 'tinyissimo' (the paper reconstruction, as in R1 to R6)."""
    global NET, SPEC, IMG
    NET, SPEC = name, hw.NETS[name]
    IMG = SPEC['inp'][1]
    assert SPEC['inp'] == (3, IMG, IMG), 'square RGB input expected'
    assert [l['kind'] for l in SPEC['layers']][-2:] == ['fc', 'fc'], 'two dense layers at the end expected'
    assert SPEC['layers'][-1]['cout'] == (5 + NC) * S * S


def ckpt_net(c):
    """Network name stored in a checkpoint; older checkpoints only stored the input size."""
    return c.get('net') or {88: 'tinyissimo', 112: 'tinyissimo112'}[c.get('img', 88)]


def net_name():
    return NET


def set_head(head):
    global HEAD, OUT_FRAC
    HEAD, OUT_FRAC = head, {'linear': 6, 'sigmoid': 4}[head]


def activate(out):
    """Raw network outputs -> [n, 8, S, S] of x, y (in the cell), sqrt(w), sqrt(h), confidence, classes."""
    out = out.view(-1, 5 + NC, S, S)
    return torch.sigmoid(out) if HEAD == 'sigmoid' else out


# ---------------------------------------------------------------- data
def load(name, sets=('voc',)):
    d = [np.load(ROOT / 'data' / f'{s}_cache' / f'{name}.npz') for s in sets]
    return (torch.from_numpy(np.concatenate([x['images'] for x in d])),
            torch.from_numpy(np.concatenate([x['boxes'] for x in d])))


def augment(images, boxes, gen):
    """Random crop/scale, flip, brightness/contrast. images uint8 [n,s,s,3] -> float [n,3,88,88] in 0..1."""
    n = len(images)
    x = images.permute(0, 3, 1, 2).float() / 255
    scale = torch.empty(n).uniform_(0.7, 1.0, generator=gen)            # fraction of the image kept
    tx = (torch.rand(n, generator=gen) * 2 - 1) * (1 - scale)
    ty = (torch.rand(n, generator=gen) * 2 - 1) * (1 - scale)
    flip = (torch.rand(n, generator=gen) < 0.5).float() * 2 - 1          # -1 = flipped
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = scale * flip, tx, scale, ty
    x = F.grid_sample(x, F.affine_grid(theta, (n, 3, IMG, IMG), align_corners=False), mode='bilinear',
                      padding_mode='border', align_corners=False)
    gain = torch.empty(n, 1, 1, 1).uniform_(0.7, 1.3, generator=gen)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.1, 0.1, generator=gen)
    tint = torch.empty(n, 3, 1, 1).uniform_(0.9, 1.1, generator=gen)
    x = ((x - 0.5) * gain * tint + 0.5 + bias).clamp(0, 1)

    b = boxes.clone()
    cx = ((b[..., 1] * 2 - 1) - tx[:, None]) / (scale * flip)[:, None] / 2 + 0.5
    cy = ((b[..., 2] * 2 - 1) - ty[:, None]) / scale[:, None] / 2 + 0.5
    w, h = b[..., 3] / scale[:, None], b[..., 4] / scale[:, None]
    x0, x1, y0, y1 = (cx - w / 2).clamp(0, 1), (cx + w / 2).clamp(0, 1), (cy - h / 2).clamp(0, 1), (cy + h / 2).clamp(0, 1)
    keep = ((x1 - x0) * (y1 - y0) > 0.4 * w * h) & (x1 - x0 > 0.04) & (y1 - y0 > 0.04)
    b[..., 1], b[..., 2], b[..., 3], b[..., 4] = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    b[..., 0] = torch.where(keep, b[..., 0], torch.full_like(b[..., 0], -1))
    return x, b


def plain(images):
    x = images.permute(0, 3, 1, 2).float() / 255
    return F.interpolate(x, size=(IMG, IMG), mode='bilinear', antialias=True, align_corners=False)


def to_pixels(x):
    """What the hardware sees: 8-bit pixels, as value/256."""
    return torch.floor(x * 255 + 0.5).clamp(0, 255) / 256


def targets(boxes):
    """[n, 8, S, S] targets and [n, S, S] object mask. Larger objects win a contested cell."""
    n = len(boxes)
    t, obj = torch.zeros(n, 5 + NC, S, S), torch.zeros(n, S, S, dtype=torch.bool)
    order = torch.argsort(boxes[..., 3] * boxes[..., 4], dim=1)          # small first, large overwrites
    for i in range(n):
        for k in order[i]:
            c, cx, cy, w, h, difficult = boxes[i, k].tolist()
            if c < 0 or difficult:
                continue
            gx, gy = min(int(cx * S), S - 1), min(int(cy * S), S - 1)
            t[i, :, gy, gx] = 0
            t[i, 0, gy, gx], t[i, 1, gy, gx] = cx * S - gx, cy * S - gy
            t[i, 2, gy, gx], t[i, 3, gy, gx] = math.sqrt(w), math.sqrt(h)
            t[i, 4, gy, gx] = 1
            t[i, 5 + int(c), gy, gx] = 1
            obj[i, gy, gx] = True
    return t, obj


# ---------------------------------------------------------------- loss and decoding
def decode(out):
    """[n, 8, S, S] -> boxes [n, S, S, 4] as x0, y0, x1, y1 fractions of the image."""
    gy, gx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing='ij')
    cx, cy = (out[:, 0] + gx) / S, (out[:, 1] + gy) / S
    w, h = out[:, 2].clamp(min=0) ** 2, out[:, 3].clamp(min=0) ** 2
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def iou(a, b):
    lt, rb = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / ((a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1) + (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1) - inter + 1e-9)


def sigmoid_loss(out, t, obj):
    """CIoU on the box, cross-entropy on confidence (target: the box's IoU) and on the classes."""
    from torchvision.ops import complete_box_iou_loss
    out = out.view(-1, 5 + NC, S, S)
    m = obj.float()
    pred, tgt = decode(torch.sigmoid(out)), decode(t)
    box = complete_box_iou_loss(pred[obj], tgt[obj], reduction='sum')
    with torch.no_grad():
        conf_target = iou(pred, tgt).clamp(0, 1) * m
    conf = (F.binary_cross_entropy_with_logits(out[:, 4], conf_target, reduction='none') * (m + 0.5 * (1 - m))).sum()
    cls = (F.binary_cross_entropy_with_logits(out[:, 5:], t[:, 5:], reduction='none').sum(1) * m).sum()
    return (5 * box + conf + cls) / len(out)


def yolo_loss(out, t, obj):
    if HEAD == 'sigmoid':
        return sigmoid_loss(out, t, obj)
    out = out.view(-1, 5 + NC, S, S)
    m = obj.float()
    coord = (((out[:, 0:4] - t[:, 0:4]) ** 2).sum(1) * m).sum()
    with torch.no_grad():
        conf_target = iou(decode(out), decode(t))
    conf_obj = (((out[:, 4] - conf_target) ** 2) * m).sum()
    conf_noobj = ((out[:, 4] ** 2) * (1 - m)).sum()
    cls = (((out[:, 5:] - t[:, 5:]) ** 2).sum(1) * m).sum()
    return (5 * coord + conf_obj + 0.5 * conf_noobj + cls) / len(out)


def distill_loss(out, tout):
    """Soft targets from a teacher with the same output (train/teacher.py), 'sigmoid' head only:
    cross-entropy towards the teacher's confidence in every cell, and towards its classes and
    (squared error) its box where the teacher is confident, weighted by that confidence."""
    assert HEAD == 'sigmoid'
    o, tp = out.view(-1, 5 + NC, S, S), torch.sigmoid(tout.view(-1, 5 + NC, S, S))
    w = tp[:, 4]
    conf = F.binary_cross_entropy_with_logits(o[:, 4], tp[:, 4], reduction='sum')
    cls = (F.binary_cross_entropy_with_logits(o[:, 5:], tp[:, 5:], reduction='none').sum(1) * w).sum()
    box = (((torch.sigmoid(o[:, :4]) - tp[:, :4]) ** 2).sum(1) * w).sum()
    return (5 * box + conf + cls) / len(o)


def detections(out, conf_thresh=0.01, nms_iou=0.5):
    """Per image: list of (class, score, x0, y0, x1, y1), after per-class non-maximum suppression."""
    out = out.view(-1, 5 + NC, S, S)
    boxes = decode(out).reshape(len(out), -1, 4)
    scores = (out[:, 4:5].clamp(0, 1) * out[:, 5:].clamp(0, 1)).reshape(len(out), NC, -1)
    result = []
    for i in range(len(out)):
        dets = []
        for c in range(NC):
            sc, idx = torch.sort(scores[i, c], descending=True)
            cand, kept = boxes[i][idx][sc > conf_thresh], []
            for k in range(len(cand)):
                if all(iou(cand[k], cand[j]) < nms_iou for j in kept):
                    kept.append(k)
            dets += [(c, float(sc[k]), *cand[k].tolist()) for k in kept]
        result.append(dets)
    return result


def mean_ap(all_dets, boxes, iou_thresh=0.5):
    """VOC-style AP (area under the interpolated precision/recall curve) per class and the mean.

    Difficult objects are neither required nor counted as false positives when matched.
    """
    aps = []
    for c in range(NC):
        gts, npos = {}, 0
        for i, bx in enumerate(boxes):
            sel = bx[bx[:, 0] == c]
            xyxy = torch.stack([sel[:, 1] - sel[:, 3] / 2, sel[:, 2] - sel[:, 4] / 2, sel[:, 1] + sel[:, 3] / 2, sel[:, 2] + sel[:, 4] / 2], 1)
            gts[i] = (xyxy, sel[:, 5] > 0, torch.zeros(len(sel), dtype=torch.bool))
            npos += int((sel[:, 5] == 0).sum())
        dets = sorted(((d[1], i, d[2:]) for i, ds in enumerate(all_dets) for d in ds if d[0] == c), reverse=True)
        tp, fp = [], []
        for score, i, box in dets:
            xyxy, difficult, used = gts[i]
            best, bj = 0.0, -1
            if len(xyxy):
                ious = iou(torch.tensor(box)[None], xyxy)
                best, bj = float(ious.max()), int(ious.argmax())
            if best >= iou_thresh and difficult[bj]:
                continue
            if best >= iou_thresh and not used[bj]:
                used[bj] = True; tp.append(1); fp.append(0)
            else:
                tp.append(0); fp.append(1)
        tp, fp = np.cumsum(tp), np.cumsum(fp)
        rec = np.concatenate([[0], tp / max(npos, 1), [1]])
        prec = np.concatenate([[0], tp / np.maximum(tp + fp, 1e-9), [0]])
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        aps.append(float(np.sum((rec[1:] - rec[:-1]) * prec[1:])))
    return aps, float(np.mean(aps))


# ---------------------------------------------------------------- model
class Net(nn.Module):
    """The layers of model.py's network NET: conv3x3 -> BN -> ReLU [-> 2x2 maxpool] per conv layer,
    then dense -> BN -> ReLU and a dense output layer. BN is folded for QAT. Parameter names
    (convs.N, bns.N, fc1, bn_fc, fc2) are the same for every network."""

    def __init__(self):
        super().__init__()
        self.shapes = hw.shapes(SPEC)
        convs = [s for s in self.shapes if s['k'] == 3]
        self.convs = nn.ModuleList(nn.Conv2d(s['cin'], s['cout'], 3, padding=1) for s in convs)
        self.bns = nn.ModuleList(nn.BatchNorm2d(s['cout']) for s in convs)
        f1, f2 = self.shapes[-2:]
        self.fc1, self.bn_fc = nn.Linear(f1['cin'], f1['cout']), nn.BatchNorm1d(f1['cout'])
        self.fc2 = nn.Linear(f2['cin'], f2['cout'])
        self.folded = False
        self.q = None            # quantization settings once calibrated: dict of lists

    def layers(self):
        return list(self.convs) + [self.fc1, self.fc2]

    def fold(self):
        for conv, bn in list(zip(self.convs, self.bns)) + [(self.fc1, self.bn_fc)]:
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.data *= g.view(-1, *([1] * (conv.weight.dim() - 1)))
            conv.bias.data = (conv.bias.data - bn.running_mean) * g + bn.bias
        self.folded = True

    def wq(self, k):
        """Layer k's weights and bias as the hardware will hold them (straight-through rounding)."""
        layer, fw, fin = self.layers()[k], self.q['fw'][k], self.q['fa'][k]
        w = layer.weight
        wq = torch.clamp(torch.round(w * 2.0 ** fw), -127, 127) * 2.0 ** -fw
        bq = torch.round(layer.bias * 2.0 ** (fin + fw)) * 2.0 ** -(fin + fw)
        return w + (wq - w).detach(), layer.bias + (bq - layer.bias).detach()

    def act(self, x, k):
        """Truncate and saturate to the layer's 8-bit output; the last layer is signed."""
        if self.q is None:
            return x if k == self.last else F.relu(x)
        f = self.q['fa'][k + 1]
        lo, hi = (-128, 127) if k == self.last else (0, 255)
        q = torch.clamp(torch.floor(x * 2.0 ** f), lo, hi) * 2.0 ** -f
        soft = x if k == self.last else F.relu(x)
        return soft + (q - soft).detach()

    @property
    def last(self):
        return len(self.shapes) - 1

    def forward(self, x, collect=None):
        nconv = len(self.convs)
        for k, layer in enumerate(self.layers()):
            if k == nconv:
                x = x.flatten(1)       # [c][y][x] order, as the hardware's feature-map RAM
            w, b = (layer.weight, layer.bias) if self.q is None else self.wq(k)
            x = F.conv2d(x, w, b, padding=1) if k < nconv else F.linear(x, w, b)
            if not self.folded and k < self.last:
                x = (list(self.bns) + [self.bn_fc])[k](x)
            if collect is not None:
                collect.append(x.detach())
            x = self.act(x, k)
            if self.shapes[k]['pool']:
                x = F.max_pool2d(x, 2)
        return x

    def calibrate(self, x):
        """Choose power-of-two scales: weights from their largest magnitude, activations from the
        99.99th percentile of each layer's pre-activation on calibration data."""
        fa, fw, pre = [8], [], []
        self.q = None
        with torch.no_grad():
            self.forward(x, collect=pre)
        for k, layer in enumerate(self.layers()):
            fw.append(int(math.floor(math.log2(127 / float(layer.weight.abs().max())))))
            if k == self.last:
                fa.append(OUT_FRAC)
            else:
                peak = float(torch.quantile(pre[k].flatten()[:2_000_000].clamp(min=0), 0.9999))
                fa.append(int(math.floor(math.log2(255 / max(peak, 1e-6)))))
            fa[-1] = min(fa[-1], fa[k] + fw[k])            # the hardware shift cannot be negative
        self.q = {'fa': fa, 'fw': fw}

    def integer_params(self):
        """(W, b, shift) per layer in model.py's format."""
        out = []
        for k, layer in enumerate(self.layers()):
            fw, fin, fout = self.q['fw'][k], self.q['fa'][k], self.q['fa'][k + 1]
            W = torch.clamp(torch.round(layer.weight.detach().double() * 2.0 ** fw), -127, 127).numpy().astype(np.int64)
            b = torch.round(layer.bias.detach().double() * 2.0 ** (fin + fw)).numpy().astype(np.int64)
            if W.ndim == 2:
                W = W[:, :, None, None]
            out.append((W, b, fin + fw - fout))
        return out


# ---------------------------------------------------------------- runs
def evaluate(net, images, boxes, batch=500):
    net.eval()
    dets = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            dets += detections(activate(net(to_pixels(plain(images[i:i + batch])))))
    return mean_ap(dets, boxes)


def run(a, phase):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    RUNS.mkdir(parents=True, exist_ok=True)
    tr_img, tr_box = load('train', a.train.split(','))
    print(f'{len(tr_img)} training images from {a.train}', flush=True)
    te_img, te_box = load('test')
    # Hold out VOC training images for choosing the checkpoint, so the test set is only reported.
    # The first set listed in --train must be voc; the split is fixed (seed 1234), not the run's seed.
    n_voc = len(load('train', a.train.split(',')[:1])[0])
    held = torch.randperm(n_voc, generator=torch.Generator().manual_seed(1234))[:a.val]
    keep = torch.ones(len(tr_img), dtype=torch.bool); keep[held] = False
    va_img, va_box, tr_img, tr_box = tr_img[held], tr_box[held], tr_img[keep], tr_box[keep]
    print(f'{len(va_img)} validation images held out, {len(tr_img)} left for training', flush=True)
    if phase == 'qat':
        c = torch.load(RUNS / 'float.pt')
        set_net(ckpt_net(c))
        set_head(c.get('head', 'linear'))
        net = Net()
        net.load_state_dict(c['model'])
        net.eval()
        net.fold()
        net.calibrate(to_pixels(plain(tr_img[:1000])))
        print('scales', net.q, flush=True)
        params = [p for l in net.layers() for p in l.parameters()]
        opt = torch.optim.Adam(params, lr=a.lr or 2e-4)
    else:
        set_net(a.net or {88: 'tinyissimo', 112: 'tinyissimo112'}[a.img])
        set_head(a.head)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr or 2e-3, weight_decay=5e-4)
    print('network', NET, 'head', HEAD, 'input', IMG, flush=True)
    if phase == 'float' and a.init:
        net.load_state_dict(torch.load(a.init)['model'])
        print(f'starting from {a.init}', flush=True)
    teacher = None
    if a.teacher:                           # distillation: add a.kd * distill_loss against the teacher's outputs
        from teacher import load_teacher
        teacher = load_teacher(a.teacher)
        print(f'distilling from {a.teacher}, weight {a.kd}', flush=True)
    weight = None
    if a.balance:                           # draw images with rare classes more often
        cls, ok = tr_box[..., 0], (tr_box[..., 0] >= 0) & (tr_box[..., 5] == 0)
        n = torch.stack([((cls == c) & ok).sum() for c in range(NC)]).float()
        w = (n.max() / n) ** a.balance
        weight = torch.stack([((cls == c) & ok).any(1).float() * w[c] for c in range(NC)]).amax(0).clamp(min=1)
        print('class sampling weights', [round(float(v), 2) for v in w], flush=True)
    steps = math.ceil(len(tr_img) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]['lr'], total_steps=a.epochs * steps,
                                                pct_start=0.05 if phase == 'float' else 0.02)
    ckpt, log, start, best = RUNS / f'{phase}_last.pt', [], 0, -1.0
    if ckpt.exists() and not a.restart:
        c = torch.load(ckpt)
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
        gen.set_state(c['gen']); log, start, best = c['log'], c['epoch'], c['best']
        print(f'resuming at epoch {start}', flush=True)
    for epoch in range(start, a.epochs):
        t0 = time.time()
        net.train(phase == 'float')        # QAT keeps eval mode: batch norm is already folded
        order = (torch.multinomial(weight, len(tr_img), replacement=True, generator=gen) if weight is not None
                 else torch.randperm(len(tr_img), generator=gen))
        total = 0.0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            x, b = augment(tr_img[idx], tr_box[idx], gen)
            t, obj = targets(b)
            px = to_pixels(x)
            out = net(px)
            loss = yolo_loss(out, t, obj)
            if teacher is not None:
                with torch.no_grad():
                    tout = teacher(px)
                loss = loss + a.kd * distill_loss(out, tout)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += float(loss)
        entry = {'epoch': epoch + 1, 'loss': round(total / (len(order) // a.batch), 4), 'seconds': round(time.time() - t0, 1)}
        if (epoch + 1) % a.eval_every == 0 or epoch + 1 == a.epochs:
            aps, m = evaluate(net, te_img, te_box)
            v_aps, v = evaluate(net, va_img, va_box) if len(va_img) else (aps, m)
            entry.update(map=round(m, 4), ap=[round(x, 4) for x in aps], val_map=round(v, 4), val_ap=[round(x, 4) for x in v_aps])
            # chosen on validation; 'map' is the test score of that checkpoint. With no validation set
            # (--val 0) keep the latest evaluated epoch, which ends as the final one, so the test set
            # never picks the checkpoint.
            if v > best or not len(va_img):
                best = v
                torch.save({'model': net.state_dict(), 'q': net.q, 'map': m, 'val_map': v, 'epoch': epoch + 1,
                            'train': a.train, 'train_images': len(tr_img), 'head': HEAD, 'img': IMG, 'net': NET,
                            'teacher': a.teacher, 'kd': a.kd if a.teacher else 0}, RUNS / f'{phase}.pt')
        log.append(entry)
        print(json.dumps(entry), flush=True)
        torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'gen': gen.get_state(),
                    'log': log, 'epoch': epoch + 1, 'best': best}, ckpt)
        (RUNS / f'{phase}_log.json').write_text(json.dumps(log, indent=1))
    c = torch.load(RUNS / f'{phase}.pt')
    if len(va_img):
        print(f"best validation mAP {best:.4f} at epoch {c['epoch']}; test mAP of that checkpoint {c['map']:.4f}")
    else:
        print(f"no validation set: kept the final epoch {c['epoch']}, test mAP {c['map']:.4f}")


def export(a):
    """Write the trained network in the hardware's format and score the integer golden model."""
    c = torch.load(RUNS / 'qat.pt')
    set_head(c.get('head', 'linear'))
    set_net(ckpt_net(c))
    net = Net(); net.folded = True; net.q = c['q']
    net.load_state_dict(c['model']); net.eval()
    params = net.integer_params()
    te_img, te_box = load('test')
    x = to_pixels(plain(te_img))
    pix = torch.round(x * 256).long().numpy()
    with torch.no_grad():
        net.double()
        ref = torch.cat([net(x[i:i + 200].double()) for i in range(0, len(x), 200)])
    spec = hw.NETS[net_name()]
    gold = np.stack([hw.forward(spec, params, pix[i]).ravel() for i in range(len(pix))])
    gold_t = torch.from_numpy(gold).double() * 2.0 ** -OUT_FRAC
    differing = int((torch.round(ref * 2 ** OUT_FRAC).long().numpy() != gold).sum())
    aps_q, m_q = mean_ap(detections(activate(ref.float())), te_box)
    aps_g, m_g = mean_ap(detections(activate(gold_t.float())), te_box)
    out = ROOT / 'weights'
    out.mkdir(exist_ok=True)
    flash = hw.flash_image(spec, params)
    (out / f'{net_name()}_voc3.bin').write_bytes(flash)
    np.savez_compressed(out / f'{net_name()}_voc3_vectors.npz', image=pix[:8].astype(np.uint8), expect=gold[:8].astype(np.int8))
    fl = torch.load(RUNS / 'float.pt')
    report = {'classes_and_filter': 'person, chair, car; 1-3 objects per image',
              'train_sets': c.get('train', 'voc'), 'train_images': c.get('train_images'),
              'test_set': 'Pascal VOC 2007 test', 'test_images': int(len(te_img)),
              'float_map': round(fl['map'], 4), 'qat_map': round(m_q, 4), 'qat_ap': [round(v, 4) for v in aps_q],
              'golden_map': round(m_g, 4), 'golden_ap': [round(v, 4) for v in aps_g],
              'output_values_differing': differing, 'output_values_total': int(gold.size),
              'network': net_name(), 'input': IMG, 'head': HEAD, 'output_fraction_bits': OUT_FRAC, 'scales': net.q, 'shifts': [p[2] for p in params], 'flash_bytes': len(flash),
              'classes': ['person', 'chair', 'car'], 'paper_map': 0.585}
    (out / f'{net_name()}_voc3.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['float', 'qat', 'export'])
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--eval-every', type=int, default=5)
    ap.add_argument('--train', default='voc', help='training sets, comma separated: voc, coco (the test set is always VOC2007 test)')
    ap.add_argument('--init', default=None, help='float phase: start from this checkpoint instead of random weights')
    ap.add_argument('--teacher', default=None, help='distill from this train/teacher.py checkpoint (sigmoid head)')
    ap.add_argument('--kd', type=float, default=1.0, help='weight of the distillation loss')
    ap.add_argument('--balance', type=float, default=0.0,
                    help='oversample images of rare classes: weight = (largest class count / class count) ** BALANCE')
    ap.add_argument('--head', default='linear', choices=['linear', 'sigmoid'],
                    help='float phase: linear = YOLOv1 loss; sigmoid = logit outputs, CIoU box loss, cross-entropy')
    ap.add_argument('--img', type=int, default=88, choices=[88, 112],
                    help='float phase: input side; 112 is the tinyissimo112 study network (later phases read it from the checkpoint)')
    ap.add_argument('--net', default=None, choices=[k for k in hw.NETS if k.startswith('tinyissimo')],
                    help='float phase: network from model.py (overrides --img)')
    ap.add_argument('--runs', default=None, help='directory for checkpoints and logs (default train/runs)')
    ap.add_argument('--val', type=int, default=600, help='VOC training images held out to choose the checkpoint (0: choose on test)')
    ap.add_argument('--restart', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(4)
    if a.runs:
        RUNS = Path(a.runs).resolve()
    if a.phase == 'export':
        export(a)
    else:
        a.epochs = a.epochs or (150 if a.phase == 'float' else 60)
        run(a, a.phase)
