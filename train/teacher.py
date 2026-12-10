"""Teacher for distillation (run R10): an ImageNet-pretrained ResNet-18 with the accelerator's output.

usage: python train/teacher.py --runs train/runs_T1 [--epochs 8] [--restart]

The teacher is not for the FPGA. It takes the same 88x88 input as the student (as 8-bit pixels),
upsamples it to 128x128, normalizes it the ImageNet way, runs ResNet-18 to its last stage
(512 x 4 x 4) and maps that to the same 8 x 4 x 4 output as the student: x, y, sqrt(w), sqrt(h),
confidence, three classes, as logits (the 'sigmoid' head). So the loss, decoding and scoring are
train.py's, and its outputs can be used directly as soft targets for the student.

Data, augmentation, class balancing, the 600-image validation hold-out and the test set are
train.py's. The checkpoint with the best validation mAP is kept as teacher.pt.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import train as T


class Teacher(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.head = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(),
                                  nn.Conv2d(256, 5 + T.NC, 1))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        y = self.head(self.trunk((x - self.mean) / self.std))          # [n, 8, 4, 4]
        assert y.shape[-2:] == (T.S, T.S)
        return y.flatten(1)          # same [n, 128] layout as the student's last layer


def load_teacher(path):
    net = Teacher(pretrained=False)
    net.load_state_dict(torch.load(path)['model'])
    net.eval()
    return net


def main(a):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    runs = Path(a.runs).resolve(); runs.mkdir(parents=True, exist_ok=True)
    T.set_net('tinyissimo_deep3')          # only sets the 88x88 input and checks the output format
    T.set_head('sigmoid')
    tr_img, tr_box = T.load('train', ['voc', 'coco'])
    te_img, te_box = T.load('test')
    n_voc = len(T.load('train', ['voc'])[0])
    held = torch.randperm(n_voc, generator=torch.Generator().manual_seed(1234))[:600]   # as train.py
    keep = torch.ones(len(tr_img), dtype=torch.bool); keep[held] = False
    va_img, va_box, tr_img, tr_box = tr_img[held], tr_box[held], tr_img[keep], tr_box[keep]
    cls, ok = tr_box[..., 0], (tr_box[..., 0] >= 0) & (tr_box[..., 5] == 0)
    n = torch.stack([((cls == c) & ok).sum() for c in range(T.NC)]).float()
    w = (n.max() / n) ** 0.5
    weight = torch.stack([((cls == c) & ok).any(1).float() * w[c] for c in range(T.NC)]).amax(0).clamp(min=1)
    net = Teacher()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=5e-4)
    steps = math.ceil(len(tr_img) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.05)
    ckpt, log, start, best = runs / 'teacher_last.pt', [], 0, -1.0
    if ckpt.exists() and not a.restart:
        c = torch.load(ckpt)
        net.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
        gen.set_state(c['gen']); log, start, best = c['log'], c['epoch'], c['best']
        print(f'resuming at epoch {start}', flush=True)
    print(f'teacher resnet18, {len(tr_img)} training images, {len(va_img)} validation', flush=True)
    for epoch in range(start, a.epochs):
        t0 = time.time()
        net.train()
        order = torch.multinomial(weight, len(tr_img), replacement=True, generator=gen)
        total = 0.0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[i:i + a.batch]
            x, b = T.augment(tr_img[idx], tr_box[idx], gen)
            t, obj = T.targets(b)
            loss = T.yolo_loss(net(T.to_pixels(x)), t, obj)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += float(loss)
        aps, m = T.evaluate(net, te_img, te_box, batch=250)
        v_aps, v = T.evaluate(net, va_img, va_box, batch=250)
        entry = {'epoch': epoch + 1, 'loss': round(total / (len(order) // a.batch), 4), 'seconds': round(time.time() - t0, 1),
                 'map': round(m, 4), 'ap': [round(x, 4) for x in aps], 'val_map': round(v, 4), 'val_ap': [round(x, 4) for x in v_aps]}
        if v > best:
            best = v
            torch.save({'model': net.state_dict(), 'map': m, 'val_map': v, 'epoch': epoch + 1}, runs / 'teacher.pt')
        log.append(entry)
        print(json.dumps(entry), flush=True)
        torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'gen': gen.get_state(),
                    'log': log, 'epoch': epoch + 1, 'best': best}, ckpt)
        (runs / 'teacher_log.json').write_text(json.dumps(log, indent=1))
    c = torch.load(runs / 'teacher.pt')
    print(f"best validation mAP {best:.4f} at epoch {c['epoch']}; test mAP of that checkpoint {c['map']:.4f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--restart', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(4)
    main(a)
