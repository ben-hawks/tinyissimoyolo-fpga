"""Where a float checkpoint loses mAP on VOC2007 test. usage: python train/error_analysis.py train/runs_R6

Prints the model's mAP, the ceiling of the output format (ground truth passed through the 4x4 grid),
the mAP when one output component is replaced by the truth in cells that hold an object, and recall by
object size (share of the image area) for detections scoring over 0.05. Columns: mAP, person, chair, car.
"""
import sys, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import train as T
from pathlib import Path
run=Path(sys.argv[1]); c=torch.load(run/'float.pt'); T.set_head(c.get('head','linear')); T.set_img(c.get('img',88))
net=T.Net(); net.load_state_dict(c['model']); net.eval()
img,box=T.load('test'); n=len(img)
with torch.no_grad(): out=torch.cat([T.activate(net(T.to_pixels(T.plain(img[i:i+500])))) for i in range(0,n,500)]).view(-1,8,4,4)
t,obj=T.targets(box)
def show(name,o,th=0.5):
    aps,m=T.mean_ap(T.detections(o),box,th); print(f'{name:46s} {m*100:5.1f}  '+' '.join(f'{a*100:5.1f}' for a in aps),flush=True)
print(run,'input',T.IMG)
show('model',out)
show('ceiling: targets decoded (grid, one box/cell)',t)
m=obj[:,None].float()
o=out.clone(); o[:,0:4]=torch.where(obj[:,None].expand(-1,4,-1,-1),t[:,0:4],out[:,0:4]); show('oracle box in object cells',o)
o=out.clone(); o[:,5:]=torch.where(obj[:,None].expand(-1,3,-1,-1),t[:,5:],out[:,5:]); show('oracle class in object cells',o)
o=out.clone(); o[:,4]=obj.float(); show('oracle confidence (1 in object cells, else 0)',o)
o=out.clone(); o[:,4]=torch.where(obj,out[:,4],torch.zeros_like(out[:,4])); show('no confidence in empty cells',o)
o=out.clone(); o[:,4]=torch.where(obj,torch.ones_like(out[:,4]),out[:,4]); show('confidence 1 in object cells, empty kept',o)
# GT stats
cls,ok=box[...,0],(box[...,0]>=0)&(box[...,5]==0)
area=box[...,3]*box[...,4]
dets=T.detections(out)
import numpy as np
for k,name in enumerate(['person','chair','car']):
    for lo,hi,lab in ((0,0.05,'<5%'),(0.05,0.25,'5-25%'),(0.25,2,'>25%')):
        tot=hit=hit3=0
        for i in range(n):
            sel=ok[i]&(cls[i]==k)&(area[i]>=lo)&(area[i]<hi)
            if not sel.any(): continue
            d=[x for x in dets[i] if x[0]==k and x[1]>0.05]
            for b in box[i][sel]:
                g=torch.tensor([b[1]-b[3]/2,b[2]-b[4]/2,b[1]+b[3]/2,b[2]+b[4]/2])
                best=max([float(T.iou(torch.tensor(x[2:]),g)) for x in d],default=0)
                tot+=1; hit+=best>=0.5; hit3+=best>=0.3
        print(f'  {name:6s} area {lab:6s} n={tot:5d} recall@0.5 {hit/max(tot,1)*100:5.1f}  @0.3 {hit3/max(tot,1)*100:5.1f}')
# objects lost to cell collisions
lost=int(ok.sum())-int(obj.sum()); print('non-difficult objects',int(ok.sum()),'object cells',int(obj.sum()),'lost to shared cells',lost)
