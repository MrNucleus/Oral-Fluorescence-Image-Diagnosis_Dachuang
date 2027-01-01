"""Single-seed, validation-selected five-way classifier on the Hunan photographs."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from prepare_public5 import SIZE, CLASSES
from v8_architecture_support import build_classifier, LAST_STAGES

MODEL = 'densenet121'
SCHEDULE = [(5,1e-3),(10,1e-4),(15,1e-5)]
PATIENCE, BATCH = 5, 24

def model(pretrained):
    m = build_classifier(MODEL,pretrained)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features,len(CLASSES))
    return m.to(device='cuda', memory_format=torch.channels_last)

def configure(m,stage):
    m.eval().requires_grad_(False)
    if stage==3:
        m.train().requires_grad_(True)
    else:
        m.classifier.train().requires_grad_(True)
        if stage==2:
            for name in LAST_STAGES[MODEL]:
                m.get_submodule(name).train().requires_grad_(True)

def normalize(images,augment=False):
    x = images.permute(0,3,1,2).float()/255
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    if augment:
        r = torch.rand((3,len(x)),device=x.device)
        a = (2*r[0]-1)*np.deg2rad(10)*(r[1]<.5)
        c,s = a.cos(),a.sin()
        sign = (r[2]<.5).float()*2-1
        z = torch.zeros_like(a)
        theta = torch.stack([sign*c,-s,z,sign*s,c,z],1).reshape(-1,2,3)
        grid = F.affine_grid(theta,x.size(),align_corners=False)
        x = F.grid_sample(x,grid,align_corners=False)
    return x.contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def logits(m, images):
    m.eval()
    return torch.cat([m(normalize(x)).float() for x in images.split(BATCH)])

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def train(out,seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    table = pd.read_csv(out/'manifest.csv')
    assert table[table.split!='overlap_excluded'].groupby('group').split.nunique().max()==1
    assert table.sha256.is_unique and (table.label==table.y.map(dict(enumerate(CLASSES)))).all()
    cache = np.load(out/'photos.npy',mmap_mode='r')
    def subset(split):
        rows = table[table.split==split]
        assert set(rows.dataset)=={'Hunan'} and set(rows.label)==set(CLASSES)
        return torch.from_numpy(cache[rows.idx.values]).cuda(), torch.tensor(rows.y.values,dtype=torch.long,device='cuda')
    tx,ty = subset('train')
    vx,vy = subset('val')
    weights = len(ty)/(len(CLASSES)*ty.bincount().float())
    m = model(True)
    opt = torch.optim.Adam(m.parameters(),lr=SCHEDULE[0][1],weight_decay=1e-4)
    run = out/f'seed{seed}'
    run.mkdir(exist_ok=False)
    cfg = dict(model=MODEL,seed=seed,classes=CLASSES,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               size=SIZE,schedule=SCHEDULE,batch=BATCH,patience_stage3=PATIENCE,weight=weights.tolist(),
               criterion='weighted CE, smoothing 0.1',selection='minimum ordinary validation CE',
               precision='BF16 autocast train, FP32 evaluation',manifest=digest(out/'manifest.csv'))
    (run/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(cfg,flush=True)
    history = []
    best,best_epoch = np.inf,0
    for stage,(epochs,lr) in enumerate(SCHEDULE,1):
        for group in opt.param_groups:
            group['lr'] = lr
        local_best,stale = np.inf,0
        for _ in range(epochs):
            begin = time.perf_counter()
            epoch = len(history)+1
            configure(m,stage)
            correct = total = 0
            for idx in torch.randperm(len(tx),device='cuda').split(BATCH):
                x,y = normalize(tx[idx],True),ty[idx]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = m(x)
                    loss = F.cross_entropy(pred,y,weight=weights,label_smoothing=.1)
                loss.backward()
                opt.step()
                correct += (pred.detach().argmax(1)==y).sum()
                total += loss.detach()*len(y)
            v = logits(m,vx)
            ce = F.cross_entropy(v,vy).item()
            if not np.isfinite(ce) or not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            acc = (v.argmax(1)==vy).float().mean().item()
            f1 = f1_score(vy.cpu().numpy(),v.argmax(1).cpu().numpy(),average='macro')
            if ce < best:
                best,best_epoch = ce,epoch
                tmp = run/'saving.pt'
                torch.save(dict(state=m.state_dict(),epoch=epoch,config=cfg,val_ce=ce),tmp)
                tmp.replace(run/'best.pt')
            if ce < local_best:
                local_best,stale = ce,0
            else:
                stale += 1
            seconds = round(time.perf_counter()-begin,2)
            history.append(dict(epoch=epoch,stage=stage,lr=lr,train_loss=total.item()/len(ty),train_acc=correct.item()/len(ty),
                                val_ce=ce,val_acc=acc,val_macro_f1=f1,best_epoch=best_epoch,seconds=seconds))
            pd.DataFrame(history).to_csv(run/'history.csv',index=False)
            print(f'{epoch:2d} stage={stage} val_ce={ce:.4f} val_acc={acc:.4f} F1={f1:.4f} best={best_epoch} {seconds}s',flush=True)
            if stage==3 and stale>=PATIENCE:
                break
    (run/'selected.json').write_text(json.dumps(dict(epoch=best_epoch,loss=best,sha256=digest(run/'best.pt')),indent=2))
    print('Training complete',flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    train(a.out,a.seed)
