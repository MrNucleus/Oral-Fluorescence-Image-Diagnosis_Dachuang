"""Controlled follow-up on the frozen public-photo split. No test-driven selection."""
import argparse
import datetime as dt
import os
from pathlib import Path
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__=='__main__' and os.name=='nt':
    py = ROOT/'.venv/Scripts/python.exe'
    if py.exists() and Path(sys.executable).resolve()!=py.resolve():
        sys.exit(subprocess.call([str(py),'-u',__file__,*sys.argv[1:]],cwd=ROOT))

import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from joint5 import Board, write, js, subset, BASE, CACHE_HASH, SOURCES, SPLITS
from train_public5 import CLASSES, normalize, logits, digest
from v8_architecture_support import build_classifier

ORIGINAL = ROOT/'experiments/joint5/20270101_121242'
RUNS = ROOT/'experiments/joint5_opt'
PLAN = [(3,.001),(7,.00012),(8,.000018)]
BATCH = 32
# Original joint logits, joint flip average, ResNet flip average, Hunan flip average.
RECIPES = {
    'Joint5': [1,0,0,0],
    'Joint5-TTA': [0,1,0,0],
    'ResNet50-TTA': [0,0,1,0],
    'Joint5+ResNet50': [0,.5,.5,0],
    'Joint5+Hunan': [0,.75,0,.25],
    'Joint5+ResNet50+Hunan': [0,.4,.4,.2],
}
FROZEN = 'e4163947f062effe00ca2732087973e721dcd3fdc10e6046d1413f45a906e3c8'
SEED = 42

def model(pretrained):
    m = build_classifier('resnet50',pretrained)
    m.fc = nn.Sequential(nn.Dropout(.35),nn.Linear(m.fc[1].in_features,len(CLASSES)))
    return m.to(device='cuda',memory_format=torch.channels_last)

def configure(m,stage):
    m.eval().requires_grad_(False)
    for layer in ([m.fc] if stage==1 else [m.layer3,m.layer4,m.fc] if stage==2 else [m]):
        layer.train().requires_grad_(True)

class BalancedSchedule:
    """Consume random permutations without replacement until each stratum is exhausted."""
    def __init__(self,rows):
        self.strata = []
        groups = rows.reset_index(drop=True).groupby(['y','dataset'])
        for (y,source),block in groups:
            n = 320//rows.loc[rows.y==y,'dataset'].nunique()
            self.strata.append((block.index.to_numpy(),n))
        self.remaining = [np.array([],dtype=int) for _ in self.strata]
        self.rng = np.random.default_rng(SEED)

    def epoch(self):
        draws=[]
        for i,(ids,n) in enumerate(self.strata):
            while len(self.remaining[i])<n:
                self.remaining[i]=np.concatenate([self.remaining[i],self.rng.permutation(ids)])
            draws.append(self.remaining[i][:n])
            self.remaining[i]=self.remaining[i][n:]
        return self.rng.permutation(np.concatenate(draws))

def augment(images):
    x=normalize(images)
    r=torch.rand(8,len(x),device=x.device)
    angle=(2*r[0]-1)*np.deg2rad(12)
    scale=1-.14*r[1]
    c,s=angle.cos()*scale,angle.sin()*scale
    sign=(r[2]<.5).float()*2-1
    theta=torch.stack([sign*c,-s,(r[3]-.5)*.1,sign*s,c,(r[4]-.5)*.1],1).view(-1,2,3)
    x=F.grid_sample(x,F.affine_grid(theta,x.size(),align_corners=False),align_corners=False)
    # Mild global exposure and contrast variation. Do not change hue.
    x=x*(.88+.24*r[5])[:,None,None,None]+((r[6]-.5)*.4)[:,None,None,None]
    return x.contiguous(memory_format=torch.channels_last)

def train(run,board,t,cache):
    tr=t[t.split=='train']
    va=t[t.split=='val']
    x,y,_=subset(cache,tr)
    vx,vy,vw=subset(cache,va)
    sampler=BalancedSchedule(tr)
    seen=np.zeros(len(x),dtype=int)
    m=model(True)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
    best=np.inf
    history=board.state['history']
    for stage,(length,lr) in enumerate(PLAN,1):
        for g in opt.param_groups:
            g['lr']=lr
        for _ in range(length):
            configure(m,stage)
            start=time.monotonic()
            epoch=len(history)+1
            ix=sampler.epoch()
            assert np.array_equal(np.bincount(tr.y.to_numpy()[ix]),[320]*5)
            np.add.at(seen,ix,1)
            batches=torch.as_tensor(ix,device='cuda').split(BATCH)
            total=correct=0
            for step,ids in enumerate(batches,1):
                target=y[ids]
                opt.zero_grad(set_to_none=True)
                inputs=augment(x[ids])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=m(inputs)
                    loss=F.cross_entropy(pred,target,label_smoothing=.04)
                loss.backward()
                opt.step()
                total+=loss.detach()*len(ids)
                correct+=(pred.detach().argmax(1)==target).sum()
                if step==1 or step%20==0 or step==len(batches):
                    board.update(phase='train',epoch=epoch,stage=stage,step=step,steps=len(batches),
                                 lr=lr,current_loss=total.item()/(step*BATCH),
                                 memory=round(torch.cuda.memory_allocated()/2**30,2))
            v=logits(m,vx)
            ce=(F.cross_entropy(v,vy,reduction='none')*vw).mean().item()
            if not np.isfinite(ce) or not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            if ce<best:
                best,best_epoch=ce,epoch
                torch.save(dict(state=m.state_dict(),epoch=epoch,val_ce=ce,classes=CLASSES),run/'saving.pt')
                (run/'saving.pt').replace(run/'resnet50.pt')
            p=v.argmax(1).cpu().numpy()
            row=dict(epoch=epoch,stage=stage,lr=lr,train_loss=total.item()/len(ix),train_acc=correct.item()/len(ix),
                     val_ce=ce,val_acc=float((p==va.y).mean()),f1=float(f1_score(va.y,p,average='macro')),
                     best_epoch=best_epoch,seconds=round(time.monotonic()-start,2))
            history.append(row)
            write(run/'history.csv',pd.DataFrame(history).to_csv(index=False,lineterminator='\n'))
            board.update(history=history,best=best_epoch)
            print(f"{epoch:02d}/18 stage {stage} loss {ce:.4f} F1 {row['f1']:.4f} acc {row['val_acc']:.2%} best {best_epoch} {row['seconds']}s",flush=True)
    assert seen.min()>=1
    write(run/'resnet.json',js(dict(epoch=best_epoch,loss=best,sha256=digest(run/'resnet50.pt'),
                                    covered=int((seen>0).sum()),draws=int(seen.sum()))))

def frozen_data():
    assert digest(ORIGINAL/'manifest.csv')==FROZEN
    with (BASE/'photos.npy').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==CACHE_HASH
    t=pd.read_csv(ORIGINAL/'manifest.csv')
    a=t[t.split.isin(SPLITS)]
    assert a.sha256.is_unique and a.groupby('block').split.nunique().max()==1
    assert a.groupby('group').split.nunique().max()==1
    assert list(a.groupby('split').size().reindex(SPLITS))==[2739,558,638]
    return t,np.load(BASE/'photos.npy',mmap_mode='r')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--train-only',action='store_true')
    args=parser.parse_args()
    name=dt.datetime.now().strftime('%Y%m%d_%H%M%S_opt')
    run=RUNS/name
    run.mkdir(parents=True,exist_ok=False)
    board=Board(name,not args.no_browser)
    cfg=dict(seed=SEED,plan=PLAN,draws_per_class=320,batch=BATCH,smoothing=.04,
             optimizer='AdamW',weight_decay=.001,manifest=FROZEN,cache=CACHE_HASH,
             recipes=RECIPES,selection='minimum weighted validation CE among candidates with Hunan validation OLK and OCA hits each at least Joint5 minus one and Hunan macro F1 no more than 0.01 below Joint5; ties favor earlier entry',
             classes=CLASSES,torch=str(torch.__version__))
    write(run/'config.json',js(cfg))
    print('Output',run,flush=True)
    try:
        board.update(phase='prepare',opt=True,total=sum(n for n,_ in PLAN))
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        t,cache=frozen_data()
        ct=pd.crosstab(t.dataset,t.split).loc[SOURCES,SPLITS]
        board.update(counts=ct.to_dict(orient='index'),gpu=torch.cuda.get_device_name())
        train(run,board,t,cache)
        board.update(phase='evaluate')
        if not args.train_only:
            from joint5_select import evaluate
            evaluate(run,board,t,cache)
            from audit_joint5_opt import check
            from joint5_bundle import export
            check(run)
            print('Selected model bundle',export(run),flush=True)
    except BaseException as e:
        board.update(phase='failed',error=type(e).__name__)
        raise

if __name__=='__main__':
    main()
