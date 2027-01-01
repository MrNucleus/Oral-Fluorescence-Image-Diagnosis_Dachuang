"""Long-run comparison against the locked three-model candidate, on public photos only."""
import argparse
import datetime as dt
import math
import os
from pathlib import Path
import sys
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__' and os.name=='nt':
    py=ROOT/'.venv/Scripts/python.exe'
    if py.exists() and Path(sys.executable).resolve()!=py.resolve():
        sys.exit(subprocess.call([str(py),'-u',__file__,*sys.argv[1:]],cwd=ROOT))

import numpy as np
import torch
from torch.nn import functional as F
import pandas as pd
from sklearn.metrics import f1_score
from joint5 import Board,write,js,subset,SOURCES,SPLITS,digest,CLASSES,CACHE_HASH
from joint5_opt import model,configure,augment,BalancedSchedule,SEED,FROZEN,frozen_data
from train_public5 import logits

PLAN=[(20,.001),(40,.0001),(40,.00001)]
PREV=ROOT/'experiments/joint5_opt/20270101_124511_opt'
RUNS=ROOT/'experiments/joint5_long'
PREV_SHA='19778f7542557eed142873225147fdfcf7f6485c46b5284d1bf17ac1243f8fa9'
# Fixed order: old ensemble, new ResNet unflipped, new ResNet flip average.
RECIPES={'Previous':[1,0,0],'Long':[0,1,0],'Long-TTA':[0,0,1],
         'Blend-25':[.75,0,.25],'Blend-50':[.5,0,.5],'Blend-75':[.25,0,.75]}
BATCH=32
GOALS=dict(acc=.90,f1=.85,auc=.92)

def train(run,b,t,cache):
    tr=t[t.split=='train']
    va=t[t.split=='val']
    x,y,_=subset(cache,tr)
    vx,vy,vw=subset(cache,va)
    sampler=BalancedSchedule(tr)
    seen=np.zeros(len(tr),dtype=np.int64)
    m=model(True)
    m.fc[0].p=.5
    optimizer=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf')
    history=b.state['history']
    for stage,(length,top) in enumerate(PLAN,1):
        local,stale=float('inf'),0
        for turn in range(length):
            begin=time.monotonic()
            epoch=len(history)+1
            lr=top*(.1+.9*(1+math.cos(math.pi*turn/(length-1)))/2)
            for g in optimizer.param_groups:
                g['lr']=lr
            configure(m,stage)
            ix=sampler.epoch()
            assert (np.bincount(tr.y.to_numpy()[ix])==320).all()
            np.add.at(seen,ix,1)
            batches=torch.as_tensor(ix,device='cuda').split(BATCH)
            total=correct=0
            for step,ids in enumerate(batches,1):
                target=y[ids]
                optimizer.zero_grad(set_to_none=True)
                inputs=augment(x[ids])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=m(inputs)
                    loss=F.cross_entropy(pred,target,label_smoothing=.1)
                loss.backward()
                optimizer.step()
                total+=loss.detach()*len(ids)
                correct+=(pred.detach().argmax(1)==target).sum()
                if step in (1,25,50):
                    b.update(phase='train',stage=stage,epoch=epoch,step=step,steps=len(batches),lr=lr,
                             current_loss=total.item()/(step*BATCH),memory=round(torch.cuda.memory_allocated()/2**30,2))
            v=logits(m,vx)
            ce=(F.cross_entropy(v,vy,reduction='none')*vw).mean().item()
            if not np.isfinite(ce) or not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            if ce<best:
                best,best_epoch=ce,epoch
                torch.save(dict(state=m.state_dict(),epoch=epoch,val_ce=ce,classes=CLASSES),run/'saving.pt')
                (run/'saving.pt').replace(run/'resnet50.pt')
            if ce<local:
                local,stale=ce,0
            else:
                stale+=1
            p=v.argmax(1).cpu().numpy()
            h=va.dataset.eq('Hunan').to_numpy()
            row=dict(epoch=epoch,stage=stage,lr=lr,train_loss=total.item()/len(ix),train_acc=correct.item()/len(ix),
                     val_ce=ce,val_acc=float((p==va.y).mean()),f1=float(f1_score(va.y,p,average='macro')),
                     hunan_acc=float((p[h]==va.y.to_numpy()[h]).mean()),hunan_f1=float(f1_score(va.y.to_numpy()[h],p[h],average='macro')),
                     best_epoch=best_epoch,seconds=round(time.monotonic()-begin,2),stale=stale)
            history.append(row)
            write(run/'history.csv',pd.DataFrame(history).to_csv(index=False,lineterminator='\n'))
            b.update(history=history,best=best_epoch,stale=stale)
            print(f"{epoch:03d}/100 stage {stage} CE {ce:.4f} F1 {row['f1']:.4f} Hunan {row['hunan_acc']:.2%} best {best_epoch} {row['seconds']}s",flush=True)
            if stage==3 and stale>=10:
                break
    assert seen.min()>0
    write(run/'resnet.json',js(dict(epoch=best_epoch,loss=best,sha256=digest(run/'resnet50.pt'),
                    covered=int((seen>0).sum()),draws=int(seen.sum()),epochs=len(history),stopped_early=len(history)<100)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--train-only',action='store_true')
    args=parser.parse_args()
    name=dt.datetime.now().strftime('%Y%m%d_%H%M%S_long')
    run=RUNS/name
    run.mkdir(parents=True,exist_ok=False)
    board=Board(name,not args.no_browser)
    cfg=dict(plan=PLAN,max_epochs=100,batch=BATCH,patience_stage3=10,manifest=FROZEN,cache=CACHE_HASH,
             previous=PREV_SHA,torch=str(torch.__version__),classes=CLASSES,seed=SEED,dropout=.5,smoothing=.1,
             optimizer='Adam',weight_decay=.0001,schedule='cosine to 10 percent per stage',draws_per_class=320,
             recipes=RECIPES,thresholds=GOALS,selection='weighted validation CE minimum; Hunan validation OLK and OCA hits each at least previous minus one, and Hunan macro F1 at least previous minus .01; first wins ties',
             reference='Project guide 3.3, 4.3, 7.2; public photos: primary Hunan, secondary pooled')
    write(run/'config.json',js(cfg))
    print('Output',run,flush=True)
    try:
        board.update(phase='prepare',opt=True,longrun=True,total=100)
        assert digest(PREV/'joint5_selected.pt')==PREV_SHA
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        t,cache=frozen_data()
        ct=pd.crosstab(t.dataset,t.split).loc[SOURCES,SPLITS]
        board.update(counts=ct.to_dict(orient='index'),gpu=torch.cuda.get_device_name())
        train(run,board,t,cache)
        board.update(phase='evaluate')
        if not args.train_only:
            from joint5_long_eval import evaluate
            evaluate(run,board,t,cache)
    except BaseException as e:
        board.update(phase='failed',error=type(e).__name__)
        raise

if __name__=='__main__':
    main()
