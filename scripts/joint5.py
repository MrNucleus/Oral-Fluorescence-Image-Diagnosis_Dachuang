"""PyCharm entry point for three-source training and local visualization."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
# Projects that still point at the historical ncss SDK should use the CUDA environment.
if __name__=='__main__' and os.name=='nt':
    py = ROOT/'.venv/Scripts/python.exe'
    if py.exists() and Path(sys.executable).resolve()!=py.resolve():
        sys.exit(subprocess.call([str(py),'-u',__file__,*sys.argv[1:]],cwd=ROOT))

import hashlib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score,confusion_matrix,roc_auc_score
from joint5_data import BASE,DEFAULT_DATA,SOURCES,SPLITS,prepare
from train_public5 import BATCH,SCHEDULE,PATIENCE,CLASSES,model,normalize,configure,logits,digest

RUNS = ROOT/'experiments/joint5'
REPORTS = ROOT/'reports/joint5'
CACHE_HASH = '6539efdae659c8822b3495ff62e21bdec4a43f411ac95f402bb3d8c93808eeac'

def write(path,content):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(content,encoding='utf-8')
    for attempt in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==5:
                raise
            time.sleep(.1)

def js(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False)

class Board:
    def __init__(self,name,show):
        self.dir = REPORTS/name
        self.dir.mkdir(parents=True,exist_ok=False)
        self.show = show
        self.state = dict(name=name,history=[],total=sum(n for n,_ in SCHEDULE),classes=CLASSES)
        self.start = time.monotonic()
        print('训练看板', (self.dir/'index.html').as_uri(),flush=True)

    def update(self,**fields):
        self.state.update(fields,elapsed=round(time.monotonic()-self.start,1),updated=time.time())
        raw = js(self.state)
        write(self.dir/'status.json',raw)
        template = ROOT/'scripts/joint5.html'
        if template.exists():
            html = self.dir/'index.html'
            write(html,template.read_text(encoding='utf8').replace('/*SNAPSHOT*/{}',raw.replace('<',r'\u003c')))
            if fields.get('phase')=='prepare':
                link = html.relative_to(ROOT).as_posix()
                write(ROOT/'联合训练看板.html',f'<!doctype html><meta charset="utf-8"><title>联合训练看板</title><meta http-equiv="refresh" content="0;url={link}"><a href="{link}">打开最近训练看板</a>')
            if self.show:
                self.show = False
                webbrowser.open(html.as_uri())

def balanced_weights(rows):
    # Equal total mass per class, then per available source for that class.
    counts = rows.groupby(['y','dataset']).idx.transform('size')
    sources = rows.groupby('y').dataset.transform('nunique')
    return (len(rows)/(5*counts*sources)).to_numpy(dtype='float32')

def subset(cache,rows):
    return (torch.from_numpy(cache[rows.idx.to_numpy()]).cuda(),
            torch.tensor(rows.y.to_numpy(),dtype=torch.long,device='cuda'),
            torch.from_numpy(balanced_weights(rows)).cuda())

def train(run,board,df,cache):
    a,b = [df[df.split==s] for s in ['train','val']]
    tx,ty,tw = subset(cache,a)
    vx,vy,vw = subset(cache,b)
    m = model(True)
    opt = torch.optim.Adam(m.parameters(),lr=SCHEDULE[0][1],weight_decay=1e-4)
    cfg = dict(classes=CLASSES,model='densenet121',seed=42,init='ImageNet V1',batch=BATCH,size=256,
               schedule=SCHEDULE,patience=PATIENCE,weight='equal class, equal source within class',
               selection='minimum class/source balanced validation CE',smoothing=.1,
               manifest=digest(run/'manifest.csv'),cache=CACHE_HASH,torch=str(torch.__version__))
    write(run/'config.json',js(cfg))
    history = board.state['history']
    best,best_epoch = np.inf,0
    steps = (len(a)+BATCH-1)//BATCH
    for stage,(epochs,lr) in enumerate(SCHEDULE,1):
        for g in opt.param_groups:
            g['lr'] = lr
        local,stale = np.inf,0
        for _ in range(epochs):
            epoch = len(history)+1
            configure(m,stage)
            begin = time.monotonic()
            total = correct = 0
            for i,ix in enumerate(torch.randperm(len(ty),device='cuda').split(BATCH),1):
                x,y = normalize(tx[ix],True),ty[ix]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    p = m(x)
                    loss = (F.cross_entropy(p,y,reduction='none',label_smoothing=.1)*tw[ix]).mean()
                loss.backward()
                opt.step()
                total += loss.detach()*len(ix)
                correct += (p.detach().argmax(1)==y).sum()
                if i==1 or i%25==0 or i==steps:
                    board.update(phase='train',epoch=epoch,stage=stage,step=i,steps=steps,lr=lr,
                                 current_loss=total.item()/min(i*BATCH,len(a)),
                                 memory=round(torch.cuda.memory_allocated()/2**30,2))
            v = logits(m,vx)
            ce = (F.cross_entropy(v,vy,reduction='none')*vw).mean().item()
            if not np.isfinite(ce) or not torch.isfinite(total):
                raise ValueError('nonfinite loss')
            pred = v.argmax(1).cpu().numpy()
            f1 = float(f1_score(b.y,pred,average='macro'))
            if ce<best:
                best,best_epoch = ce,epoch
                temp = run/'best.tmp'
                torch.save(dict(state=m.state_dict(),config=cfg,epoch=epoch,val_ce=ce),temp)
                temp.replace(run/'best.pt')
            if ce<local:
                local,stale = ce,0
            else:
                stale += 1
            row = dict(epoch=epoch,stage=stage,lr=lr,train_loss=total.item()/len(ty),
                       train_acc=correct.item()/len(ty),val_ce=ce,val_acc=float((pred==b.y).mean()),
                       f1=f1,best_epoch=best_epoch,seconds=round(time.monotonic()-begin,2))
            history.append(row)
            write(run/'history.csv',pd.DataFrame(history).to_csv(index=False))
            board.update(best=best_epoch,history=history)
            print(f"阶段 {stage} | {epoch:02}/30 | 训练损失 {row['train_loss']:.4f} | 验证 CE {ce:.4f} | "
                  f"准确率 {row['val_acc']:.2%} | 宏 F1 {f1:.4f} | 最佳 {best_epoch} | {row['seconds']}s",flush=True)
            if stage==3 and stale>=PATIENCE:
                break
    write(run/'selected.json',js(dict(epoch=best_epoch,loss=best,sha256=digest(run/'best.pt'))))

def evaluate(run,board,df,cache):
    from evaluate_public5 import load
    board.update(phase='evaluate')
    m,cfg = load(run)
    assert cfg['manifest']==digest(run/'manifest.csv')
    vx,vy,vw = subset(cache,df[df.split=='val'])
    ce = (F.cross_entropy(logits(m,vx),vy,reduction='none')*vw).mean().item()
    assert abs(ce-min(x['val_ce'] for x in board.state['history']))<1e-5
    t = df[df.split=='test'][['idx','dataset','label','y','block']].copy()
    x,_,_ = subset(cache,t)
    p = logits(m,x).softmax(1).cpu().numpy()
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    t['pred'] = p.argmax(1)
    t['prediction'] = np.array(CLASSES)[t.pred]
    t['correct'] = t.pred==t.y
    t[['p_'+c for c in CLASSES]] = p
    old = pd.concat([pd.read_csv(BASE/'seed42'/f'{s}_predictions.csv') for s in ('test','OralTriD','SMART-OM')])
    t = t.merge(old[['idx','label','prediction']].rename(columns={'prediction':'baseline'}),on=['idx','label'],validate='one_to_one')
    assert len(t)==len(x)
    t.to_csv(run/'test_predictions.csv',index=False)
    results = {}
    for source in SOURCES:
        part = t[t.dataset==source]
        cm = confusion_matrix(part.y,part.pred,labels=range(5))
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(run/f'{source}_confusion.csv')
        r = dict(n=len(part),matrix=cm.tolist(),recalls={})
        for label,sub in part.groupby('label'):
            r['recalls'][label]=dict(n=len(sub),hit=int(sub.correct.sum()),old=int((sub.label==sub.baseline).sum()))
        if source=='Hunan':
            r.update(acc=float(part.correct.mean()),f1=float(f1_score(part.label,part.prediction,average='macro')),
                     auc=float(roc_auc_score(part.y,part[['p_'+c for c in CLASSES]],multi_class='ovr')))
        results[source] = r
        print(source,js(r),flush=True)
    write(run/'metrics.json',js(results))
    board.update(phase='done',results=results)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--view',action='store_true')
    args=parser.parse_args()
    if args.view:
        paths=sorted(REPORTS.glob('*/index.html'))
        if not paths:
            raise SystemExit('请先运行三源联合训练。')
        print(paths[-1].as_uri())
        webbrowser.open(paths[-1].as_uri())
        return
    name = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    run = RUNS/name
    run.mkdir(parents=True,exist_ok=False)
    board=Board(name,not args.no_browser)
    try:
        board.update(phase='prepare')
        torch.manual_seed(42)
        np.random.seed(42)
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        df = prepare(args.data)
        df.to_csv(run/'manifest.csv',index=False)
        with (BASE/'photos.npy').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==CACHE_HASH
        cache = np.load(BASE/'photos.npy',mmap_mode='r')
        assert cache.shape==(len(df),256,256,3)
        ct = pd.crosstab(df.dataset,df.split).loc[SOURCES,SPLITS]
        print(ct,flush=True)
        board.update(counts=ct.to_dict(orient='index'),gpu=torch.cuda.get_device_name())
        train(run,board,df,cache)
        evaluate(run,board,df,cache)
        print('训练与复核完成',run,flush=True)
    except BaseException as e:
        board.update(phase='failed',error=type(e).__name__)
        raise

if __name__=='__main__':
    main()
