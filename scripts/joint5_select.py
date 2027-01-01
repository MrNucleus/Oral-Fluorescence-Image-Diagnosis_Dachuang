"""Select on validation only, then score one locked predictor on matched holdout rows."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from joint5_opt import ORIGINAL, BASE, RECIPES, ROOT, model, frozen_data
from joint5 import Board, SOURCES, CLASSES, balanced_weights, digest, write, js
from train_public5 import logits
from evaluate_public5 import load
from prepare_public5 import image

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def networks(run,weights):
    joint = load(ORIGINAL)[0] if weights[0] or weights[1] else None
    hunan = load(BASE/'seed42')[0] if weights[3] else None
    net = None
    if weights[2]:
        info=read(run/'resnet.json')
        assert digest(run/'resnet50.pt')==info['sha256']
        checkpoint=torch.load(run/'resnet50.pt',weights_only=True,map_location='cpu')
        assert checkpoint['epoch']==info['epoch'] and checkpoint['classes']==CLASSES
        net=model(False)
        net.load_state_dict(checkpoint['state'])
        net.eval()
    return joint,net,hunan

@torch.inference_mode()
def views(nets,x,weights):
    joint,resnet,hunan=nets
    flip=x.flip(2)
    def both(m):
        return (logits(m,x)+logits(m,flip))/2
    raw=logits(joint,x) if weights[0] or weights[1] else None
    return [raw,(raw+logits(joint,flip))/2 if weights[1] else None,
            both(resnet) if weights[2] else None,both(hunan) if weights[3] else None]

def combine(outputs,weights):
    assert np.isclose(sum(weights),1)
    return sum(w*z for w,z in zip(weights,outputs) if w)

def validation(v,rows,weights,name):
    truth=rows.y.to_numpy(copy=True)
    p=v.argmax(1).cpu().numpy()
    h=(rows.dataset=='Hunan').to_numpy()
    ce=(F.cross_entropy(v,torch.as_tensor(truth,device=v.device),reduction='none')*weights).mean()
    return dict(name=name,ce=float(ce.item()),acc=float((p==truth).mean()),f1=float(f1_score(truth,p,average='macro')),
                h_f1=float(f1_score(truth[h],p[h],average='macro')),
                olk=int((h&(truth==1)&(p==1)).sum()),oca=int((h&(truth==4)&(p==4)).sum()))

def select(run,nets,rows,cache):
    cfg=read(run/'config.json')
    assert cfg['recipes']==RECIPES
    x=torch.from_numpy(cache[rows.idx.to_numpy()]).cuda()
    vw=torch.from_numpy(balanced_weights(rows)).cuda()
    outputs=views(nets,x,[1,1,1,1])
    candidates=[]
    audit=rows[['idx','dataset','y']].copy()
    audit['weight']=balanced_weights(rows)
    for name,weights in cfg['recipes'].items():
        v=combine(outputs,weights)
        assert torch.isfinite(v).all()
        r=validation(v,rows,vw,name)
        if not candidates:
            baseline=r
            assert abs(baseline['ce']-read(ORIGINAL/'selected.json')['loss'])<1e-5
        r['eligible']=(r['olk']>=baseline['olk']-1 and r['oca']>=baseline['oca']-1
                       and r['h_f1']>=baseline['h_f1']-.01)
        candidates.append(r)
        audit[[name+'_'+c for c in CLASSES]]=v.softmax(1).cpu().numpy()
        print(js(r),flush=True)
    winner=min((r for r in candidates if r['eligible']),key=lambda r:r['ce'])
    selected=dict(winner=winner['name'],weights=RECIPES[winner['name']],chosen_ce=winner['ce'],
                  candidates=candidates,classes=CLASSES,manifest=cfg['manifest'],
                  digests=[digest(ORIGINAL/'best.pt'),digest(run/'resnet50.pt'),digest(BASE/'seed42/best.pt')])
    audit.to_csv(run/'validation_predictions.csv',index=False)
    pd.DataFrame(candidates).to_csv(run/'candidates.csv',index=False)
    write(run/'selection.json',js(selected))
    return selected

def predict(run,x,nets=None):
    lock=read(run/'selection.json')
    weights=lock['weights']
    assert lock['classes']==CLASSES and weights==RECIPES[lock['winner']]
    for enabled,path,sha in zip([weights[0] or weights[1],weights[2],weights[3]],
            [ORIGINAL/'best.pt',run/'resnet50.pt',BASE/'seed42/best.pt'],lock['digests']):
        if enabled and digest(path)!=sha:
            raise ValueError('Selected weights changed')
    nets=nets or networks(run,weights)
    return combine(views(nets,x,weights),weights).softmax(1).cpu().numpy()

def evaluate(run,board,t,cache):
    nets=networks(run,[1,1,1,1])
    if (run/'selection.json').exists():
        selected=read(run/'selection.json')
    else:
        selected=select(run,nets,t[t.split=='val'],cache)
    print('Selection locked:',selected['winner'],flush=True)
    board.update(phase='evaluate',**selected)
    test=t[t.split=='test'][['idx','block','dataset','label','y']].copy()
    x=torch.from_numpy(cache[test.idx.to_numpy()]).cuda()
    p=predict(run,x,nets)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    test[['p_'+c for c in CLASSES]]=p
    test['pred']=p.argmax(1)
    test['prediction']=np.array(CLASSES)[test.pred]
    test['correct']=test.label==test.prediction
    old=pd.read_csv(ORIGINAL/'test_predictions.csv')
    test=test.merge(old[['idx','dataset','label','prediction']].rename(columns={'prediction':'previous'}),
                    on=['idx','dataset','label'],validate='one_to_one')
    assert len(test)==len(x)
    test.to_csv(run/'test_predictions.csv',index=False)
    results={}
    for source in SOURCES:
        part=test[test.dataset==source]
        cm=confusion_matrix(part.y,part.pred,labels=range(5))
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(run/f'{source}_confusion.csv')
        r=dict(n=len(part),matrix=cm.tolist(),recalls={})
        for c,g in part.groupby('label'):
            r['recalls'][c]=dict(n=len(g),hit=int(g.correct.sum()),old=int((g.previous==c).sum()))
        if source=='Hunan':
            r.update(acc=float(part.correct.mean()),f1=float(f1_score(part.y,part.pred,average='macro')),
                     auc=float(roc_auc_score(part.y,part[['p_'+c for c in CLASSES]],multi_class='ovr')))
        results[source]=r
        print(source,js(r),flush=True)
    write(run/'metrics.json',js(results))
    board.update(phase='done',results=results)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--image',type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    if args.image:
        x=torch.from_numpy(image(args.image.read_bytes())[None]).cuda()
        print(js(dict(zip(CLASSES,predict(run,x)[0].tolist()))))
        return
    if (run/'metrics.json').exists():
        raise SystemExit('Already evaluated. See metrics.json')
    board=Board.__new__(Board)
    board.dir=ROOT/'reports/joint5'/run.name
    board.show=False
    board.state=read(board.dir/'status.json')
    assert board.state['opt'] and (run/'resnet.json').exists()
    board.start=time.monotonic()-board.state['elapsed']
    t,cache=frozen_data()
    try:
        evaluate(run,board,t,cache)
    except BaseException as e:
        board.update(phase='failed',error=type(e).__name__)
        raise

if __name__=='__main__':
    main()
