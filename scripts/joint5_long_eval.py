"""Lock on validation before evaluating the public five-class and pooled holdouts."""
import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, cohen_kappa_score

from joint5 import Board, CLASSES, SOURCES, digest, js, write, balanced_weights
from joint5_long import ROOT, RECIPES, PREV, PREV_SHA, GOALS
from joint5_opt import frozen_data, model, FROZEN
from joint5_select import validation, combine, read
from joint5_bundle import load_bundle, inference, verify
from train_public5 import logits

PROBS=['p_'+c for c in CLASSES]


@torch.inference_mode()
def select(run, rows, cache, checkpoint):
    x=torch.from_numpy(cache[rows.idx.to_numpy()]).cuda()
    flip=x.flip(2)
    vw=torch.from_numpy(balanced_weights(rows)).cuda()
    nets=load_bundle(PREV/'joint5_selected.pt','cuda')
    old=sum(a*logits(m,x)+b*logits(m,flip) for m,a,b in nets)
    m=model(False)
    m.load_state_dict(checkpoint['state'])
    plain=logits(m,x)
    scores=[old,plain,(plain+logits(m,flip))/2]
    audit=rows[['idx','dataset','y']].copy()
    audit['weight']=vw.cpu().numpy()
    candidates=[]
    for name, weights in RECIPES.items():
        v=combine(scores,weights)
        assert torch.isfinite(v).all()
        r=validation(v,rows,vw,name)
        if name=='Previous':
            base=r
            assert abs(r['ce']-read(PREV/'selection.json')['chosen_ce'])<1e-5
        if name=='Long':
            assert abs(r['ce']-checkpoint['val_ce'])<1e-5
        r['eligible']=(r['olk']>=base['olk']-1 and r['oca']>=base['oca']-1
                       and r['h_f1']>=base['h_f1']-.01)
        candidates.append(r)
        audit[[name+'_'+c for c in CLASSES]]=v.softmax(1).cpu().numpy()
        print(js(r),flush=True)
    best=min((r for r in candidates if r['eligible']), key=lambda r:r['ce'])
    lock=dict(winner=best['name'],weights=RECIPES[best['name']],chosen_ce=best['ce'],
              candidates=candidates,classes=CLASSES,manifest=FROZEN,
              digests=[PREV_SHA,digest(run/'resnet50.pt')])
    audit.to_csv(run/'validation_predictions.csv',index=False)
    pd.DataFrame(candidates).to_csv(run/'candidates.csv',index=False)
    write(run/'selection.json',js(lock))
    return lock


def export(run,lock,checkpoint):
    out=run/'joint5_selected.pt'
    prev=PREV/'joint5_selected.pt'
    a,b,c=lock['weights']
    tmp=out.with_suffix('.tmp')
    if a==1:
        shutil.copyfile(prev,tmp)
    else:
        pack=torch.load(prev,map_location='cpu',weights_only=True)
        if not a:
            pack['parts']=[]
        for part in pack['parts']:
            part['plain']*=a
            part['flip']*=a
        pack['parts'].append(dict(arch='resnet50',state=checkpoint['state'],plain=b+c/2,flip=c/2,
                                  sha256=lock['digests'][1]))
        assert np.isclose(sum(p['plain']+p['flip'] for p in pack['parts']),1)
        pack['name']=lock['winner']
        torch.save(pack,tmp)
    tmp.replace(out)
    return out


def measures(df):
    return dict(acc=float((df.y==df.pred).mean()),f1=float(f1_score(df.y,df.pred,average='macro')),
                auc=float(roc_auc_score(df.y,df[PROBS],multi_class='ovr',average='macro')),
                kappa=float(cohen_kappa_score(df.y,df.pred)))


def report(run,test,old):
    results={}
    detail=[]
    for source in [*SOURCES,'合并']:
        part=test if source=='合并' else test[test.dataset==source]
        cm=confusion_matrix(part.y,part.pred,labels=range(len(CLASSES)))
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(run/f'{source}_confusion.csv')
        r=dict(n=len(part),matrix=cm.tolist(),recalls={},acc=float(part.correct.mean()))
        for c,g in part.groupby('label'):
            r['recalls'][c]=dict(n=len(g),hit=int(g.correct.sum()),old=int((g.previous==c).sum()))
            i=CLASSES.index(c)
            tp=int(cm[i,i])
            fp=int(cm[:,i].sum()-tp)
            detail.append(dict(dataset=source,label=c,n=len(g),hit=tp,precision=tp/max(1,tp+fp),
                recall=tp/len(g),f1=2*tp/(tp+fp+len(g)),specificity=1-fp/(len(part)-len(g)),
                auc=roc_auc_score(part.y==i,part['p_'+c])))
        if part.y.nunique()==5:
            r.update(measures(part))
            r['previous']=measures(old if source=='合并' else old[old.dataset==source])
            r['passed']={k:r[k]>=v for k,v in GOALS.items()}
            r['needed']=max(0,int(np.ceil(len(part)*GOALS['acc'])-part.correct.sum()))
        results[source]=r
        print(source,js(r),flush=True)
    pd.DataFrame(detail).to_csv(run/'class_metrics.csv',index=False)
    write(run/'metrics.json',js(results))
    return results


def evaluate(run,board,t,cache):
    info=read(run/'resnet.json')
    cfg=read(run/'config.json')
    assert cfg['recipes']==RECIPES and cfg['manifest']==FROZEN and cfg['thresholds']==GOALS
    assert digest(PREV/'joint5_selected.pt')==PREV_SHA==cfg['previous']
    assert digest(run/'resnet50.pt')==info['sha256']
    ck=torch.load(run/'resnet50.pt',weights_only=True,map_location='cpu')
    assert ck['classes']==CLASSES and ck['epoch']==info['epoch']
    lock=(read(run/'selection.json') if (run/'selection.json').exists()
          else select(run,t[t.split=='val'],cache,ck))
    assert lock['digests']==[PREV_SHA,info['sha256']] and lock['weights']==RECIPES[lock['winner']]
    print('Selection locked',lock['winner'],flush=True)
    split_counts=pd.crosstab(t.label,t.split).loc[CLASSES,['train','val','test']]
    board.update(phase='evaluate',class_counts=split_counts.to_dict(orient='index'),**lock)
    nets=load_bundle(export(run,lock,ck),'cuda')
    verify(run,nets)
    test=t[t.split=='test'][['idx','block','dataset','label','y']].copy()
    ids=test.idx.to_numpy()
    p=np.concatenate([inference(nets,cache[ids[i:i+12]]) for i in range(0,len(ids),12)])
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    test[PROBS]=p
    test['pred']=p.argmax(1)
    test['prediction']=np.array(CLASSES)[test.pred]
    test['correct']=test.label==test.prediction
    old=pd.read_csv(PREV/'test_predictions.csv')
    test=test.merge(old[['idx','dataset','label','prediction']].rename(columns={'prediction':'previous'}),
                    on=['idx','dataset','label'],validate='one_to_one')
    assert len(test)==len(ids)==len(old)
    if lock['winner']=='Previous':
        assert (test.previous==test.prediction).all()
    test.to_csv(run/'test_predictions.csv',index=False)
    results=report(run,test,old)
    board.update(phase='done',results=results,previous_metrics=results['Hunan']['previous'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run.resolve()
    if (run/'metrics.json').exists():
        raise SystemExit('Already evaluated. See metrics.json')
    board=Board.__new__(Board)
    board.dir=ROOT/'reports/joint5'/run.name
    board.show=False
    board.state=read(board.dir/'status.json')
    assert board.state['longrun'] and (run/'resnet.json').exists()
    board.start=time.monotonic()-board.state['elapsed']
    try:
        evaluate(run,board,*frozen_data())
    except BaseException as ex:
        board.update(phase='failed',error=type(ex).__name__)
        raise
