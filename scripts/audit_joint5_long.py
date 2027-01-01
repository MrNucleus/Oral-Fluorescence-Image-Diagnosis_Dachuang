"""Recompute public-photo acceptance and check the selected package independently."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix,roc_auc_score

from joint5 import digest,js,write,balanced_weights,CLASSES
from joint5_long import RUNS,ROOT,GOALS,RECIPES,PREV_SHA,PREV
from joint5_opt import frozen_data
from joint5_bundle import read,load_bundle,inference
from joint5_cam import explain,overlay


def audit(run):
    rows,cache=frozen_data()
    val=rows[rows.split=='val']
    test=rows[rows.split=='test']
    history=pd.read_csv(run/'history.csv')
    info=read(run/'resnet.json')
    state=read(ROOT/'reports/joint5'/run.name/'status.json')
    lock=read(run/'selection.json')
    assert info['epochs']==len(history)==len(state['history'])
    assert info['epoch']==state['best']==int(history.val_ce.idxmin()+1)
    assert len(history)==100 or int(history.stale.iloc[-1])==10
    assert info['covered']==2739 and info['draws']==1600*len(history)
    assert lock['digests']==[PREV_SHA,digest(run/'resnet50.pt')]
    assert digest(PREV/'joint5_selected.pt')==PREV_SHA
    v=pd.read_csv(run/'validation_predictions.csv')
    assert np.array_equal(v.idx,val.idx) and np.array_equal(v.y,val.y)
    assert np.allclose(v.weight,balanced_weights(val))
    h=v.dataset.eq('Hunan')
    eligible={}
    for name,record in zip(RECIPES,lock['candidates'],strict=True):
        p=v[[name+'_'+c for c in CLASSES]].to_numpy()
        assert np.allclose(p.sum(1),1) and name==record['name']
        ce=-np.mean(np.log(p[np.arange(len(v)),v.y])*v.weight)
        y=p.argmax(1)
        f1=f1_score(v.y[h],y[h],average='macro')
        hits=[int((h&(v.y==i)&(y==i)).sum()) for i in (1,4)]
        if name=='Previous':
            floor=np.array(hits)-1
            minimum=f1-.01
        accept=bool((np.array(hits)>=floor).all() and f1>=minimum)
        assert np.isclose(ce,record['ce']) and np.isclose(f1,record['h_f1'])
        assert hits==[record['olk'],record['oca']] and accept==record['eligible']
        if accept:
            eligible[name]=ce
    assert min(eligible,key=eligible.get)==lock['winner']==state['winner']
    stats=read(run/'metrics.json')
    assert state['phase']=='done' and stats==state['results']
    pred=pd.read_csv(run/'test_predictions.csv')
    assert np.array_equal(test.idx,pred.idx) and np.array_equal(test.y,pred.y)
    assert np.array_equal(test.dataset,pred.dataset)
    for source,r in stats.items():
        frame=pred if source=='合并' else pred[pred.dataset==source]
        mat=confusion_matrix(frame.y,frame.pred,labels=range(5))
        assert mat.tolist()==r['matrix'] and len(frame)==r['n']
        if 'passed' in r:
            p=frame[['p_'+c for c in CLASSES]].to_numpy()
            assert np.array_equal(p.argmax(1),frame.pred)
            metrics=dict(acc=np.trace(mat)/len(frame),f1=f1_score(frame.y,frame.pred,average='macro'),
                         auc=roc_auc_score(frame.y,p,multi_class='ovr'))
            for k,x in metrics.items():
                assert np.isclose(x,r[k]) and (x>=GOALS[k])==r['passed'][k]
    bundle=run/'joint5_selected.pt'
    assert digest(bundle)==read(run/'bundle_check.json')['sha256']
    cpu=load_bundle(bundle,'cpu')
    sample=val.groupby(['dataset','label']).head(1)
    diffs=[]
    for idx in sample.idx:
        rgb=cache[idx].copy()
        p,heat=explain(cpu,rgb)
        q=inference(cpu,rgb[None])[0]
        assert np.allclose(p,q,atol=1e-4)
        assert np.isfinite(heat).all() and heat.shape==(256,256) and np.ptp(heat)>0
        assert overlay(rgb,heat).shape==rgb.shape
        ref=v.loc[v.idx==idx,[lock['winner']+'_'+c for c in CLASSES]].to_numpy()[0]
        assert ref.argmax()==q.argmax() and np.allclose(ref,q,atol=.002)
        diffs.append(float(np.abs(p-q).max()))
    result=dict(epochs=len(history),best=info['epoch'],winner=lock['winner'],validation=len(val),
                holdout=len(pred),cam_examples=len(sample),max_cam_score_error=max(diffs))
    write(run/'audit.json',js(result))
    from joint5_public_report import render
    render(run)
    print(js(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',nargs='?',type=Path)
    args=parser.parse_args()
    audit(args.run or max(RUNS.glob('*/metrics.json')).parent)
