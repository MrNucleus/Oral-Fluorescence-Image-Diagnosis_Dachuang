"""Audit a completed run using only local tables and the selected checkpoint hash."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from joint5_data import ROOT,BASE,SOURCES

def check(run):
    def read(name):
        return json.loads((run/name).read_text(encoding='utf8'))
    cfg=read('config.json')
    names=cfg['classes']
    t=pd.read_csv(run/'manifest.csv')
    prev=pd.read_csv(BASE/'manifest.csv')
    assert t.sha256.is_unique and t.sha256.equals(prev.sha256)
    assert cfg['manifest']==hashlib.sha256((run/'manifest.csv').read_bytes()).hexdigest()
    active=t[t.split!='excluded']
    assert active.groupby('group').split.nunique().max()==1
    assert active.groupby('block').split.nunique().max()==1
    assert (t.loc[t.dataset=='Hunan','split']==prev.loc[prev.dataset=='Hunan','split']).all()
    smart=active[active.dataset.eq('SMART-OM') & active.label.eq('Normal')]
    ids=smart.relative_path.str.extract(r'/SMITA(\d+)[_-]',expand=False).astype(int)
    assert smart.groupby(ids).split.nunique().max()==1
    print(pd.crosstab(active.dataset,active.split))
    history=pd.read_csv(run/'history.csv')
    assert list(history.epoch)==list(range(1,len(history)+1))
    if not (run/'metrics.json').exists():
        raise SystemExit('Training or evaluation still running')
    sel=read('selected.json')
    assert np.isclose(history.val_ce.min(),sel['loss'])
    assert sel['epoch']==int(history.loc[history.val_ce.idxmin(),'epoch'])
    assert hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()==sel['sha256']
    metrics=read('metrics.json')
    board=json.loads((ROOT/'reports/joint5'/run.name/'status.json').read_text(encoding='utf8'))
    assert board['phase']=='done' and board['results']==metrics and sel['epoch']==board['best']
    p=pd.read_csv(run/'test_predictions.csv')
    assert set(p.idx)==set(t.loc[t.split=='test','idx']) and p.idx.is_unique
    assert (p.label==p.idx.map(t.set_index('idx').label)).all()
    probs=p[['p_'+c for c in names]].to_numpy()
    assert np.allclose(probs.sum(1),1) and (np.argmax(probs,axis=1)==p.pred).all()
    assert (p.prediction==np.array(names)[p.pred]).all() and (p.correct==(p.prediction==p.label)).all()
    for s in SOURCES:
        part=p[p.dataset==s]
        ref=pd.read_csv(BASE/'seed42'/('test_predictions.csv' if s=='Hunan' else s+'_predictions.csv')).set_index('idx')
        assert (part.baseline==part.idx.map(ref.prediction)).all()
        cm=pd.crosstab(part.label,part.prediction).reindex(index=names,columns=names,fill_value=0).to_numpy()
        assert cm.tolist()==metrics[s]['matrix']
        for c,x in part.groupby('label'):
            r=metrics[s]['recalls'][c]
            assert len(x)==r['n'] and x.correct.sum()==r['hit'] and (x.baseline==c).sum()==r['old']
            print(s,c,r['old'],'->',r['hit'],'/',r['n'])
        if s=='Hunan':
            f1=(2*np.diag(cm)/(cm.sum(axis=1)+cm.sum(axis=0))).mean()
            assert np.isclose(f1,metrics[s]['f1']) and np.isclose(cm.trace()/cm.sum(),metrics[s]['acc'])
            auc=np.mean([roc_auc_score(part.label==c,part['p_'+c]) for c in names])
            assert np.isclose(auc,metrics[s]['auc'])
    print('Verified checkpoint, split, paired predictions and dashboard.',len(p),'images.')

if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else sorted((ROOT/'experiments/joint5').glob('*/'))[-1])
