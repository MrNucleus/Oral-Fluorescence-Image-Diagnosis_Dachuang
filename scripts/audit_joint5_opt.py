"""Independently replay validation selection from exported probabilities and check holdout pairs."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,roc_auc_score

root=Path(__file__).resolve().parents[1]
old=root/'experiments/joint5/20270101_121242'

def check(run):
    def read(file):
        return json.loads(file.read_text(encoding='utf8'))
    cfg=read(run/'config.json')
    names=cfg['classes']
    assert hashlib.sha256((old/'manifest.csv').read_bytes()).hexdigest()==cfg['manifest']
    t=pd.read_csv(old/'manifest.csv')
    used=t[t.split!='excluded']
    assert used.sha256.is_unique and used.groupby('block').split.nunique().max()==1
    valid=pd.read_csv(run/'validation_predictions.csv')
    hold=pd.read_csv(run/'test_predictions.csv')
    for rows,split in [(valid,'val'),(hold,'test')]:
        assert rows.idx.is_unique and set(rows.idx)==set(t.loc[t.split==split,'idx'])
        assert (rows.y==rows.idx.map(t.set_index('idx').y)).all()
        assert (rows.dataset==rows.idx.map(t.set_index('idx').dataset)).all()
    assert np.allclose(valid.groupby('y').weight.sum().values,len(valid)/5)
    history=pd.read_csv(run/'history.csv')
    resnet=read(run/'resnet.json')
    assert resnet['epoch']==history.val_ce.idxmin()+1 and len(history)==18
    assert resnet['covered']==2739 and resnet['draws']==28800
    assert resnet['sha256']==hashlib.sha256((run/'resnet50.pt').read_bytes()).hexdigest()
    lock=read(run/'selection.json')
    eligible={}
    h=valid.dataset=='Hunan'
    for row in lock['candidates']:
        name=row['name']
        prob=valid[[name+'_'+c for c in names]].to_numpy()
        assert np.allclose(prob.sum(1),1)
        loss=-np.average(np.log(prob[np.arange(len(prob)),valid.y]),weights=valid.weight)
        hit=valid.y==prob.argmax(1)
        a=int((hit&h&(valid.y==1)).sum())
        b=int((hit&h&(valid.y==4)).sum())
        f1=f1_score(valid.y[h],prob.argmax(1)[h],average='macro')
        if name=='Joint5':
            limits=a-1,b-1,f1-.01
        passed=(a>=limits[0] and b>=limits[1] and f1>=limits[2])
        assert passed==row['eligible'] and a==row['olk'] and b==row['oca']
        assert np.isclose(loss,row['ce']) and np.isclose(f1,row['h_f1'])
        if passed:
            eligible[name]=loss
    assert min(eligible,key=eligible.get)==lock['winner']
    assert cfg['recipes'][lock['winner']]==lock['weights']
    previous=pd.read_csv(old/'test_predictions.csv').set_index('idx')
    assert (hold.previous==hold.idx.map(previous.prediction)).all()
    p=hold[['p_'+c for c in names]].to_numpy()
    assert np.allclose(p.sum(1),1) and (np.array(names)[p.argmax(1)]==hold.prediction).all()
    assert (hold.correct==(hold.prediction==hold.label)).all()
    assert (hold.label==np.array(names)[hold.y]).all()
    result=read(run/'metrics.json')
    status=read(root/'reports/joint5'/run.name/'status.json')
    assert result==status['results'] and status['winner']==lock['winner'] and status['phase']=='done'
    for source,s in hold.groupby('dataset'):
        r=result[source]
        cm=pd.crosstab(s.label,s.prediction).reindex(index=names,columns=names,fill_value=0)
        assert cm.values.tolist()==r['matrix']
        for label,part in s.groupby('label'):
            assert r['recalls'][label]==dict(old=int((part.previous==label).sum()),hit=int(part.correct.sum()),n=len(part))
        if source=='Hunan':
            assert np.isclose(r['acc'],s.correct.mean()) and np.isclose(r['f1'],f1_score(s.label,s.prediction,average='macro'))
            assert np.isclose(r['auc'],np.mean([roc_auc_score(s.label==c,s['p_'+c]) for c in names]))
        print(source,len(s),'correct',s.correct.sum(),'previous',(s.label==s.previous).sum())
    print('Verified',len(valid),'validation and',len(hold),'holdout rows.',lock['winner'])

if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else sorted((root/'experiments/joint5_opt').glob('*_opt'))[-1])
