"""Check outputs independently and tabulate exploratory errors by source and site."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

def audit(out,report):
    run = out/'seed42'
    report.mkdir(parents=True,exist_ok=True)
    t = pd.read_csv(out/'manifest.csv')
    used = t[t.split!='overlap_excluded']
    excluded = pd.read_csv(out/'excluded.csv')
    assert len(t)+len(excluded)==4625 and used.sha256.is_unique
    assert used.groupby('group').split.nunique().max()==1
    cfg = json.loads((run/'config.json').read_text())
    history = pd.read_csv(run/'history.csv')
    sel = json.loads((run/'selected.json').read_text())
    assert hashlib.sha256((out/'manifest.csv').read_bytes()).hexdigest()==cfg['manifest']
    assert hashlib.sha256((run/'best.pt').read_bytes()).hexdigest()==sel['sha256']
    assert sel['epoch']==history.loc[history.val_ce.idxmin(),'epoch']
    scores = json.loads((run/'metrics.json').read_text())
    names = cfg['classes']
    rows = []
    for name in ('val','test','OralTriD','SMART-OM'):
        p = pd.read_csv(run/f'{name}_predictions.csv')
        e = used[used.split.eq(name)] if name in ('val','test') else used[used.dataset.eq(name)]
        assert set(e.idx)==set(p.idx) and len(e)==len(p)
        p = p.merge(e[['idx','label','relative_path','width','height']],on=['idx','label'],validate='one_to_one')
        assert len(p)==len(e)
        prob = p[['p_'+c for c in names]].to_numpy()
        assert np.allclose(prob.sum(1),1) and (prob>=0).all()
        assert (p.prediction==np.array(names)[prob.argmax(1)]).all()
        assert (p.correct==(p.label==p.prediction)).all()
        cm = pd.crosstab(p.label,p.prediction).reindex(index=names,columns=names,fill_value=0)
        assert np.array_equal(cm.values,pd.read_csv(run/f'{name}_confusion.csv',index_col=0).values)
        if name in ('val','test'):
            f1 = 2*np.diag(cm)/(cm.sum(axis=1).values+cm.sum(axis=0).values)
            assert np.isclose(f1.mean(),scores[name]['macro_f1'])
            assert np.isclose(p.correct.mean(),scores[name]['accuracy'])
        for c,part in p.groupby('label'):
            assert np.isclose(part.correct.mean(),scores[name]['per_class'][c]['recall'])
        if name=='SMART-OM':
            s = p[p.label=='Normal'].copy()
            s['site'] = s.relative_path.str.split('/').str[-2]
            sites = s.groupby('site').correct.agg(['sum','count','mean'])
            sites.columns = ['correct','total','recall']
            sites.to_csv(report/'normal_sites.csv')
        p['cohort'] = name
        rows.append(p)
    allrows = pd.concat(rows)
    allrows[~allrows.correct].drop(columns='relative_path').to_csv(run/'errors.csv',index=False)
    print('Verified',len(allrows),'predictions, hashes, selection, groups and confusion matrices.')
    print('SMART-OM normal site breakdown',sites)
    print('test normal by image orientation')
    n = allrows[(allrows.cohort.isin(['test','SMART-OM'])) & (allrows.label=='Normal')]
    print(n.groupby(['cohort',n.width>n.height]).correct.agg(['sum','count','mean']))

if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
