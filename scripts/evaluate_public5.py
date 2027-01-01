"""Evaluate the locked checkpoint. Keep the two incomplete external cohorts separate."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, log_loss
from train_public5 import CLASSES, model, logits, digest
from prepare_public5 import image

def load(run):
    sel = json.loads((run/'selected.json').read_text())
    if digest(run/'best.pt')!=sel['sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    ck = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    assert ck['config']['classes']==CLASSES and sel['epoch']==ck['epoch']
    m = model(False)
    m.load_state_dict(ck['state'])
    return m.eval(),ck['config']

def evaluate(out,seed):
    run = out/f'seed{seed}'
    m,cfg = load(run)
    assert digest(out/'manifest.csv')==cfg['manifest']
    cache = np.load(out/'photos.npy',mmap_mode='r')
    t = pd.read_csv(out/'manifest.csv')
    assert t[t.split!='overlap_excluded'].groupby('group').split.nunique().max()==1
    summary = {}
    for name,mask in [('val',t.split=='val'),('test',t.split=='test'),
                      ('OralTriD',(t.split=='external')&(t.dataset=='OralTriD')),
                      ('SMART-OM',(t.split=='external')&(t.dataset=='SMART-OM'))]:
        df = t.loc[mask,['idx','group','dataset','label','y']].copy()
        preds = []
        for start in range(0,len(df),192):
            ids = df.idx.iloc[start:start+192].values
            preds.append(logits(m,torch.from_numpy(cache[ids]).cuda()).softmax(1).cpu().numpy())
        p = np.concatenate(preds)
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        y = df.y.to_numpy()
        a = p.argmax(axis=1)
        df['prediction'] = np.array(CLASSES)[a]
        df['correct'] = a==y
        df[['p_'+c for c in CLASSES]] = p
        df.to_csv(run/f'{name}_predictions.csv',index=False)
        cm = confusion_matrix(y,a,labels=range(5))
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(run/f'{name}_confusion.csv')
        measures = dict(n=len(df),groups=int(df.group.nunique()),per_class={})
        for j,c in enumerate(CLASSES):
            n = int(cm[j].sum())
            if n:
                measures['per_class'][c] = dict(n=n,correct=int(cm[j,j]),recall=float(cm[j,j]/n))
        if name in ('val','test'):
            report = classification_report(y,a,target_names=CLASSES,output_dict=True,zero_division=0)
            measures.update(accuracy=report['accuracy'],correct=int(cm.trace()),macro_f1=report['macro avg']['f1-score'],
                           balanced_accuracy=report['macro avg']['recall'],macro_ovr_auc=float(roc_auc_score(y,p,multi_class='ovr')),
                           ce=float(log_loss(y,p)))
            for j,c in enumerate(CLASSES):
                measures['per_class'][c].update(precision=report[c]['precision'],f1=report[c]['f1-score'],
                                              auc=float(roc_auc_score(y==j,p[:,j])))
        summary[name] = measures
        print(name,measures,flush=True)
    history = pd.read_csv(run/'history.csv')
    assert abs(summary['val']['ce']-history.val_ce.min())<1e-5
    (run/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--image',type=Path,help='Predict one unlabelled clinical photograph instead of evaluating')
    a = p.parse_args()
    if a.image:
        m,_ = load(a.out/f'seed{a.seed}')
        x = torch.from_numpy(image(a.image.read_bytes())[None]).cuda()
        prob = logits(m,x).softmax(1)[0].tolist()
        print(json.dumps(dict(zip(CLASSES,prob)),indent=2))
    else:
        evaluate(a.out,a.seed)
