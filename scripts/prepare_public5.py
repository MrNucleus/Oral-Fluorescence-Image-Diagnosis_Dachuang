"""Build a public-photo benchmark. No hospital data or pre-existing hospital splits."""
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ['Normal','OLK','OLP','OSF','OCA']
MAP = {'Hunan': dict(zip(CLASSES, CLASSES)), 'OralTriD': {'OLK':'OLK','OLP':'OLP'},
       'SMART-OM': {'01. Normal':'Normal','04. Oral Cancer':'OCA'}}
SIZE = 256

def image(raw):
    x = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError("Image decode failed")
    h,w = x.shape[:2]
    ratio = SIZE/max(h,w)
    w,h = max(1,round(w*ratio)),max(1,round(h*ratio))
    z = cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA if ratio<=1 else cv2.INTER_LINEAR)
    canvas = np.full((SIZE,SIZE,3), (124,116,104), np.uint8)
    i,j = (SIZE-h)//2,(SIZE-w)//2
    canvas[i:i+h,j:j+w] = z[:,:,::-1]
    return canvas

def fingerprints(x):
    y = cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY),(32,32),interpolation=cv2.INTER_AREA).astype('float32')
    a = cv2.dct(y)[:8,:8].flatten()[1:]
    return np.packbits(a>np.median(a)).view(np.uint64)[0]

def groups(hashes, flips):
    lut = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype('uint8')
    parent = list(range(len(hashes)))
    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    edges = []
    for i in range(1,len(hashes)):
        def dist(h):
            return lut[(hashes[:i]^h).view(np.uint8).reshape(i,8)].sum(1)
        ds = np.minimum(dist(hashes[i]),dist(flips[i]))
        for j in np.flatnonzero(ds<=8):
            parent[root(i)] = root(int(j))
            edges.append((i,int(j),int(ds[j])))
    return np.array([root(i) for i in range(len(parent))]),edges

def prepare(data,out):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=False,parents=True)
    t = pd.read_csv(data/'original_images.csv')
    assert t.groupby('dataset').size().to_dict()=={'Hunan':1348,'OralTriD':808,'SMART-OM':2469}
    t['label'] = [MAP[s].get(c) for s,c in zip(t.dataset,t.source_label)]
    t['reason'] = ''
    t.loc[t.label.isna(),'reason'] = 'out_of_scope'
    conflict = t.groupby('sha256').source_label.transform('nunique')>1
    t.loc[conflict & t.label.notna(),'reason'] = 'conflicting_labels'
    t.loc[(t.reason=='') & t.duplicated('sha256'),'reason'] = 'duplicate'
    t[t.reason!=''].to_csv(out/'excluded.csv',index=False)
    print(t.groupby(['dataset','reason']).size(),flush=True)
    df = t[t.reason==''].sort_values(['dataset','relative_path']).reset_index(drop=True)
    cache = np.lib.format.open_memmap(out/'photos.npy',mode='w+',dtype='uint8',shape=(len(df),SIZE,SIZE,3))
    def process(i):
        row = df.iloc[i]
        raw = (data/row.relative_path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row.sha256:
            raise ValueError(row.relative_path)
        x = image(raw)
        cache[i] = x
        return fingerprints(x),fingerprints(x[:,::-1])
    with ThreadPoolExecutor(5) as pool:
        fp = []
        for i, pair in enumerate(pool.map(process, range(len(df))),1):
            fp.append(pair)
            if i%500==0: print('Decoded and verified',i,flush=True)
    cache.flush()
    df['idx'] = df.index
    df['group'],edges = groups(*np.array(fp).T)
    pd.DataFrame(edges,columns=['idx1','idx2','distance']).to_csv(out/'near_pairs.csv',index=False)
    df['y'] = df.label.map(CLASSES.index)
    h = df[df.dataset=='Hunan']
    df['split'] = 'external'
    df.loc[df.group.isin(h.group),'split'] = 'overlap_excluded'
    # 7 folds, fixed first validation and second test, remainder for training.
    kfold = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    for fold,(_,idx) in enumerate(kfold.split(h,h.y,h.group)):
        df.loc[h.index[idx],'split'] = {0:'val',1:'test'}.get(fold,'train')
    used = df[df.split!='overlap_excluded']
    assert used.groupby('group').split.nunique().max()==1 and used.sha256.is_unique
    assert (pd.crosstab(df.split,df.label).loc[['train','val','test']]>0).all().all()
    df.to_csv(out/'manifest.csv',index=False)
    print('pairs',len(edges),'largest group',df.group.value_counts().max())
    print(pd.crosstab([df.dataset,df.split],df.label))
    print('ready',flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    prepare(args.data,args.out)
