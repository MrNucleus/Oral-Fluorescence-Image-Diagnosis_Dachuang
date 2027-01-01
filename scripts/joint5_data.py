"""Frozen Hunan splits, official OralTriD holdout and ID-grouped SMART-OM."""
from pathlib import Path
import hashlib
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/public5_20270101'
DEFAULT_DATA = Path.home()/'Documents/ChatGPT/数据结构综合实训 2/Public_Oral_Datasets'
SOURCES = ['Hunan','OralTriD','SMART-OM']
SPLITS = ['train','val','test']
MANIFEST = '81e9b4aba05f572e7c569a53f5bf73d0a2ba2e1c1b8242e70ed44a9d2371c488'

def smart_ids(data):
    book = data/'SMART-OM/original/SMART-OM/Metadata/Patient_s Metadata.xlsx'
    with zipfile.ZipFile(book) as z:
        strings = [''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    ids = set()
    for cell in sheet.findall('.//{*}c'):
        if re.fullmatch('B[0-9]+',cell.get('r','')) and cell.get('t')=='s':
            val = strings[int(cell.findtext('{*}v'))]
            if re.fullmatch(r'SMITA\d+',val):
                ids.add(int(val[5:]))
    return ids

def folds(rows,n):
    splitter = StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=42)
    for _,indices in splitter.split(rows,rows.y,rows.block):
        yield rows.index[indices]

def prepare(data=DEFAULT_DATA,base=BASE):
    if hashlib.sha256((base/'manifest.csv').read_bytes()).hexdigest()!=MANIFEST:
        raise ValueError('The frozen public5 manifest has changed.')
    df = pd.read_csv(base/'manifest.csv')
    assert df.sha256.is_unique and np.array_equal(df.idx,np.arange(len(df)))
    df['old_split'] = df.split
    df['block'] = df.group.copy()
    df['split'] = df.split.replace({'external':'excluded','overlap_excluded':'excluded'})
    # Check official membership for all copies, including removed duplicates.
    ot = pd.read_csv(data/'OralTriD/original/OralTriD/train_val_split.csv').set_index('ID').Split
    all_ot = pd.read_csv(data/'OralTriD/images.csv')
    all_ot['official'] = all_ot.relative_path.map(lambda p:Path(p).stem).map(ot)
    assert all_ot.official.isin(['train','val']).all()
    holdout = set(all_ot.loc[all_ot.official=='val','sha256'])
    oral = df[(df.dataset=='OralTriD')&(df.old_split=='external')]
    test_blocks = oral.loc[oral.sha256.isin(holdout),'block']
    candidates = oral[~oral.block.isin(test_blocks)]
    df.loc[oral.index,'split'] = 'test'
    df.loc[candidates.index,'split'] = 'train'
    df.loc[next(folds(candidates,7)),'split'] = 'val'
    # Join connected components of image-similarity groups and normalized subject IDs.
    smart = df[df.dataset=='SMART-OM']
    normal = smart[smart.label=='Normal']
    ids = smart_ids(data)
    subjects = normal.relative_path.str.split('/').str[-1].str.extract(r'^SMITA(\d+)[_-]',expand=False).astype('Int64')
    parent = {g:g for g in smart.group.unique()}
    def root(g):
        while parent[g]!=g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    for _,rows in normal.groupby(subjects):
        for g in rows.group:
            parent[root(g)] = root(rows.group.iloc[0])
    df.loc[smart.index,'block'] = smart.group.map(root)
    blocked = set(smart.loc[(smart.old_split!='external')|(smart.label=='OCA'),'group'].map(root))
    keep = normal.index[subjects.isin(ids)]
    keep = df.loc[keep][~df.loc[keep].block.isin(blocked)]
    # Assign whole components by size. Use a stable split close to 70/15/15.
    loads = np.zeros(3)
    for group,n in keep.block.value_counts().sort_values(ascending=False,kind='stable').items():
        i = np.argmin(loads/np.array([.70,.15,.15]))
        df.loc[keep.index[keep.block==group],'split'] = SPLITS[i]
        loads[i] += n
    df.loc[smart.index[(smart.label=='OCA')&(smart.old_split=='external')],'split']='test'
    active = df[df.split.isin(SPLITS)]
    assert active.groupby('block').split.nunique().max()==1
    assert active.groupby('group').split.nunique().max()==1
    assert df.loc[df.dataset=='Hunan','split'].equals(df.loc[df.dataset=='Hunan','old_split'])
    assert not df.loc[df.split!='test','sha256'].isin(holdout).any()
    assert not ((df.split=='train') & (df.dataset=='SMART-OM') & (df.label=='OCA')).any()
    assert (pd.crosstab(active.dataset,active.split).loc[SOURCES,SPLITS]>0).all().all()
    return df

if __name__=='__main__':
    t=prepare()
    print(pd.crosstab([t.dataset,t.label],t.split))
    print(t.groupby(['dataset','split']).block.nunique())
