"""Export selected Joint5 models together or run an offline photo through the bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

ROOT=Path(__file__).resolve().parents[1]
CLASSES=['Normal','OLK','OLP','OSF','OCA']

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def export(run):
    sel=read(run/'selection.json')
    assert sel['classes']==CLASSES
    w0,w1,w2,w3=sel['weights']
    paths=[ROOT/'experiments/joint5/20270101_121242/best.pt',run/'resnet50.pt',
           ROOT/'experiments/public5_20270101/seed42/best.pt']
    parts=[]
    for path,sha,arch,(plain,flip) in zip(paths,sel['digests'],['densenet121','resnet50','densenet121'],
                                           [(w0+w1/2,w1/2),(w2/2,w2/2),(w3/2,w3/2)]):
        if not plain:
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Input checkpoint changed')
        state=torch.load(path,map_location='cpu',weights_only=True)['state']
        parts.append(dict(arch=arch,state=state,plain=plain,flip=flip,sha256=sha))
    assert abs(sum(p['plain']+p['flip'] for p in parts)-1)<1e-6
    target=run/'joint5_selected.pt'
    torch.save(dict(parts=parts,classes=CLASSES,version=1,name=sel['winner'],size=256),target.with_suffix('.tmp'))
    target.with_suffix('.tmp').replace(target)
    return target

def load_bundle(path,device):
    b=torch.load(path,map_location='cpu',weights_only=True)
    if b['classes']!=CLASSES or b['size']!=256 or b['version']!=1:
        raise ValueError('Unexpected model format')
    nets=[]
    for item in b['parts']:
        if item['arch']=='resnet50':
            m=models.resnet50(weights=None)
            m.fc=nn.Sequential(nn.Dropout(.35),nn.Linear(m.fc.in_features,5))
        elif item['arch']=='densenet121':
            m=models.densenet121(weights=None)
            m.classifier=nn.Sequential(nn.Dropout(.5),nn.Linear(m.classifier.in_features,5))
        else:
            raise ValueError('Unknown architecture')
        m.load_state_dict(item['state'],strict=True)
        nets.append((m.eval().to(device=device,memory_format=torch.channels_last),item['plain'],item['flip']))
    return nets

def photo(path):
    x=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError('Cannot decode image')
    h,w=x.shape[:2]
    ratio=256/max(h,w)
    w,h=max(1,round(w*ratio)),max(1,round(h*ratio))
    z=cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA if ratio<=1 else cv2.INTER_LINEAR)
    canvas=np.full((256,256,3),(124,116,104),np.uint8)
    i,j=(256-h)//2,(256-w)//2
    canvas[i:i+h,j:j+w]=z[:,:,::-1]
    return canvas

@torch.inference_mode()
def inference(nets,images):
    device=next(nets[0][0].parameters()).device
    x=torch.from_numpy(images).to(device=device,dtype=torch.float32)/255
    x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
    x=x.permute(0,3,1,2)
    xx=torch.cat([x,x.flip(3)],0).contiguous(memory_format=torch.channels_last)
    total=0
    for net,a,b in nets:
        if b:
            orig,flip=net(xx).chunk(2)
            total=total+orig*a+flip*b
        else:
            total=total+net(x)*a
    return total.softmax(1).cpu().numpy()

def verify(run,nets):
    import pandas as pd
    from prepare_public5 import image
    cache=np.load(ROOT/'experiments/public5_20270101/photos.npy',mmap_mode='r')
    v=pd.read_csv(run/'validation_predictions.csv')
    name=read(run/'selection.json')['winner']
    p=v[[name+'_'+c for c in CLASSES]].to_numpy()
    pred=np.concatenate([inference(nets,cache[v.idx.values[i:i+12]]) for i in range(0,len(v),12)])
    assert np.array_equal(pred.argmax(1),p.argmax(1))
    diff=float(np.abs(pred-p).max())
    assert diff<.002, diff
    source=Path.home()/'Documents/ChatGPT/数据结构综合实训 2/Public_Oral_Datasets'
    t=pd.read_csv(ROOT/'experiments/joint5/20270101_121242/manifest.csv')
    images=t[t.split=='val'].groupby('dataset').head(1)
    for row in images.itertuples():
        path=source/row.relative_path
        if path.exists():
            assert np.array_equal(photo(path),image(path.read_bytes()))
            assert np.array_equal(photo(path),cache[row.idx])
    print(f'Validation agreement {len(v)}/{len(v)}. Max score difference {diff:.8f}',flush=True)
    (run/'bundle_check.json').write_text(json.dumps(dict(n=len(v),matched=len(v),max_difference=diff,
        sha256=hashlib.sha256((run/'joint5_selected.pt').read_bytes()).hexdigest()),indent=2),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    task=parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--export',type=Path,metavar='RUN')
    task.add_argument('--bundle',type=Path,metavar='WEIGHTS')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--image',type=Path)
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--choose',action='store_true',help='Select a photo in a local dialog')
    args=parser.parse_args()
    if args.choose:
        import tkinter as tk
        from tkinter import filedialog
        window=tk.Tk()
        window.withdraw()
        path=filedialog.askopenfilename(title='选择普通口腔照片（研究用途）',filetypes=[('图片','*.jpg *.jpeg *.png *.bmp *.tif *.tiff')])
        window.destroy()
        if not path:
            raise SystemExit(0)
        args.image=Path(path)
    if args.bundle and not args.image:
        parser.error('Supply --image with --bundle')
    if args.verify and not args.export:
        parser.error('Use --verify with --export')
    device='cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    bundle=export(args.export) if args.export else args.bundle
    print(bundle,device,flush=True)
    nets=load_bundle(bundle,device)
    if args.verify:
        verify(args.export,nets)
    if args.image:
        scores=inference(nets,photo(args.image)[None])[0]
        print(json.dumps(dict(zip(CLASSES,scores.tolist())),indent=2))
