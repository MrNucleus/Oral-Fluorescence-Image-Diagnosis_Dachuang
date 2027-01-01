"""Offline Grad-CAM for the selected public-photo predictor. No images are saved."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from joint5_bundle import CLASSES, ROOT, load_bundle, photo, inference

NAMES=['正常','白斑','扁平苔藓','黏膜下纤维化','广义口腔癌']


def latest():
    for path in sorted((ROOT/'experiments/joint5_long').glob('*/metrics.json'),reverse=True):
        bundle=path.with_name('joint5_selected.pt')
        if bundle.is_file():
            return bundle
    return ROOT/'experiments/joint5_opt/20270101_124511_opt/joint5_selected.pt'


def explain(nets,rgb):
    """Differentiate the predicted ensemble logit, then undo horizontal flips."""
    device=next(nets[0][0].parameters()).device
    x=torch.from_numpy(rgb[None]).to(device=device,dtype=torch.float32)/255
    x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
    images=torch.cat([x,x.flip(3)],0).contiguous(memory_format=torch.channels_last)
    features=[]
    score=0
    for net,a,b in nets:
        with torch.no_grad():
            z=images if b else images[:1]
            if hasattr(net,'layer4'):
                for layer in list(net.children())[:-2]:
                    z=layer(z)
                head=net.fc
            else:
                z=F.relu(net.features(z))
                head=net.classifier
        z=z.detach().requires_grad_()
        features.append(z)
        outputs=head(F.adaptive_avg_pool2d(z,1).flatten(1))
        score=score+a*outputs[0]
        if b:
            score=score+b*outputs[1]
    pred=int(score.argmax())
    grads=torch.autograd.grad(score[pred],features)
    heat=0
    for z,g in zip(features,grads):
        maps=(z.detach()*g.mean((2,3),keepdim=True)).sum(1,keepdim=True)
        heat=heat+maps[:1]
        if len(maps)==2:
            heat=heat+maps[1:].flip(3)
    heat=F.interpolate(heat.relu(),size=rgb.shape[:2],mode='bilinear',align_corners=False)[0,0]
    heat=heat/heat.max().clamp_min(1e-10)
    return score.detach().softmax(0).cpu().numpy(),heat.cpu().numpy()


def overlay(rgb,heat):
    color=cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_TURBO)[:,:,::-1]
    alpha=.60*heat[:,:,None]
    return np.uint8(np.clip(rgb*(1-alpha)+color*alpha,0,255))


def demo(bundle,device,image):
    import tkinter as tk
    from tkinter import filedialog,messagebox
    from PIL import Image,ImageTk
    win=tk.Tk()
    win.title('Joint5  ·  公开数据五分类研究')
    win.configure(bg='#f3f7f8')
    def label(parent,text,size=11,fg='#194051'):
        return tk.Label(parent,bg='#f3f7f8',fg=fg,font=('Microsoft YaHei UI',size),text=text)
    label(win,'口腔照片  /  五分类与 Grad-CAM',16).pack(anchor='w',padx=24,pady=(20,3))
    label(win,bundle.parent.name+'   ·   '+device.upper()+'   ·   本机运行，不保存图片',10).pack(anchor='w',padx=24)
    frame=tk.Frame(win,bg='#f3f7f8')
    frame.pack(padx=18,pady=12)
    panels=[]
    for i,text in enumerate(['输入照片','Grad-CAM  ·  暖色表示较强正贡献']):
        label(frame,text).grid(row=0,column=i,pady=5)
        panel=tk.Canvas(frame,width=320,height=320,highlightthickness=0,bg='#deeaeb')
        panel.grid(row=1,column=i,padx=6)
        panels.append(panel)
    summary=label(win,'选择一张普通口腔照片',13,'#006d65')
    summary.pack()
    ranks=label(win,'',10)
    ranks.pack(pady=(4,12))
    nets=[]
    def choose(path=None):
        path=path or filedialog.askopenfilename(title='选择本机照片',filetypes=[('照片','*.jpg *.jpeg *.png *.bmp *.tif *.tiff')])
        if not path:
            return
        for panel in panels:
            panel.delete('all')
        summary.config(text='正在计算分类分数与贡献区域…')
        ranks.config(text='')
        win.update_idletasks()
        try:
            rgb=photo(Path(path))
            if not nets:
                nets.extend(load_bundle(bundle,device))
            scores,heat=explain(nets,rgb)
            np.testing.assert_allclose(scores,inference(nets,rgb[None])[0],atol=1e-4)
            for panel,arr in zip(panels,[rgb,overlay(rgb,heat)]):
                panel.img=ImageTk.PhotoImage(Image.fromarray(arr).resize((320,320)))
                panel.create_image(0,0,anchor='nw',image=panel.img)
            k=int(scores.argmax())
            summary.config(text=f'最高分  ·  {NAMES[k]}  {CLASSES[k]}   {scores[k]:.1%}'+
                           ('   无正贡献区域' if not heat.max() else ''))
            ranks.config(text='    '.join(f'{c} {s:.1%}' for c,s in zip(CLASSES,scores)))
        except Exception as exc:
            summary.config(text='未能完成推理')
            messagebox.showerror('请检查图片及权重',str(exc))
    tk.Button(win,text='选择本地照片',command=choose,font=('Microsoft YaHei UI',11),bg='#006d65',
              fg='white',relief='flat',padx=28,pady=6).pack()
    label(win,'仅供研究。分数未经临床校准，热图不代表病灶边界。',10).pack(pady=14)
    if image:
        win.after(150,lambda:choose(image))
    win.mainloop()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--cpu',action='store_true')
    args=parser.parse_args()
    demo(args.bundle or latest(),'cpu' if args.cpu or not torch.cuda.is_available() else 'cuda',args.image)
