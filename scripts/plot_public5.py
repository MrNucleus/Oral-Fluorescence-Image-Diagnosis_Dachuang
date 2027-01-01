"""Charts from saved predictions and training history. Does not run inference."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot(run,dest):
    dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'axes.spines.top':False,
                        'axes.spines.right':False,'axes.edgecolor':'#c5d1de','text.color':'#172f45',
                        'axes.labelcolor':'#28475c','xtick.color':'#345269','ytick.color':'#345269'})
    h = pd.read_csv(run/'history.csv')
    best = int(h.best_epoch.iloc[-1])
    m = json.loads((run/'metrics.json').read_text())
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for ax,title in zip(axes,['验证集交叉熵','验证集准确率与宏平均 F1']):
        ax.set_title(title,loc='left',pad=14)
        ax.grid(axis='y',alpha=.2)
        for e in (5.5,15.5):
            ax.axvline(e,color='#9cabb3',lw=1,ls=':')
        ax.axvline(best,color='#c36520',ls='--',lw=1.5,label=f'选中第 {best} 轮')
        ax.set_xlabel('训练轮次')
        ax.set_xlim(.5,len(h)+.5)
    axes[0].plot(h.epoch,h.val_ce,color='#126878',lw=2,marker='.',label='交叉熵')
    axes[1].plot(h.epoch,h.val_acc,color='#126878',lw=2,marker='.',label='准确率')
    axes[1].plot(h.epoch,h.val_macro_f1,color='#7853ac',lw=1.8,marker='.',label='宏平均 F1')
    for ax in axes:
        ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,fontsize=10)
    fig.savefig(dest/'validation.png',dpi=175)
    plt.close(fig)
    cm = pd.read_csv(run/'test_confusion.csv',index_col=0)
    fig,axes = plt.subplots(1,2,figsize=(12.3,5.1),layout='constrained',gridspec_kw={'width_ratios':[1,1.24]})
    a,b = axes
    rates = cm.to_numpy()/cm.sum(axis=1).to_numpy()[:,None]
    a.imshow(rates,cmap='Blues',vmin=0,vmax=1)
    for (r,c),v in np.ndenumerate(cm.values):
        a.text(c,r,str(v),ha='center',va='center',color='white' if rates[r,c]>.55 else '#162e42',fontsize=13)
    a.set_xticks(range(5),cm.columns)
    a.set_yticks(range(5),cm.index)
    a.set_xlabel('模型预测')
    a.set_ylabel('数据集标签')
    a.set_title('湖南测试集混淆矩阵（张）',loc='left',pad=16)
    b.set_title('同类别在不同来源上的召回率',loc='left',pad=16)
    for i,(c,src) in enumerate([('Normal','SMART-OM'),('OCA','SMART-OM'),('OLK','OralTriD'),('OLP','OralTriD')]):
        for j,(s,color) in enumerate([('test','#146d7e'),(src,'#d78640')]):
            item = m[s]['per_class'][c]
            v = item['recall']
            y = i+(j-.5)*.32
            b.barh(y,v,height=.27,color=color,label=('湖南测试集' if j==0 else '外部数据') if i==0 else None)
            b.text(v+.015,y,f"{v:.1%} ({item['correct']}/{item['n']})",va='center',fontsize=9)
    b.set_yticks(range(4),['Normal\nSMART-OM','OCA\nSMART-OM','OLK\nOralTriD','OLP\nOralTriD'])
    b.invert_yaxis()
    b.set_xlim(0,1.44)
    b.set_xticks(np.arange(0,1.01,.2))
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(frameon=False,loc='upper center',bbox_to_anchor=(.45,-.08),ncol=2)
    fig.savefig(dest/'evaluation.png',dpi=175)
    plt.close(fig)

if __name__=='__main__':
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
