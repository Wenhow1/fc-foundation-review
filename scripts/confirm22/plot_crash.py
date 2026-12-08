from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path('reports/scale_confirm_v1'); original=Path('reports/scale_sweep_v1')
bins=pd.read_csv(out/'train_windows.tsv',sep='\t')
epochs=pd.read_csv(original/'epochs.tsv',sep='\t'); att=pd.read_csv(original/'attention.tsv',sep='\t')
fig,axes=plt.subplots(5,4,figsize=(15,10),sharex=True,layout='constrained')
rows=[]
for j,(arm,event) in enumerate([('C1',10),('C2',6),('C3',4),('C4',2)]):
    b=bins[bins.arm==arm]; e=epochs[epochs.arm==arm].set_index('epoch'); a=att[att.arm==arm]
    x=(b['first']+b['last'])/2/4113
    for i,(med,high) in enumerate([('loss','loss_q90'),('grad','grad_q90')]):
        ax=axes[i,j];ax.fill_between(x,b[med],b[high],alpha=.15);ax.plot(x,b[med],lw=.9);ax.set_yscale('log')
    axes[2,j].plot(x,b.lr*1000,lw=1)
    for layer,g in a.groupby('layer'):axes[3,j].plot(g.epoch,g.normalized_entropy,marker='.',label=str(layer))
    axes[3,j].legend(ncol=3,fontsize=7,frameon=False)
    axes[4,j].plot(e.index,e.REST2,marker='o',ms=3);axes[4,j].axhline(21.76,ls=':',color='gray')
    axes[0,j].set_title(arm)
    for ax in axes[:,j]:ax.axvspan(event-1,event,color='#d45731',alpha=.11);ax.grid(alpha=.18)
    axes[4,j].set_xlabel('Epoch (4,113 updates)')
    vals=[]
    for ep in (event-1,event):
        z=b[b.epoch==ep]; vals += [f'{e.loc[ep,"REST2"]:.2f}',f'{z.loss.median():.4f}',f'{z.delta_C0.median():+.4f}',f'{z.grad.median():.3g}']
    rows.append([arm,(event-1)*4113,event*4113,*vals])
for i,label in enumerate(['Training loss','Gradient norm','LR × 1,000','Entropy by layer','REST2 (%)']):axes[i,0].set_ylabel(label)
fig.savefig(out/'task21_diagnostics.png',dpi=145);plt.close(fig)
cols=['arm','previous_evaluation','collapsed_evaluation','previous_REST2','previous_loss','previous_loss_minus_C0','previous_gradient','observed_REST2','observed_loss','observed_loss_minus_C0','observed_gradient']
pd.DataFrame(rows,columns=cols).to_csv(out/'collapse.tsv',sep='\t',index=False)
