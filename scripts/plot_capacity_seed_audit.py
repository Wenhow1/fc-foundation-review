"""Render measured checkpoint quantities only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('reports/gps_capacity_seed_audit')
r=json.loads((p/'summary.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(12.4,4),gridspec_kw={'width_ratios':[1.25,1.25,.9]})
for seed,color,style in [('11','#0072b2','o'),('12','#009e73','s'),('13','#d55e00','^')]:
    for j,ax in enumerate(axs[:2]):
        yy=[r[seed]['scores'][f'{ep}-true']['mse'][j] for ep in (5,10)]
        ax.plot([5,10],yy,marker=style,color=color,label=f'Seed {seed}',ls=':',lw=1.3)
        ax.set_title(f'REST{j+1} validation');ax.set_ylabel('Masked-edge MSE (lower is better)')
        if j==1 and seed=='13':
            ax.annotate('Seed 13 at first saved checkpoint',(5,yy[0]),xytext=(.05,.48),textcoords='axes fraction',fontsize=9,arrowprops={'arrowstyle':'->','color':color},color=color)
    lr=[r[seed]['checkpoints'][str(ep)]['optimizer_lr'][0] for ep in (5,10)]
    axs[2].plot([5,10],lr,marker=style,color=color,ls='none',ms={'11':11,'12':8,'13':5}[seed],mfc='none')
for ax in axs:
    ax.set_xlabel('Saved epoch');ax.set_xticks([5,10]);ax.set_xlim(4.4,10.6);ax.grid(axis='y',alpha=.2)
axs[0].legend();axs[2].set_title('Optimizer learning rate');axs[2].set_ylim(.0008,.0012);axs[2].set_yticks([.0009,.001,.0011])
fig.suptitle('Same 72 people and masks | observations only at epochs 5 and 10',fontsize=14)
fig.tight_layout();fig.savefig(p/'checkpoints.png',dpi=175);plt.close(fig)
