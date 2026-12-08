"""Draw the requested subject's original r and complete cohort-level row counts."""
import csv
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from audit_bad_roi import EXAMPLE, OFF, N, assess


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(base, folder):
    rows=load(folder/'abcd_bad_roi.csv')
    with h5py.File(str(base/'data/ABCD9092.mat'),'r') as f:
        matrix=np.tanh(f['fMRI'][EXAMPLE]).astype(float)
    flags=assess(matrix)[0]
    marked=np.flatnonzero(flags)+1
    assert marked.tolist()==[int(r['row']) for r in load(folder/'abcd_bad_roi_example.csv') if int(r['flagged'])]
    fig=plt.figure(figsize=(14,7.4))
    fig.subplots_adjust(left=.06,right=.975,top=.81,bottom=.22)
    layout=fig.add_gridspec(2,2,width_ratios=(1,1.6),wspace=.2,hspace=.53)
    fig.text(.06,.946,'Unusually low row means in Shen268 connectivity',fontsize=23,weight='bold')
    fig.text(.06,.887,'Original ROI order   /   Cohort counts use one flag per person per ROI',fontsize=12,color='#495560')
    ax=fig.add_subplot(layout[:,0])
    im=ax.imshow(matrix,origin='upper',cmap='RdBu_r',interpolation='nearest',vmin=-1,vmax=1,
                 extent=(.5,N+.5,N+.5,.5),aspect='equal')
    ax.set_title('ABCD 02   ·   raw Pearson r',loc='left',weight='bold',fontsize=13,pad=13)
    ax.plot(marked,np.full(len(marked),1.012),marker='|',linestyle='',markersize=5,color='#101820',
            transform=ax.get_xaxis_transform(),clip_on=False)
    ax.plot(np.full(len(marked),-.013),marked,marker='_',linestyle='',markersize=5,color='#101820',
            transform=ax.get_yaxis_transform(),clip_on=False)
    ticks=[1,67,134,201,268]
    ax.set(xticks=ticks,yticks=ticks,xlabel='ROI column',ylabel='ROI row')
    ax.tick_params(length=2,labelsize=9)
    ax.set_xlim(.5,N+.5);ax.set_ylim(N+.5,.5)
    l,b,w,h=ax.get_position().bounds
    cb=fig.colorbar(im,cax=fig.add_axes([l+.12*w,b-.089,.76*w,.015]),orientation='horizontal',ticks=[-1,-.5,0,.5,1])
    cb.ax.tick_params(labelsize=9,length=2)
    xs=np.arange(1,N+1)
    for i,(name,title,color) in enumerate([('ABCD','ABCD   ·   9,092 people','#23678a'),('Yale','YaleNeuroConnect   ·   410 people','#a85835')]):
        panel=fig.add_subplot(layout[i,1])
        counts=np.array([int(r[name+'_people']) for r in rows])
        panel.bar(xs,counts,width=.92,color=color,linewidth=0)
        panel.set_title(title,loc='left',weight='bold',fontsize=13,pad=8)
        for row_number in ([120,217,257] if name=='ABCD' else [80,208]):
            panel.annotate(str(row_number),(row_number,counts[row_number-1]),xytext=(0,4),
                           textcoords='offset points',ha='center',fontsize=8,color=color)
        panel.set_ylabel('Flagged people',fontsize=10)
        panel.set_xlim(.3,N+.7);panel.set_xticks(ticks)
        panel.set_ylim(0,max(1,counts.max())*1.18)
        panel.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        panel.grid(axis='y',color='#dfe4e7',linewidth=.6);panel.set_axisbelow(True)
        panel.spines['top'].set_visible(False);panel.spines['right'].set_visible(False)
        panel.tick_params(labelsize=9,length=2)
        if i:panel.set_xlabel('ROI row in file',fontsize=10)
    fig.text(.06,.063,'Black ticks mark MAD-rule flags on both axes.  ABCD 02 ROI rows:',fontsize=10,weight='bold')
    fig.text(.06,.031,', '.join(map(str,marked)),fontsize=11)
    fig.savefig(str(folder/'abcd_bad_roi.png'),dpi=210,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
