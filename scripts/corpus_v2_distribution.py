"""Plot paired r and |r| distributions on explicit common bins per atlas panel."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from corpus_v2_reader import SIZES,EDGES,ABS_EDGES


def plot(folder,info):
    hist=info['histograms']
    studies=sorted({key.split('/')[0] for key in hist})
    colors=dict(zip(studies,plt.get_cmap('tab10').colors))
    for col,edges,filename,title in [('r',EDGES,'signed_r.png','Signed Pearson r'),('abs_r',ABS_EDGES,'absolute_r.png','Absolute Pearson r')]:
        fig,axes=plt.subplots(3,3,figsize=(13.8,9.6),sharex=True)
        legend={}
        for atlas,ax in zip(SIZES,axes.flat):
            for ds in studies:
                key=ds+'/'+atlas
                if key not in hist:continue
                rec=hist[key];counts=np.array(rec[col]);density=counts/(counts.sum()*np.diff(edges))
                line,=ax.plot((edges[:-1]+edges[1:])/2,density,color=colors[ds],lw=1.65,alpha=.9,label=ds)
                legend[ds]=line
            ax.set_title(atlas,loc='left',weight='bold',fontsize=12);ax.set_ylim(bottom=0);ax.set_xlim(edges[0],edges[-1])
            ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
        fig.suptitle(title+' distribution by cohort and atlas',x=.07,ha='left',fontsize=19,weight='bold')
        fig.supylabel('Probability density');fig.supxlabel(title,y=.075)
        fig.legend([legend[d] for d in studies],studies,loc='lower center',ncol=5,frameon=False)
        fig.tight_layout(rect=[.03,.10,1,.95]);fig.savefig(folder/filename,dpi=165,bbox_inches='tight');plt.close(fig)


def quantile_bin(counts,edges,p):
    index=np.searchsorted(np.cumsum(counts),p*sum(counts))
    return f'[{edges[index]:.2f}, {edges[index+1]:.2f}]'


if __name__=='__main__':
    folder=Path('aggregate');folder.mkdir(exist_ok=True)
    info=json.loads(Path('cache/summary.json').read_text())
    plot(folder,info)
    with (folder/'distribution.tsv').open('w') as stream:
        w=csv.writer(stream,delimiter='\t',lineterminator='\n')
        w.writerow(['cohort_atlas','people','edges','mean_r','mean_abs_r','median_r_bin','median_abs_r_bin','r_p05_bin','r_p95_bin'])
        for key,x in sorted(info['histograms'].items()):
            w.writerow([key,x['n'],x['edges'],x['mean_r'],x['mean_abs_r'],quantile_bin(x['r'],EDGES,.5),
                quantile_bin(x['abs_r'],ABS_EDGES,.5),quantile_bin(x['r'],EDGES,.05),quantile_bin(x['r'],EDGES,.95)])
