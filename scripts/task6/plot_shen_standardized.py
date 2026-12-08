"""Original-order individual FCs, standardized group means and the offset-133 contrast."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

base = Path('/root/autodl-tmp/fc')
index = base/'data/coordinate_v2_task17/revision-6ibr87eg'
rows = json.loads((index/'index.private.json').read_text())
yale = sorted((r for r in rows if r['dataset']=='YaleNeuroConnect' and r['split']=='train'
               and 'Shen268' in r['atlases']), key=lambda r:r['id'])
rng = np.random.RandomState(20261201)
first = [rng.choice(n,3,replace=False) for n in (9092,len(yale))]
def sample(n, original):
    extra=rng.choice(np.setdiff1d(np.arange(n),original),61,replace=False)
    return np.concatenate([original,extra])

n=268
tri=np.triu_indices(n,1)
band=tri[1]-tri[0]==133
assert band.sum()==135
panels=[]
stats={}
for j, name in enumerate(('ABCD','YaleNeuroConnect')):
    people=sample((9092,len(yale))[j],first[j])
    mats=[]
    if j==0:
        with h5py.File(str(base/'data/ABCD9092.mat')) as f:
            mats=[np.tanh(f['fMRI'][i]).astype(float) for i in people]
    else:
        for i in people:
            row=yale[i];p=index/row['cache']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
            with np.load(p) as z:mats.append(z['fc_Shen268'].astype(float))
    zm=[];signal=[]
    for m in mats:
        vals=m[tri]
        assert m.shape==(n,n) and np.isfinite(m).all() and vals.std()>0
        np.testing.assert_allclose(m,m.T,rtol=0,atol=1e-6)
        z=(m-vals.mean())/vals.std(ddof=0)
        np.fill_diagonal(z,np.nan)
        zm.append(z);signal.append([vals[band].mean(),vals[~band].mean()])
    means=np.mean(signal,axis=0)
    stats[name]=dict(n=64,band_mean=float(means[0]),other_mean=float(means[1]),index=float(means[0]-means[1]))
    panels.append([*zm[:3],np.mean(zm,axis=0)])
extent=float(np.ceil(np.quantile(np.abs(np.array(panels)[:,:,tri[0],tri[1]]),.999)*2)/2)
fig,axes=plt.subplots(2,4,figsize=(14.4,8.2))
fig.subplots_adjust(left=.06,right=.985,bottom=.18,top=.82,wspace=.2,hspace=.35)
fig.text(.06,.945,'Functional connectivity in original file order',fontsize=23,weight='bold')
fig.text(.06,.892,'Shen268   /   Within-person standardized FC',fontsize=13,color='#434952')
cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#cccccc')
for y,name in enumerate(stats):
    for x,m in enumerate(panels[y]):
        ax=axes[y,x]
        im=ax.imshow(m,vmin=-extent,vmax=extent,cmap=cmap,interpolation='nearest',extent=(.5,268.5,268.5,.5))
        ax.set_title(f'{name}  ·  '+(f'{x+1:02}' if x<3 else '64-person mean'),fontsize=11,weight='bold' if x==3 else 'normal',pad=6)
        ax.set_xticks([1,134,268]);ax.set_yticks([1,134,268]);ax.tick_params(length=2,labelsize=8)
        if x==0:ax.set_ylabel('ROI row')
        if y==1:ax.set_xlabel('ROI column')
        for spine in ax.spines.values():spine.set_linewidth(.4)
    fig.text(.06+y*.45,.06,f"{name}   offset-133 index   {stats[name]['index']:+.4f} r",fontsize=13,weight='bold')
cb=fig.colorbar(im,cax=fig.add_axes([.36,.12,.29,.015]),orientation='horizontal',extend='both')
cb.set_label('Within-person z score',fontsize=9,labelpad=0);cb.ax.tick_params(labelsize=8,length=2)
dst=Path(sys.argv[1]);fig.savefig(dst,dpi=195,facecolor='white');plt.close(fig)
print(json.dumps(dict(seed=20261201,offset=133,pairs=int(band.sum()),other_pairs=int((~band).sum()),
                      z_display_limit=extent,groups=stats),indent=2))
