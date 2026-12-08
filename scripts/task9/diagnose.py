from pathlib import Path
import sys,collections,numpy as np,torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';sys.path.insert(0,str(T))
from v2_train import Clean,dump,seed
from v2_release import GEOMETRY
from v2_model import geometry
torch.set_num_threads(2);torch.manual_seed(11);phi=torch.nn.Sequential(torch.nn.Linear(491,256),torch.nn.GELU(),torch.nn.Linear(256,512)).eval()
data=Clean();data.use_double_holdout('Clean',design=True)
coords={};features={};cells=collections.defaultdict(list)
with torch.no_grad():
 for who in data.train:
    for a,fc,xyz in data.views(who):
        cell=who.split('/')[0]+'/'+a;alias=GEOMETRY.get(cell,cell)
        if cell not in features:
            W,sizes,*_=geometry(alias);address=torch.cat([xyz]+[v/v.sum(1,keepdim=True).clamp_min(1e-12) for v in W.split(sizes,1)],1)
            features[cell]=phi(address);coords[cell]=xyz.numpy()*100
        g=torch.Generator().manual_seed(seed(11,who,a,'rms'))
        keep=torch.rand(fc.shape,generator=g).triu(1)>.5;keep=(keep|keep.T)&(torch.rand(fc.shape,generator=g)>=.2)
        v=keep*fc;count=keep.sum(1,keepdim=True);mu=v.sum(1,keepdim=True)/count.clamp_min(1)
        q,_=np.triu_indices(len(fc),1);cards=features[cell];p=v.clone();p.fill_diagonal_(1.)
        z=(p@cards)/(1+count);center=(p-mu*keep)@cards/(1+count)
        cells[cell].append([float(v.sum()/keep.sum()),float((v.square().sum()/keep.sum()).sqrt()),float(z.square().mean().sqrt()),float(center.square().mean().sqrt()),float((mu.square().mean()).sqrt())])
 stats={k:dict(n=len(v),mean=np.mean(v,axis=0).tolist()) for k,v in cells.items()}
 vals=np.array([x['mean'] for x in stats.values()]);rho=spearmanr(vals[:,4],vals[:,2]).statistic
 def spread(x):return np.quantile(x,.9)/np.quantile(x,.1)
 # Predefined operational test on cell means; row FC offset must explain both association and attenuation.
 before,after=spread(vals[:,2]),spread(vals[:,3])
 dump(D/'rms.json',dict(fields=['r_mean','r_rms','phi_rms','phi_centered_rms','row_mean_rms'],cells=stats,rho=rho,spread=before,centered_spread=after,mean_explains=bool(rho>=.8 and np.log(after)<=.5*np.log(before))))
 held={'CC200','CC200sphere'};seen=np.concatenate([x for k,x in coords.items() if k.split('/')[1] not in held])
 arrays={k:x for k,x in coords.items() if k.split('/')[1] in held}
 out={k:np.quantile(cdist(x,seen).min(1),[0,.25,.5,.75,1]).tolist() for k,x in arrays.items()}
 cc=next(x for k,x in arrays.items() if k.endswith('/CC200'));sp=next(x for k,x in arrays.items() if k.endswith('/CC200sphere'))
 dump(D/'distance.json',dict(unit='mm',percentiles=[0,25,50,75,100],nearest_seen=out,homologous=np.quantile(np.linalg.norm(cc-sp,axis=1),[0,.25,.5,.75,1]).tolist()))
