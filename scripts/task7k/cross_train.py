"""Seed-11 J4, HCP cells with registered physical support, shared two-direction objective."""
import os,sys,math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';J=D.parent/'task7-j'
sys.path[:0]=[str(T),str(J)]
import dev20_features as f
smoke=sys.argv[1]=='smoke';device=torch.device('cpu' if smoke else 'cuda')
if str(T).startswith('/root/'):
    f.setup_runtime(cpu_only=smoke)
# The school entry sets the school's data roots and working directory.
sys.path.insert(0,str(T))
from v2_train import Clean,seed,dump
sys.path.insert(0,str(D))
from j4_mask_check import mask_check
from fusion_spatial_masks import SpatialMasks
from formal_bn import FormalBN
from v2_model import inputs
from functools import lru_cache
run_seed=int(os.environ.get('J4_SEED','11'))
torch.set_num_threads(1);torch.manual_seed(run_seed)
geo=SpatialMasks(J/'geometry.npz');geo.main_gate()
assert f.digest(J/'geometry.npz')=='ccd6d0623a4cf170211cdf89885d1d1810ebac96f39c2ab5379d433aa36ff031'
data=Clean();data.use_double_holdout('Clean',design=True)
cohorts={'HCP-YA':'A01','HCP-Aging':'A02'}
tr=[k for k in data.train if k.split('/')[0] in cohorts];va=[k for k in data.validation if k.split('/')[0] in cohorts]
assert not set(tr)&set(va)
@lru_cache(None)
def transport(c,n,m):
    a=geo.arrays[f'row_{c}_{n}'].astype(int);b=geo.arrays[f'row_{c}_{m}'].astype(int)
    v=(a>0)&(b>0);w=np.zeros((m,n))
    np.add.at(w,(b[v]-1,a[v]-1),geo.arrays['support_measure'][v])
    return torch.tensor(w/np.maximum(w.sum(1,keepdims=True),1e-30),device=device,dtype=torch.float)
class Joint(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=FormalBN('full','region');self.merge=nn.Linear(2048,1024)
    def forward(self,key,epoch,replace=None,audit=None):
        ds=key.split('/')[0];c=cohorts[ds];vs=data.views(key);rng=np.random.RandomState(seed(run_seed,key,epoch,'J4'))
        order=rng.choice(len(vs),2,replace=False);q=rng.randint(4);nodes=[];edges=[];target=[]
        for ix in order:
            a,x,xyz=vs[ix];n=len(x);vis,sc=geo.main(c,n,q);i,j=geo.tri[n]
            mask=torch.ones_like(x,dtype=torch.bool);mask[i[vis],j[vis]]=False;mask=mask & mask.T
            nodes.append(inputs(ds+'/'+a,x if replace is None else x.masked_fill(mask,replace),xyz,mask,None,False))
            edges.append(np.stack([i[sc],j[sc]]));target.append(x[i[sc],j[sc]].to(device))
            if audit is not None:
                atlas,profile,g=nodes[-1]
                audit.append(dict(atlas=atlas,profile=profile,x=g.x,edge_index=g.edge_index,
                                  edge_attr=g.edge_attr,pool=g.pool,mask=mask,scored=torch.from_numpy(edges[-1])))
        hs=self.encoder.encode(nodes);pred=[]
        for k in (0,1):
            src,dst=hs[1-k],hs[k];z=self.merge(torch.cat([dst,transport(c,len(src),len(dst))@src],1))
            pieces=[]
            for ij in np.array_split(edges[k],max(1,math.ceil(edges[k].shape[1]/1024)),axis=1):
                u,v=z[ij[0]],z[ij[1]];pieces.append(self.encoder.decoder(torch.cat([u+v,(u-v).abs(),u*v],1)).flatten())
            pred.append(torch.cat(pieces))
        return torch.stack([(p-y).square().mean() for p,y in zip(pred,target)]).mean(),pred
if not smoke:torch.cuda.set_per_process_memory_fraction(.85)
model=Joint().to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
dest=D/('J4' if run_seed==11 else f'J4-s{run_seed}')/sys.argv[1];dest.mkdir(parents=True,exist_ok=True);last=dest/'last.pt'
train=tr[:1] if smoke else tr;valid=va[:1] if smoke else va
limit=int(sys.argv[2]);best=float('inf');hist=[]
if last.exists():
    st=torch.load(last,map_location=device,weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);best=st['best'];hist=st['history'];torch.set_rng_state(st['rng'].cpu())
    if not smoke:torch.cuda.set_rng_state(st['cuda_rng'].cpu())
for e in range(len(hist)+1,limit+1):
    model.train();opt.zero_grad();losses=[]
    for j,i in enumerate(np.random.RandomState(run_seed+e).permutation(len(train))):
        loss,_=model(train[i],e);(loss/min(16,len(train)-16*(j//16))).backward();losses.append(float(loss.detach()))
        if (j+1)%16==0 or j+1==len(train):torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();opt.zero_grad()
    model.eval()
    with torch.no_grad():
        guard=mask_check(model,valid[0])
        if smoke:
            assert all(p.std(unbiased=False)>0 for p in model(valid[0],0)[1])
        dump(dest/f'mask-check-{e:03d}.json',guard)
        score=float(np.mean([float(model(k,0)[0]) for k in valid]))
    assert math.isfinite(score) and np.isfinite(losses).all()
    hist.append(dict(epoch=e,train_mse=float(np.mean(losses)),validation_mse=score,n_train=len(train),n_validation=len(valid),seed=run_seed))
    improve=score<best;best=min(best,score)
    tmp=dest/'ck.tmp';torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,history=hist,rng=torch.get_rng_state(),cuda_rng=None if smoke else torch.cuda.get_rng_state()),tmp);tmp.replace(last)
    for name in (['best.pt'] if improve else [])+([f'epoch_{e:03}.pt'] if smoke or e%5==0 else []):
        os.link(last,tmp);tmp.replace(dest/name)
    dump(dest/'metrics.json',hist)
if limit==(2 if smoke else 20):dump(dest/'done.json',hist[-1])
