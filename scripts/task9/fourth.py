"""Optional E1: identical spatial targets, frozen B11 and equal-capacity auxiliary branches."""
from pathlib import Path
import sys,os
import torch,numpy as np
from torch import nn
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
import dev20_features as f
tag,mode=sys.argv[1:3];gpu=mode!='smoke';f.setup_runtime(cpu_only=not gpu);sys.path.insert(0,str(T))
device='cuda' if gpu else 'cpu';torch.set_num_threads(1)
if gpu:torch.cuda.set_per_process_memory_fraction((int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory)
from formal_bn import FormalBN
from v2_model import geometry,inputs
from v2_train import Clean,seed
import dev20_h1 as h
sys.path.insert(0,str(T.parents[1]/'ops/task31'))
from features import masks,cross_statistics
from functools import lru_cache
G=T.parents[1]/'ops/task31';support=h.read(G/'support.json');O=np.load(G/'direct.npz')
assert f.digest(G/'direct.npz')=='9a3e91c21252634bb8eba78eac57e00e4a102220956190c0ece64922e5740971'
data=Clean();data.use_double_holdout('Clean',design=True)
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
atlas_keys=lambda k:[k.split('/')[0]+'/'+a for a in data.rows[k]['atlases']]
def admissible(k):
 cells=atlas_keys(k)
 return len(cells)>1 and all(c in support for c in cells) and all(a+'|'+b in O for a in cells for b in cells if a!=b)
tr=[k for k in data.train if admissible(k)];val=[k for k in data.validation if admissible(k)]
dest=D/'jobs/E1'/mode;dest.mkdir(parents=True,exist_ok=True)
@lru_cache(None)
def mask(cell,q):return masks(np.array(support[cell],bool),q)
class Fourth(nn.Module):
 def __init__(self):
    super().__init__();self.b=FormalBN('full','region');self.b.load_state_dict(torch.load(base/'epoch_020.pt',map_location='cpu',mmap=True,weights_only=False)['model']);self.b.eval().requires_grad_(False)
    self.side=nn.Linear(1465,496);self.alpha=nn.Parameter(torch.zeros(()))
 def forward(self,ds,v,u,q,condition,replacement=None):
    a,x,xyz=v;b,xf,coord=u;A=ds+'/'+a;B=ds+'/'+b;vis,sc=mask(A,q);vm,_=mask(B,q)
    if condition=='self':W=np.eye(len(x));xf=x;vm=vis;B=A
    else:W=O[A+'|'+B]
    raw=xf.numpy();local=x
    if replacement is not None:raw=np.where(vm,raw,replacement);local=local.masked_fill(torch.from_numpy(~vis),replacement)
    extra=cross_statistics(len(x),[(W,raw,vm,geometry(B)[0].numpy())],488)
    v=inputs(A,local,xyz,torch.from_numpy(~vis),None,False)
    side=self.alpha*self.side(torch.tensor(extra,device=device))
    handle=self.b.network.register_forward_hook(lambda module,args,out:out+side)
    try:z=self.b.encode([v])[0]
    finally:handle.remove()
    i,j=np.where(np.triu(sc,1));out=[]
    for sl in range(0,len(i),1024):
        left,right=z[i[sl:sl+1024]],z[j[sl:sl+1024]]
        out.append(self.b.decoder(torch.cat((left+right,(left-right).abs(),left*right),1)).flatten())
    return torch.cat(out),i,j
def pair(k,ep):
 views={v[0]:v for v in data.views(k)};names=sorted(set(views)&{c.split('/')[1] for c in atlas_keys(k)});rng=np.random.RandomState(seed(11,k,ep,'fourth'));i,j=rng.choice(len(names),2,replace=False)
 return views[names[i]],views[names[j]],rng.randint(4)
if mode=='measure':
 # Worst-case valid pair under this branch including a backward pass and optimizer buffers.
 tr=[max(tr,key=lambda k:max(len(geometry(c)[0]) for c in atlas_keys(k)))];val=tr
if mode=='smoke':tr=tr[:2];val=val[:1]
for cond in ('own','self'):
 torch.manual_seed(11);model=Fourth().to(device);opt=torch.optim.AdamW([*model.side.parameters(),model.alpha],lr=.00025,weight_decay=.01)
 d=dest/cond;d.mkdir(exist_ok=True);last=d/'last.pt';hist=[]
 for ep in range(1,(2 if mode=='smoke' else 4)+1):
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=False);hist=ck['hist']
        if len(hist)>=ep:continue
        model.load_state_dict(ck['model'],strict=False);opt.load_state_dict(ck['opt'])
    losses=[]
    for ix in np.random.RandomState(11+ep).permutation(len(tr)):
        k=tr[ix];v,u,q=pair(k,ep)
        if mode=='measure':v,u=sorted(data.views(k),key=lambda x:-len(x[1]))[:2]
        opt.zero_grad();p,i,j=model(k.split('/')[0],v,u,q,cond);loss=(p-v[1][i,j].to(device)).square().mean();loss.backward();opt.step();losses.append(float(loss.detach()))
        if mode=='measure':
            torch.cuda.synchronize();h.write(dest/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved()));sys.exit()
    scores=[]
    with torch.inference_mode():
        for k in val:
            v,u,q=pair(k,0);p,i,j=model(k.split('/')[0],v,u,q,cond);scores.append(float((p-v[1][i,j].to(device)).square().mean()))
            if k==val[0]:
                for replacement in (-.4,.8):
                    changed,_,_=model(k.split('/')[0],v,u,q,cond,replacement);torch.testing.assert_close(p,changed,atol=0,rtol=0)
    hist.append(dict(epoch=ep,train=np.mean(losses),validation=np.mean(scores)))
    tmp=d/'state.tmp';torch.save(dict(model={k:v for k,v in model.state_dict().items() if not k.startswith('b.')},opt=opt.state_dict(),hist=hist),tmp);tmp.replace(last)
    for label in ([f'epoch{ep}']+(['best'] if hist[-1]['validation']==min(r['validation'] for r in hist) else [])):
        q=d/(label+'.pt');q.unlink(missing_ok=True);os.link(last,q)
    h.write(d/'metrics.json',hist)
 if mode=='train':
    # Same persons and scored REST2 edges for own, capacity control, and within-cohort derangement.
    import design_rest2_72 as reg
    from hcp_coordinate_holdout import FAMILIES
    first,second,coords,_,_,_=reg.inputs_and_reference(archive_root=T.parents[1]/'data',roster_root=T.parent/'task6/split-design')
    out=[]
    with torch.inference_mode():
        for i,(person,rescan) in enumerate(zip(first,second)):
            ds='HCP-Aging';views=person['views'];other=first[(i+1)%len(first)];mse=[]
            for v,w in zip(views,rescan['views']):
                n=len(v['fc']);a=FAMILIES[n];u=next(x for x in views if len(x['fc'])!=n);b=FAMILIES[len(u['fc'])];A=(a,v['fc'],coords['A02',n]['true'])
                row=[]
                for source in (u,next(x for x in other['views'] if len(x['fc'])==len(u['fc']))):
                    p,ii,jj=model(ds,A,(b,source['fc'],coords['A02',len(source['fc'])]['true']),i%4,cond)
                    row.append(float((p-w['fc'][ii,jj].to(device)).square().mean()))
                mse.append(row)
            out.append(np.mean(mse,0).tolist())
    h.write(d/'rest.private.json',out);h.write(d/'rest.json',dict(n=len(out),rest2_mse_own=np.mean(out,axis=0)[0],rest2_mse_mismatch=np.mean(out,axis=0)[1]))
h.write(dest/'done.json',dict(n_train=len(tr),n_validation=len(val),conditional='exploratory'))
