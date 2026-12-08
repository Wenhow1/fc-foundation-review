"""CPU engineering check of the bidirectional spatially masked pretext task."""
import os,sys,hashlib
from pathlib import Path
import torch
import numpy as np
from sklearn.decomposition import PCA
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
import dev20_features as f
f.setup_runtime();sys.path.insert(0,str(T))
from v2_train import Clean,dump
from v2_model import inputs
from formal_bn import FormalBN
from fusion_spatial_masks import SpatialMasks
torch.set_num_threads(1);torch.manual_seed(11)
geo=SpatialMasks(D/'geometry.npz')
assert f.digest(D/'geometry.npz')=='ccd6d0623a4cf170211cdf89885d1d1810ebac96f39c2ab5379d433aa36ff031'
geo.main_gate()
data=Clean();data.use_double_holdout('Clean',design=True)
def pair(person):
    return sorted([v for v in data.views(person) if len(v[1]) in (116,246)],key=lambda v:len(v[1]))
def transport(n,m):
    a=geo.arrays['row_A01_'+str(n)].astype(int);b=geo.arrays['row_A01_'+str(m)].astype(int)
    ok=(a>0)&(b>0);weight=np.zeros((m,n))
    np.add.at(weight,(b[ok]-1,a[ok]-1),geo.arrays['support_measure'][ok])
    return torch.from_numpy((weight/np.maximum(weight.sum(1,keepdims=True),1e-30)).astype('float32'))
class Cross(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=FormalBN('full','region');self.merge=torch.nn.Linear(2048,1024)
    def forward(self,views,q,replacement=None,target_only=False):
        nodes=[];edges=[];truth=[]
        for atlas,fc,xyz in views:
            n=len(fc);visible,score=geo.main('A01',n,q);i,j=geo.tri[n]
            mask=torch.ones_like(fc,dtype=torch.bool);mask[i[visible],j[visible]]=False;mask=mask & mask.T
            image=fc if replacement is None else torch.where(mask,torch.full_like(fc,replacement),fc)
            nodes.append(inputs('HCP-YA/'+atlas,image,xyz,mask,None,False));edges.append((i[score],j[score]));truth.append(fc[i[score],j[score]])
        hidden=self.encoder.encode(nodes);pred=[]
        for k in (0,1):
            src=hidden[1-k];dst=hidden[k]
            fused=dst if target_only else self.merge(torch.cat([dst,transport(len(src),len(dst))@src],1))
            i,j=edges[k];u,v=fused[i],fused[j]
            pred.append(self.encoder.decoder(torch.cat([u+v,(u-v).abs(),u*v],1)).flatten())
        return pred,truth
def loss(pred,y):return torch.stack([(a-b).square().mean() for a,b in zip(pred,y)]).mean()
tr=sorted(x for x in data.train if x.startswith('HCP-YA/'));va=sorted(x for x in data.validation if x.startswith('HCP-YA/'))
assert not set(tr)&set(va)
train=pair(tr[0]);val=pair(va[0]);assert [len(x[1]) for x in train]==[116,246]
net=Cross();opt=torch.optim.AdamW(net.parameters(),lr=1e-5)
def state(path):return torch.load(path,map_location='cpu',weights_only=False)
def store(name,value):
    out=D/name;tmp=out.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(out)
for epoch in (1,2):
    if epoch==2:
        ck=state(D/'cross-last.pt');net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);assert ck['epoch']==1
    net.train();opt.zero_grad();pred,y=net(train,epoch);value=loss(pred,y);value.backward();opt.step()
    net.eval()
    with torch.no_grad():
        pred,y=net(val,0);score=float(loss(pred,y))
        for replace in (-.4,.8):
            pert,_=net(val,0,replace)
            assert all(torch.equal(a,b) for a,b in zip(pred,pert))
        alone,_=net(val,0,target_only=True)
    record=dict(epoch=epoch,train=float(value.detach()),validation=score,B_only=float(loss(alone,y)),leakage_max_abs=0.,directions=2)
    dump(D/f'cross-epoch{epoch}.json',record)
    ck=dict(epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict())
    store('cross-last.pt',ck)
    if epoch==1 or score<=best:store('cross-best.pt',ck);best=score
    assert state(D/'cross-best.pt')['epoch']<=epoch
# Engineering-only baselines on the same validation person, quadrant and directed edges.
def vector(views):return np.concatenate([fc.numpy()[geo.tri[len(fc)]] for a,fc,x in views])
xs=np.stack([vector(pair(k)) for k in tr[:72]])
pca=PCA(n_components=64,svd_solver='randomized',random_state=11).fit(xs)
visible=np.concatenate([geo.main('A01',n,0)[0] for n in (116,246)])
y=vector(val);V=pca.components_
latent=np.linalg.lstsq(V[:,visible].T,(y-pca.mean_)[visible],rcond=1e-7)[0]
p=pca.mean_+latent@V;stats=[]
for k,(atlas,fc,xyz) in enumerate(val):
    n=len(fc);src=val[1-k][1].numpy();m=len(src)
    vis,sel=geo.main('A01',n,0);i,j=geo.tri[n];a,b=geo.tri[m]
    ok=np.zeros((m,m));v=geo.main('A01',m,0)[0];ok[a[v],b[v]]=ok[b[v],a[v]]=1
    W=transport(m,n).numpy();den=W@ok@W.T;num=W@(src*ok)@W.T
    start=0 if k==0 else 116*115//2;mu=pca.mean_[start:start+len(i)]
    geometric=np.divide(num[i,j],den[i,j],out=mu.copy(),where=den[i,j]>0)
    stats.append(dict(n=n,PCA64_MSE=float(np.mean((p[start:start+len(i)][sel]-fc.numpy()[i[sel],j[sel]])**2)),geometry_MSE=float(np.mean((geometric[sel]-fc.numpy()[i[sel],j[sel]])**2))))
dump(D/'cross-baselines.json',dict(pca_fit_people=72,validation_people=1,results=stats))
