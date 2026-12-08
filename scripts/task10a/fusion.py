"""Frozen B11 native CC200 readout with overlap-masked cross-atlas attention."""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score,log_loss
from sklearn.model_selection import StratifiedShuffleSplit

D=Path(__file__).resolve().parent
H=D.parent/'task7-h'
def read(p):return json.loads(p.read_bytes())
def save(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(p)
def checkpoint(p,obj):
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)

class Head(nn.Module):
    def __init__(self,w,kind):
        super().__init__();self.kind=kind
        self.register_buffer('w',w/w.sum(1,keepdim=True).clamp_min(1e-12))
        self.q=nn.Linear(1024,32,bias=False);self.k=nn.Linear(1024,32,bias=False)
        self.gate=nn.Parameter(torch.zeros(()));self.head=nn.Linear(200*1024,1)
    def combine(self,a,b,available):
        if self.kind=='sum':context=self.w@b;rate=1.
        else:
            score=self.q(a)@self.k(b).transpose(-1,-2)/32**.5
            allowed=self.w>0
            score=(score+self.w.clamp_min(1e-12).log()).masked_fill(~allowed,-torch.inf)
            prob=score.masked_fill(~allowed.any(1)[:,None],0).softmax(-1)*allowed
            context=prob@b;rate=self.gate.tanh()
        return a+rate*available[:,None,None]*context
    def forward(self,a,b,available):return self.head(self.combine(a,b,available).flatten(1)).ravel()

def main():
    mode=sys.argv[2];smoke=mode=='smoke';device='cpu' if smoke else 'cuda'
    if not smoke:torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))
    dest=D.parent/'task9/jobs/FB'/mode;dest.mkdir(parents=True,exist_ok=True)
    src=read(H/'asd.private.json');s1=read(D.parent/'task7-k/S1-asd.private.json')
    keys=src['keys'];y=np.array(src['y']);fold=np.array(src['fold'])
    assert len(keys)==len(set(keys))==718 and src['sha']=='51454f89dc19351180c03b540a9f6ddc531830f798aca37345db00a9560458db'
    order=[s1['keys'].index(k) for k in keys];assert np.array_equal(y,np.array(s1['y'])[order]) and np.array_equal(fold,np.array(s1['fold'])[order])
    file=D.parent/'arch25/task5/a0/whole-AAL116-0/ABIDE-I__CC200.npy'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='9fda405760457c223148c4d39766f95cea586757ebb32d30e39040af29e5ac91'
    w=torch.tensor(np.load(file),dtype=torch.float32,device=device)
    subset=np.arange(718)
    if smoke:subset=np.concatenate([np.flatnonzero((fold==k)&(y==c))[:4] for k in range(5) for c in (0,1)])
    banks=[]
    for atlas in ('CC200','AAL116'):
        banks.append(torch.from_numpy(np.stack([np.load(H/'features'/(hashlib.sha256(keys[i].encode()).hexdigest()+'-'+atlas+'.npz'))['native'] for i in subset])).float())
    y=y[subset];fold=fold[subset];target=torch.tensor(y,dtype=torch.float32,device=device)
    out={};limit=int(os.environ.get('THROUGH',2 if smoke else 20))
    def metrics(ix,p):
        return dict(n=len(ix),auc=roc_auc_score(y[ix],p),acc=float(((p>=.5)==y[ix]).mean()),loss=log_loss(y[ix],p,labels=[0,1]))
    for kind in (['FB'] if smoke or mode=='measure' else ['FB','sum']):
        oof=np.zeros(len(y))
        for k in range(1 if smoke or mode=='measure' else 5):
            tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k)
            inner,val=next(StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=11+k).split(tr,y[tr]))
            train,valid=tr[inner],tr[val]
            assert not set(tr)&set(te)
            torch.manual_seed(11+k);model=Head(w,kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            ck=dest/f'{kind}-{k}-last.pt';best=dest/f'{kind}-{k}-best.pt';hist=[]
            with torch.no_grad():
                if kind=='FB':
                    a0,b0=[bank[:1].to(device) for bank in banks]
                    torch.testing.assert_close(model.combine(a0,b0,torch.ones(1,device=device)),a0,atol=0,rtol=0)
            if ck.exists():
                st=torch.load(ck,map_location=device,weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);hist=st['history']
            def values(ix,train_flag=False,rng=None):
                a,b=[bank[ix].to(device) for bank in banks];on=torch.ones(len(ix),device=device)
                if train_flag:on=torch.tensor(rng.random(len(ix))>=.25,device=device)
                return model(a,b,on)
            def prob(ix):
                model.eval()
                with torch.no_grad():return torch.cat([values(ix[j:j+8]).sigmoid() for j in range(0,len(ix),8)]).cpu().numpy().astype(float)
            for e in range(len(hist)+1,limit+1):
                start=time.perf_counter();model.train();rng=np.random.default_rng(11000+k*100+e)
                ix=rng.permutation(train)
                for j in range(0,len(ix),8):
                    idx=ix[j:j+8];opt.zero_grad();logits=values(idx,True,rng)
                    loss=nn.functional.binary_cross_entropy_with_logits(logits,target[idx],pos_weight=torch.tensor(sum(y[train]==0)/sum(y[train]==1),dtype=torch.float32,device=device));loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                    if mode=='measure':
                        torch.cuda.synchronize();save(dest/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved(),batch=len(idx)));return
                row=dict(epoch=e,train=metrics(train,prob(train)),valid=metrics(valid,prob(valid)),seconds=time.perf_counter()-start,gate=float(model.gate.detach()))
                hist.append(row);state=dict(model=model.state_dict(),optimizer=opt.state_dict(),history=hist)
                checkpoint(ck,state)
                if row['valid']['loss']==min(t['valid']['loss'] for t in hist):checkpoint(best,state)
                if smoke or e%5==0:checkpoint(dest/f'{kind}-{k}-epoch_{e:03}.pt',state)
                save(dest/f'{kind}-{k}-metrics.json',hist)
            if smoke:
                a,b=[bank[:2].to(device) for bank in banks]
                with torch.no_grad():
                    torch.testing.assert_close(model.combine(a,b,torch.zeros(2,device=device)),a,rtol=0,atol=0)
                    for roi in (0,199):
                        other=b.clone();other[:,w[roi]==0]+=5
                        torch.testing.assert_close(model.combine(a,b,torch.ones(2,device=device))[:,roi],model.combine(a,other,torch.ones(2,device=device))[:,roi],rtol=0,atol=0)
                    assert hist[-1]['gate']!=0 and torch.isfinite(values(valid)).all()
                if limit==2:
                    for path in [ck,best,*dest.glob('FB-0-epoch_*.pt')]:
                        st=torch.load(path,map_location='cpu',weights_only=False);assert st['optimizer']['state'] and st['model']
                    assert len(hist)==2 and read(dest/'FB-0-metrics.json')==hist
                    save(dest/'restore-verified.json',dict(epochs=2,n=len(y),overlap_edges=int((w>0).sum()),empty_primary=int((w.sum(1)==0).sum()),history=hist))
                return
            # Inner validation fixes the epoch count; give all comparators the full outer-training cohort.
            selected=int(np.argmin([r['valid']['loss'] for r in hist]))+1
            torch.manual_seed(11+k);model=Head(w,kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            refit=dest/f'{kind}-{k}-refit.pt';refhist=[]
            if refit.exists():
                st=torch.load(refit,map_location=device,weights_only=False);assert st['selected']==selected
                model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);refhist=st['history']
            for epoch in range(len(refhist)+1,selected+1):
                model.train();rng=np.random.default_rng(11000+k*100+epoch);ix=rng.permutation(tr)
                for j in range(0,len(ix),8):
                    idx=ix[j:j+8];opt.zero_grad();z=values(idx,True,rng)
                    ratio=z.new_tensor(sum(y[tr]==0)/sum(y[tr]==1));loss=nn.functional.binary_cross_entropy_with_logits(z,target[idx],pos_weight=ratio)
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
                refhist.append(dict(epoch=epoch,train=metrics(tr,prob(tr))))
                checkpoint(refit,dict(model=model.state_dict(),optimizer=opt.state_dict(),selected=selected,history=refhist))
                save(dest/f'{kind}-{k}-refit.json',refhist)
            oof[te]=prob(te)
        out[kind]=oof
    out.update(single=np.asarray(src['prob']['native/CC200']),S1=np.asarray(s1['pred'])[order])
    save(dest/'predictions.private.json',dict(keys=keys,y=y.tolist(),fold=fold.tolist(),pred={k:p.tolist() for k,p in out.items()}))
    scores={k:float(np.mean([roc_auc_score(y[fold==i],p[fold==i]) for i in range(5)])) for k,p in out.items()}
    from scipy.stats import rankdata
    rng=np.random.default_rng(11);draws={k:np.zeros(2000) for k in out}
    for i in range(5):
        neg=np.flatnonzero((fold==i)&(y==0));pos=np.flatnonzero((fold==i)&(y==1))
        ix=np.c_[rng.choice(neg,(2000,len(neg))),rng.choice(pos,(2000,len(pos)))]
        for k,p in out.items():draws[k]+=(rankdata(p[ix],axis=1)[:,len(neg):].sum(1)-len(pos)*(len(pos)+1)/2)/(5*len(neg)*len(pos))
    save(dest/'done.json',dict(n=len(y),auc=scores,acc={k:np.mean([((p[fold==i]>=.5)==y[fold==i]).mean() for i in range(5)]) for k,p in out.items()},FB_delta={k:[scores['FB']-scores[k],*np.quantile(draws['FB']-draws[k],[.025,.975])] for k in ('single','S1','sum')}))
if __name__=='__main__':main()
