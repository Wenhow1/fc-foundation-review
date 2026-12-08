"""Residual targets and matched CPU/accelerator model entry for task 7."""
import hashlib,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from v2_train import Clean,digest,dump
from formal_bn import FormalBN
from repair_probe import FixedTrainingProbe

class Bilinear(nn.Module):
    def __init__(self):
        super().__init__();self.projection=nn.Linear(1024,256,bias=False)
        self.d=nn.Parameter(torch.empty(256).uniform_(-.06,.06));self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,u,v):
        return (self.projection(u)*self.projection(v)*self.d).sum(-1)+self.bias

class ResidualModel(FormalBN):
    def __init__(self,variant):
        super().__init__('full','region')
        if variant=='R1':self.decoder[-1]=nn.Identity()
        else:self.decoder=Bilinear()
    def predict(self,h,ij):
        u,v=h[ij[0]],h[ij[1]]
        if isinstance(self.decoder,Bilinear):return self.decoder(u,v)
        return self.decoder(torch.cat([u+v,(u-v).abs(),u*v],1)).flatten()
    def reconstruct(self,h,ij,target):
        from torch.utils.checkpoint import checkpoint
        def chunk(h,i,y):return (self.predict(h,i)-y).square().sum()
        total=h.new_zeros(())
        for i,y in zip(ij.to(h.device).split(2048,1),target.to(h.device).split(2048)):
            total=total+(checkpoint(chunk,h,i,y,use_reentrant=False) if self.training else chunk(h,i,y))
        return total/len(target)

class Probe(FixedTrainingProbe):
    @torch.no_grad()
    def measure(self,model):
        model.eval();h=model.encode([self.view])[0];p=model.predict(h,self.pairs.to(h.device))
        model.train()
        return dict(finite=bool(p.isfinite().all()),prediction_sd=float(p.std(unbiased=False)),mse=float((p-self.targets.to(h.device)).square().mean()))

@torch.no_grad()
def validate_res(model,data,keys):
    model.eval();ms=[];baseline=[]
    for key in keys:
        per=[];ref=[]
        for view in data.views(key):
            g,ij,y=data.example(key,view,0,0,'full',True)
            h=model.encode([g])[0];mse=model.reconstruct(h,ij,y)
            per.append(float(mse));ref.append(float(y.square().mean()))
        ms.append(np.mean(per));baseline.append(np.mean(ref))
    return dict(val_recon=float(np.mean(ms)),individual_E=float(1-np.mean(ms)/np.mean(baseline)))

def means(path,people,data):
    assert len(set(people))==len(people) and set(people)<=set(data.train) and not set(people)&set(data.validation)
    roster=hashlib.sha256('\n'.join(sorted(people)).encode()).hexdigest()
    if not path.exists():
        sums={};counts={}
        for k in people:
            for atlas,fc,xyz in data.views(k):
                if atlas not in sums:sums[atlas]=np.zeros(fc.shape,np.float64);counts[atlas]=0
                sums[atlas]+=fc.numpy();counts[atlas]+=1
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as fp:np.savez(fp,roster=roster,**{a:(x/counts[a]).astype('float32') for a,x in sums.items()})
        tmp.replace(path);dump(path.with_suffix('.json'),dict(people=len(people),roster=roster,counts=counts,sha256=digest(path)))
    with np.load(path) as z:
        assert str(z['roster'])==roster
        return {a:torch.from_numpy(z[a]) for a in z.files if a!='roster'}

def main():
    import json,fcntl
    variant=os.environ['J_VARIANT'];assert variant in ('R1','R2')
    smoke=sys.argv[1]=='smoke'
    data=Clean();data.use_double_holdout('Clean',design=True)
    if smoke:
        # Cover the formal smoke training and validation atlas set, using training sources only.
        people=[]
        for dataset in sorted({k.split('/')[0] for k in data.train}):
            people.extend([k for k in data.train if k.split('/')[0]==dataset][:16])
    else:
        approved=json.loads((D/'approved-mean.private.json').read_text());people=approved['people']
        assert len(people)==approved['expected_n'] and approved['expected_n'] in (3526,3717)
    meanpath=D/('smoke-means.npz' if smoke else 'formal-means.npz')
    with meanpath.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);mu=means(meanpath,people,data)
    original=Clean.example
    def centered(self,key,view,*args,**kw):
        g,ij,y=original(self,key,view,*args,**kw)
        return g,ij,y-mu[view[0]][tuple(ij)]
    src=(T/'v2_train.py').read_text()
    def replace(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    replace('@torch.no_grad()\ndef validate(model,data,keys):','Clean.example=centered\n\n@torch.no_grad()\ndef validate(model,data,keys):')
    replace('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)','model = ResidualModel(variant).to(device)')
    replace("if (args.stable and args.decoder=='linear') or", "if False or")
    replace('from stable_guard import evaluate, halt','from stable_guard import halt\n        evaluate=validate_res')
    replace('probe=FixedTrainingProbe(data)','probe=Probe(data)')
    replace('d=isolated_directory(args,original) if repairing else original',"d=D/(variant+'-'+os.environ['TASK9_SEED'])/(args.mode+'-residual-v2')\n    cfg.update(variant=variant,mean_sha=digest(meanpath),entry_sha=digest(D/'residual.py'))")
    replace("if score>.05 and history and history[-1]['val_recon']>.05:", "if len(history)>=2 and min(score,history[-1]['val_recon'])>2*history[0]['val_recon']:")
    replace('two consecutive validation MSEs above 0.05','two consecutive validation MSEs above twice E1')
    replace("if (args.stable and args.mode=='train' and args.decoder=='linear' and args.arm=='full' and","if (False and")
    if not smoke:
        budget=int(os.environ['V2_GPU_BUDGET_MIB']);torch.cuda.set_per_process_memory_fraction(min((budget-1024)*2**20/torch.cuda.get_device_properties(0).total_memory,1.))
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py'),__name__='__main__',variant=variant,meanpath=meanpath,centered=centered))
if __name__=='__main__':main()
