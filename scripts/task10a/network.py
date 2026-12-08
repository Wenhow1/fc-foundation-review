"""Task 10a: change only the region-alignment objective of the B11 trainer."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from formal_bn import FormalBN

maps=D.parent/'arch25/slots116/full45'
assert hashlib.sha256((maps/'index.json').read_bytes()).hexdigest()=='b792c57e2426d64f7dc7f9fcf67cdeeb0a984607b90507e8ed75fdb5aaa5b188'
registry=json.loads((maps/'index.json').read_bytes())

@lru_cache(None)
def membership(cell):
    row=registry[cell]
    path=maps/row['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    w=torch.from_numpy(np.load(path)).float()
    assert w.shape[1]==45 and (w>=0).all()
    return w

class NetworkAlign(FormalBN):
    def __init__(self,variant):
        super().__init__('full','region')
        self.variant=variant
        if variant=='N2':
            del self.projector,self.predictor

    def pooled(self,views,hidden,datasets):
        rows=[];ok=[]
        for v,h,ds in zip(views,hidden,datasets):
            w=membership(ds+'/'+v[0]).to(h.device)
            mass=w.sum(0)
            pool=(w/mass.clamp_min(1e-12)).T
            anchor=pool@h
            if self.variant=='N1':
                rows.append(anchor)
            else:
                logits=F.normalize(h,dim=1)@F.normalize(anchor,dim=1).T/.1
                logits=logits+w.clamp_min(1e-8).log()
                logits=logits.masked_fill(mass==0,-torch.inf)
                rows.append(pool@logits.softmax(1))
            ok.append(mass>0)
        return torch.stack(rows),torch.stack(ok)

    def objective(self,examples,weight):
        if self.variant=='N1':
            return super().objective(examples,weight)
        views,edges,targets=zip(*examples)
        h=self.encode(views)
        rec=torch.stack([self.reconstruct(x,i,t) for x,i,t in zip(h,edges,targets)]).mean()
        p,ok=self.pooled(views,h,[v[2].atlas_dataset for v in views])
        shared=ok[::2]&ok[1::2]
        assert shared.any(1).all()
        a,b=[q*shared[:,None,:] for q in (p[::2],p[1::2])]
        a=a/a.sum(-1,keepdim=True).clamp_min(1e-12);b=b/b.sum(-1,keepdim=True).clamp_min(1e-12)
        ce=-.5*((a.detach()*b.clamp_min(1e-12).log()+b.detach()*a.clamp_min(1e-12).log()).sum(-1))
        usage=((a+b)*shared[:,:,None]).sum(1)/(2*shared.sum(1,keepdim=True))
        entropy_penalty=(usage*(usage.clamp_min(1e-12).log()+shared.sum(1,keepdim=True).log())).sum(-1)
        aux=((ce*shared).sum(1)/shared.sum(1)+entropy_penalty).mean()
        return rec+weight*aux,rec,aux,p.detach().masked_fill(~ok[:,:,None],float('nan'))

if __name__=='__main__':
    variant,mode=sys.argv[1:3]
    assert variant in ('N1','N2') and (variant=='N1' or mode=='smoke')
    if mode!='smoke':
        torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))
    src=(T/'v2_train.py').read_text()
    for old,new in [('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)','model=NetworkAlign(variant).to(device)'),
                    ('d=isolated_directory(args,original) if repairing else original',"d=D.parent/'task9/jobs'/variant/args.mode;cfg.update(variant=variant,objective_sha=digest(D/'network.py'))")]:
        assert src.count(old)==1;src=src.replace(old,new)
    sys.argv=[str(T/'v2_train.py'),mode,'--stable','--cohort','design-clean','--arm','full','--seed','11','--batch','16','--decoder','tanh','--through',os.environ.get('THROUGH','20')]
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py')))
