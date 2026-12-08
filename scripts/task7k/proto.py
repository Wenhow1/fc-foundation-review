"""K1: masked region-wise swapped prototype predictions."""
import os,sys,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from formal_bn import FormalBN

class K1(FormalBN):
    def __init__(self):
        super().__init__('full','region')
        del self.projector,self.predictor
        self.prototypes=nn.Parameter(torch.randn(16,1024))
    def objective(self,examples,weight):
        views,ij,truth=zip(*examples)
        hs=self.encode(views)
        rec=torch.stack([self.reconstruct(x,i,y) for x,i,y in zip(hs,ij,truth)]).mean()
        pooled,valid=self.pooled(views,hs,[v[2].atlas_dataset for v in views])
        logp=(F.normalize(pooled,dim=-1)@F.normalize(self.prototypes,dim=-1).T/.1).log_softmax(-1)
        probs=logp.exp();a,b=logp[::2],logp[1::2]
        shared=valid[::2]&valid[1::2];assert shared.any(1).all()
        ce=-.5*((a*b.detach().exp()).sum(-1)+(b*a.detach().exp()).sum(-1))
        usage=probs[valid].mean(0)
        # KL to uniform penalizes unused prototypes; common outer weight matches B.
        aux=((ce*shared).sum(1)/shared.sum(1)).mean()+(usage*(usage.log()+math.log(16))).sum()
        return rec+weight*aux,rec,aux,probs.detach().masked_fill(~valid[:,:,None],float('nan'))
if __name__=='__main__':
    if sys.argv[1]!='smoke':
        torch.cuda.set_per_process_memory_fraction(min((int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory,1.))
    src=(T/'v2_train.py').read_text()
    for a,b in [('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)','model=K1().to(device)'),('d=isolated_directory(args,original) if repairing else original',"d=D/('K1' if args.seed==11 else f'K1-s{args.seed}')/args.mode\n    cfg.update(variant='K1',entry_sha=digest(D/'proto.py'))")]:
        assert src.count(a)==1;src=src.replace(a,b)
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py')))
