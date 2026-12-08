"""Task 25 one-factor arms using Task 19's signed inputs, masks, optimizer and restore."""
import json,sys
from collections import Counter
from pathlib import Path
Q=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
import train_abcd19 as trainer
from train14 import single_layer
from v2_model import V2,torch,nn,F
from task22.registry import MODEL
from external16.protocol import write

D1='D1-row25'
Y0='Y0-noYale25'
Y1='Y1-noYaleABCD25'
class RowModel(V2):
    def __init__(self):
        super().__init__('noSim')
        self.layers=self.layers[:1];self.norms=self.norms[:1]
        self.decoder=nn.Sequential(nn.Linear(1024,1024),nn.GELU())
        self.rows=nn.ModuleDict({a:nn.Linear(1024,p.in_features) for a,p in self.profiles.items()})
    def encode(self,views):
        hs=super().encode(views)
        for h,v in zip(hs,views):h.fc_atlas=v[0]
        return hs
    def raw_edges(self,h,ij,atlas):
        matrix=self.rows[atlas](self.decoder(h))
        return (matrix[ij[0],ij[1]]+matrix[ij[1],ij[0]])*.5
    def reconstruct(self,h,ij,target):
        return F.mse_loss(self.raw_edges(h,ij,h.fc_atlas).tanh(),target.to(h.device))

def probe(self,model):
    state=model.training;model.eval()
    with torch.inference_mode(False),torch.enable_grad():
        h=model.encode([self.view])[0].detach().requires_grad_()
        atlas=self.view[0]
        raw=model.raw_edges(h,self.pairs,atlas);p=raw.tanh()
        y=self.targets.to(p.device)
        loss=F.mse_loss(p,y)
        gh,gd=torch.autograd.grad(loss,(h,model.rows[atlas].weight))
        sd=float(p.std(unbiased=False))
        out=dict(mse=float(loss),prediction_sd=sd,target_sd=float(y.std(unbiased=False)),prediction_min=float(p.min()),prediction_max=float(p.max()),prediction_mean=float(p.mean()),preactivation_min=float(raw.min()),preactivation_max=float(raw.max()),preactivation_sd=float(raw.std(unbiased=False)),decoder_grad_norm=float(gd.norm()),hidden_grad_norm=float(gh.norm()),saturation_fraction=float((p.abs()==1).float().mean()),near_saturation_fraction=float((p.abs()>=.999999).float().mean()),outside_fraction=0.,output='tanh')
        out['finite']=all(__import__('math').isfinite(v) for v in out.values() if isinstance(v,float))
    model.train(state)
    return out

@torch.no_grad()
def evaluate(model,data,keys):
    model.eval()
    mse=[]
    for k in keys:
        vals=[]
        for view in data.views(k):
            g,ij,t=data.example(k,view,0,0,model.arm,True)
            h=model.encode([g])[0]
            vals.append(float((model.raw_edges(h,ij,g[0]).tanh().double()-t.to(h.device)).square().mean()))
        mse.append(sum(vals)/len(vals))
    mean=sum(mse)/len(mse)
    return dict(val_recon=mean,clipped_mse=mean,outside_fraction=0.)

def run(tag,mode):
    spec=dict(cohort='design-abcd' if tag==Y1 else 'design-clean',people={Y0:3328,Y1:12420,D1:3717}[tag],total=4660,warm=233)
    trainer.ARMS[tag]=spec
    original=trainer.batches
    if tag==D1:
        import stable_guard,repair_probe
        trainer.single_layer=RowModel
        stable_guard.evaluate=evaluate
        repair_probe.FixedTrainingProbe.measure=probe
    elif tag not in (Y0,Y1):
        raise ValueError(tag)
    def schedule(keys,cfg,stage):
        if stage!='train':return original(keys,cfg,stage)
        cohort=[k for k in keys if tag==D1 or k.split('/')[0]!='YaleNeuroConnect']
        if tag!=D1:assert len(keys)-len(cohort)==389
        if tag==Y0:
            # Consecutive shuffled passes, distinct within each minibatch, 3717 exposures per window.
            order=[];seen=Counter();windows=[];cycle=0
            for epoch in range(1,21):
                window=[]
                for size in [16]*232+[5]:
                    batch=[]
                    while len(batch)<size:
                        if not order:
                            cycle+=1
                            order=list(trainer.np.random.RandomState(11+cycle).permutation(cohort))
                        j=next(j for j,k in enumerate(order) if k not in batch)
                        batch.append(str(order.pop(j)))
                    seen.update(batch);window.append((batch,epoch))
                windows.append(window)
        else:
            windows=original(cohort,dict(cfg,people=len(cohort)),stage)
            seen=Counter(k for block in windows for batch,_ in block for k in batch)
        assert sum(map(len,windows))==4660 and set(seen)==set(cohort)
        write(Q/'jobs'/tag/'train/roster-exposures.private.json',dict(seen))
        return windows
    trainer.batches=schedule
    trainer.main.__globals__["__name__"]="__main__"
    trainer.main()

if __name__=='__main__':run(*sys.argv[1:3])
