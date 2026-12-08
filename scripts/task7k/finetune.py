"""B11 fine-tuning, inner selection/refit and untouched outer evaluation."""
import os,sys,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
import dev20_h1 as h
import dev20_features as f
arm,stage=sys.argv[1:3];assert arm in ('F1b','F1c')
smoke=stage=='smoke';device='cpu' if smoke else 'cuda'
school=not str(T).startswith('/root/')
if school:
    from school_e20_readouts import runtime,RUNTIME,TASK6
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    runtime();os.environ['CUDA_VISIBLE_DEVICES']=gpu if not smoke else ''
    f.RUNTIME,f.ORIGINAL=RUNTIME,TASK6;f.MAP_DIR=RUNTIME/'runs/arch25/task5/a0/whole-AAL116-1'
else:f.setup_runtime(cpu_only=smoke)
sys.path.insert(0,str(T))
if not smoke:torch.cuda.set_per_process_memory_fraction(min((int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory,1.))
from formal_bn import FormalBN
from v2_model import inputs,legacy
torch.set_num_threads(1);torch.manual_seed(11)
base=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
job=TASK6/'dev20-heads' if school else base/'development'
if school:base=D/'B11'
sha=f.digest(base/'epoch_020.pt');assert sha=='51454f89dc19351180c03b540a9f6ddc531830f798aca37345db00a9560458db'
initial=torch.load(base/'epoch_020.pt',map_location='cpu',mmap=True,weights_only=False)['model']
class Classifier(nn.Module):
    def __init__(self):
        super().__init__();self.backbone=FormalBN('full','region')
        self.backbone.load_state_dict(initial)
        # Read each native node set into the same 1024-channel classification space.
        self.att=nn.Linear(1024,1);self.head=nn.Linear(1024,2)
    def forward(self,views):
        hs=self.backbone.encode(views)
        z=torch.stack([(self.att(x).softmax(0)*x).sum(0) for x in hs])
        pairs=torch.triu_indices(len(z),len(z),1)
        consistency=(1-F.cosine_similarity(z[pairs[0]],z[pairs[1]])).mean() if pairs.numel() else z.new_zeros(())
        return self.head(z.mean(0)),consistency

def run(task):
    _,rr=h.roster(job,task,False);source,_=f.approved_rows(job,task);sites=h.read(T/'sites.private.json')
    rows=[(r,s) for r,s in zip(rr,source) if task!='adhd' or sites[r['key']] in ('KKI','PKU')]
    keys=np.array([r['key'] for r,s in rows]);fold=np.array([r['fold'] for r,s in rows]);y=np.array([r['y'] for r,s in rows])
    seen=set();dest=D/arm/stage/task;dest.mkdir(parents=True,exist_ok=True)
    def views(i):
        r,s=rows[i];assert r['key']==s['dataset']+'/'+s['id']
        return [inputs(s['dataset']+'/'+a,x,xyz,torch.zeros_like(x,dtype=torch.bool),None,False) for a,x,xyz in legacy.e.w.views(s,legacy.e.DATA,seen)]
    def small(ids,n):return np.concatenate([ids[y[ids]==v][:n] for v in (0,1)])
    for k in range(1 if smoke else 5):
        out=dest/f'fold{k}';out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k)
        a,b=h.inner_partition(tr,y,keys)[0]
        if smoke:a,b,te=small(a,1),small(b,1),small(te,1);tr=np.r_[a,b]
        assert not(set(a)&set(b) or set(tr)&set(te))
        def train(part,fit,val,epochs):
            d=out/part;d.mkdir(exist_ok=True);torch.manual_seed(11)
            m=Classifier().to(device);opt=torch.optim.AdamW([dict(params=m.backbone.parameters(),lr=1e-5),dict(params=list(m.att.parameters())+list(m.head.parameters()),lr=1e-4)],weight_decay=.01)
            wt=torch.tensor(len(fit)/(2*np.bincount(y[fit])),dtype=torch.float,device=device);hist=[];best=float('inf');chosen=0
            for epoch in range(1,epochs+1):
                last=d/'last.pt'
                if last.exists():
                    ck=torch.load(last,map_location=device,weights_only=False)
                    assert ck['sha']==sha and ck['arm']==arm and ck['fit']==keys[fit].tolist()
                    hist=ck['hist'];best=ck['best'];chosen=ck['chosen']
                    if len(hist)>=epoch:continue
                    if part=='inner' and not smoke and len(hist)-chosen>=3:break
                    m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng'].cpu())
                    if device=='cuda':torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
                    del ck
                m.train();opt.zero_grad();order=np.random.default_rng(11+epoch).permutation(fit);values=[]
                for j,i in enumerate(order):
                    logits,cons=m(views(i));label=torch.tensor(y[i],device=device)
                    loss=wt[label]*F.cross_entropy(logits.unsqueeze(0),label[None])+(.1*cons if arm=='F1c' else 0)
                    step_size=min(4,len(order)-(j//4)*4);(loss/step_size).backward()
                    values.append(float(loss.detach()))
                    if (j+1)%4==0 or j+1==len(order):opt.step();opt.zero_grad()
                def evaluate(ids):
                    m.eval();p=[]
                    with torch.no_grad():
                        for i in ids:p.append(float(m(views(i))[0].softmax(0)[1]))
                    return np.array(p)
                trainp=evaluate(fit);row=dict(epoch=epoch,objective=float(np.mean(values)),train=h.metrics(y[fit],trainp,.5))
                if len(val):
                    vp=evaluate(val);row['inner']=h.metrics(y[val],vp,.5)
                    score=float(-np.average(np.log(np.clip(np.where(y[val],vp,1-vp),1e-10,1)),weights=wt.cpu().numpy()[y[val]]))
                else:score=epoch*-1.
                if score<best:best=score;chosen=epoch
                hist.append(row);state=dict(model=m.state_dict(),optimizer=opt.state_dict(),hist=hist,best=best,chosen=chosen,sha=sha,arm=arm,fit=keys[fit].tolist(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None)
                tmp=last.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(last)
                import shutil
                if best==score:
                    saved=d/'best.pt';tmp=saved.with_suffix('.tmp');os.link(last,tmp);tmp.replace(saved)
                if smoke or epoch%5==0 or epoch==epochs:
                    saved=d/f'epoch_{epoch:03}.pt'
                    if not saved.exists():os.link(last,saved)
                h.write(d/'metrics.json',hist)
                if part=='inner' and not smoke and epoch-chosen>=3:break
            laststate=torch.load(d/'last.pt',map_location='cpu',weights_only=False);m.load_state_dict(laststate['model']);return m,laststate['chosen']
        _,chosen=train('inner',a,b,2 if smoke else 15);del _
        model,_=train('refit',tr,[],chosen);model.eval()
        with torch.no_grad():p=np.array([float(model(views(i))[0].softmax(0)[1]) for i in te])
        summary=h.metrics(y[te],p,.5)
        if task=='adhd':
            site=np.array([sites[keys[i]] for i in te]);wins=den=0
            for s in np.unique(site):
                v=site==s;weight=sum(y[te][v]==0)*sum(y[te][v]==1)
                if weight:wins+=weight*roc_auc_score(y[te][v],p[v]);den+=weight
            summary['within_site_AUC']=wins/den if den else None
        h.write(out/'outer.private.json',dict(keys=keys[te].tolist(),y=y[te].tolist(),p=p.tolist(),fold=k))
        h.write(out/'complete.json',dict(chosen=chosen,n=len(te),metrics=summary,sha=sha))
if stage=='measure':
    representatives={}
    for task in ('asd','adhd','ucla'):
        _,rows=h.roster(job,task,False)
        sources,_=f.approved_rows(job,task)
        sites=h.read(T/'sites.private.json')
        for row,src in zip(rows,sources):
            if row['fold']==0 or (task=='adhd' and sites[row['key']] not in ('KKI','PKU')):
                continue
            representatives.setdefault((src['dataset'],tuple(src['atlases'])),src)
    model=Classifier().to(device)
    opt=torch.optim.AdamW(model.parameters())
    for src in representatives.values():
        sample=[inputs(src['dataset']+'/'+a,x,xyz,torch.zeros_like(x,dtype=torch.bool),None,False)
                for a,x,xyz in legacy.e.w.views(src,legacy.e.DATA,set())]
        logits,cons=model(sample)
        (logits.square().mean()+(.1*cons if arm=='F1c' else 0)).backward()
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    path=D/arm/stage
    path.mkdir(parents=True,exist_ok=True)
    h.write(path/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved(),view_groups=len(representatives)))
    sys.exit(0)
for task in (['ucla'] if smoke else ['ucla','adhd','asd']):run(task)
h.write(D/arm/stage/'done.json',dict(seed=11,sha=sha,stage=stage))
