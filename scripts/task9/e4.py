"""One-layer supervised GraphGPS. CPU, one prespecified inner split to choose LR and stopping epoch."""
from pathlib import Path
import os,sys,json
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
D=Path(__file__).resolve().parent;T=D.parent/'supervised-depth'
sys.path[:0]=[str(T),str(D.parent/'task7-stable')]
from school_depth import Classifier,data,save,link
import dev20_h1 as h
task,mode=sys.argv[1:3];rows,graphs=data(task,False);sites=h.read(D.parent/'task7-stable/sites.private.json')
if task=='adhd':
 sel=[i for i,r in enumerate(rows) if sites[r['key']] in ('PKU','KKI')]
 rows=[rows[i] for i in sel];graphs=[graphs[i] for i in sel]
y=np.array([r['y'] for r in rows]);fold=np.array([r['fold'] for r in rows]);key=np.array([r['key'] for r in rows]);torch.set_num_threads(1)
for k in (range(1) if mode=='smoke' else range(5)):
 tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k);a,b=h.inner_partition(tr,y,key)[0]
 def mini(x):return np.r_[x[y[x]==0][:2],x[y[x]==1][:2]]
 if mode=='smoke':a,b,te=mini(a),mini(b),mini(te);tr=np.r_[a,b]
 out=D/'E4'/mode/task/f'fold{k}';out.mkdir(parents=True,exist_ok=True)
 def fit(lr,xx,vv,end,part):
    d=out/part;d.mkdir(exist_ok=True);last=d/'last.pt';torch.manual_seed(11)
    m=Classifier(1,graphs[0].num_nodes);opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    history=[];weights=torch.tensor(len(xx)/(2*np.bincount(y[xx])),dtype=torch.float32)
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);m.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);history=ck['history'];torch.set_rng_state(ck['rng'])
    def probs(ids):
        m.eval()
        with torch.no_grad():return np.array([float(m(graphs[i]).softmax(-1)[0,1]) for i in ids])
    for e in range(len(history)+1,end+1):
        m.train();order=np.random.default_rng(11+k*100+e).permutation(xx)
        for start in range(0,len(order),4):
            opt.zero_grad();group=order[start:start+4]
            for i in group:
                z=m(graphs[i]);loss=weights[y[i]]*F.cross_entropy(z,torch.tensor([y[i]]));(loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        row=dict(epoch=e,train=h.metrics(y[xx],probs(xx),.5))
        if len(vv):row['validation']=h.metrics(y[vv],probs(vv),.5)
        history.append(row);save(last,dict(model=m.state_dict(),opt=opt.state_dict(),history=history,rng=torch.get_rng_state()),True)
        best=min(history,key=lambda r:r.get('validation',r['train'])['loss'])['epoch']
        if best==e:link(last,d/'best.pt')
        if e%5==0 or e==end or mode=='smoke':link(last,d/f'epoch_{e:03}.pt')
        save(d/'metrics.json',history)
        if len(vv) and mode!='smoke' and e-best>=2:break
    return min(history,key=lambda r:r.get('validation',r['train'])['loss']),probs
 if mode=='smoke':
    fit(.0001,a,b,int(sys.argv[3]),'restore');continue
 if (out/'outer.private.json').exists():continue
 trials=[]
 for lr in (.0001,.0003,.001):
    best,_=fit(lr,a,b,6,'inner-'+str(lr));trials.append((best['validation']['loss'],lr,best['epoch']))
 loss,lr,e=min(trials);_,score=fit(lr,tr,[],e,'refit');p=score(te)
 save(out/'outer.private.json',dict(keys=key[te].tolist(),y=y[te].tolist(),p=p.tolist(),metrics=h.metrics(y[te],p,.5),epoch=e,lr=lr))
