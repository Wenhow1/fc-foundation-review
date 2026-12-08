import os,sys,tempfile,json
from pathlib import Path
import numpy as np
import torch
from common import *
from worker import classify,model_factory,data
from report import distribution
from full_cpu import bootstrap
from winner import factory as load_winner
from multiview23.model23 import Model,prepare
from cohorts import digest
from inputs import SelfPairReadout
torch.set_num_threads(1)
r={}
spec,rows,folds,views=data("asd")
real_y=np.array([x["y"] for x in rows])
# Entire integration check stays within outer training; pseudo-test is also outer-training data.
blocks=[]
for part in folds[1:4]:
    blocks.append(np.array([next(i for i in part if real_y[i]==c) for c in (0,1)]))
train,val,test=blocks
with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
    for method in ("finetune","scratch"):
        p,params=classify(method,model_factory(method,11,1),views,real_y,np.r_[train,val],test,[(train,val)],Path(tmp)/method,'cpu',11,0,Path(tmp)/'progress',True)
        assert np.isfinite(p).all() and params['encoder_lr']<params['head_lr']
        r[method]=params
    root=Path(tmp)
    # Test all four possible winner architectures with the task-29 live banks; only synthetic weights.
    from model23 import Model as M
    sys.modules.pop("worker",None)
    sys.path.insert(0,str(FC/"ops/task21"))
    from engine import specification, BANKS,graph
    for arm in ('V1','V2','V3','V4'):
        c=specification(arm,11)
        native=M(c,'M1',c['scale_sizes'])
        path=root/'synthetic.pt'
        torch.save(dict(model=native.state_dict(),config=c,step=82260,history=[0]*20),path)
        sources={}
        for s in c['scales']:
            bank='base' if s in ('Yeo7_strict','Yeo17_strict','CAB12') else 'fine' if s=='Schaefer100' else 'extra'
            p=BANKS[bank]/'index.json'
            sources[s]=dict(index=str(p),sha256=digest(p),key=s,root=str(p.parent))
        h=root/'winner.json'
        dump(h,dict(checkpoint=str(path),sha256=digest(path),winner=arm,seed=11,epoch=20,config=c,scale_names=c['scales'],matrices=sources))
        fc,xyz,cell=views[train[0]]
        with torch.no_grad():
            g=graph(c,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
            idx=torch.arange(len(fc)).expand(2,-1)
            native.encoder.decoder=SelfPairReadout()
            expected=native.eval()(g,idx).reshape(len(fc),512)
            got=load_winner(h)(True).eval()((fc,xyz,cell))
            torch.testing.assert_close(got,expected,rtol=0,atol=0)
        r[arm]='exact CPU node parity with task 29'
y=np.array([0,1]*15)
p=np.random.default_rng(1).integers(0,10,(len(y),2)).astype(float)
point,samples=distribution(y,p)
old=bootstrap(y,p)
for i,key in enumerate(['AUROC','balanced_accuracy']):
    np.testing.assert_allclose([point[i],*np.quantile(samples[:,i],[.025,.975])],[old[key][k] for k in ('estimate','low','high')],atol=1e-12,rtol=0)
assert np.max(abs(samples-distribution(y,p)[1]))==0
r['paired_bootstrap']='point/CI parity with task 24 and zero self-difference'
dump(OUTPUT/'integration_cpu.json',r)
