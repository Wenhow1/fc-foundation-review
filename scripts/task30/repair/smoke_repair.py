import tempfile
import numpy as np
import torch
from common import *
from worker import classify,model_factory,forward,get_model
from preflight import data
from report import distribution

def run():
    _,rows,folds,views=data("asd")
    y=np.array([r["y"] for r in rows])
    tr,val,te=[[next(i for i in f if y[i]==c) for c in (0,1)] for f in folds[1:4]]
    small=[views[i] for i in tr+val+te]
    labels=y[tr+val+te]
    def check(round_no,factory):
        encoder=factory(True).eval()
        with torch.no_grad():
            X=np.stack([encoder(v).flatten().numpy() for v in small])
        with tempfile.TemporaryDirectory(dir=PRIVATE) as temp:
            folder=Path(temp)
            p,a=classify("warmft",factory,small,labels,np.arange(4),np.arange(4,6),
                         [(np.arange(2),np.arange(2,4))],folder,"cpu",11,0,folder/"status",True,X)
            assert np.isfinite(p).all() and a["encoder_lr"]<a["head_lr"]
            return a
    info=dict(c5=check(1,model_factory("finetune",11,1)))
    # A synthetic V4 winner exercises the live matrix banks and the new supervised head.
    from multiview23.model23 import Model
    from winner import WinnerEncoder
    banks=FC/"ops/task29/inputs"
    scales=["Yeo7_strict","Yeo17_strict","CAB12","Schaefer100","TianS1","TianS2","TianS3","TianS4","Schaefer200"]
    widths=[7,17,12,100,16,32,50,54,200]
    c=dict(width=512,layers=4,heads=8,seed=11,scale_sizes=widths)
    arrays=[]
    from cohorts import digest
    for i,s in enumerate(scales):
        d=banks/("base" if i<3 else "fine" if i==3 else "extra")
        entry=read(d/"index.json")[small[0][2]]
        p=d/entry["file"]
        assert digest(p)==entry["sha256"]
        with np.load(p,allow_pickle=False) as z:
            arrays.append(torch.from_numpy(z[s].copy()))
    weights=Model(c,"M1",widths).state_dict()
    info["synthetic_v4"]=check(2,lambda pretrained:WinnerEncoder(c,weights,lambda cell:arrays))
    dump(OUTPUT/"repair_smoke.json",info)
if __name__=="__main__":
    torch.set_num_threads(1)
    run()
