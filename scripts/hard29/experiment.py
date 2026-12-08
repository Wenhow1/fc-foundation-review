"""Use the frozen M5 model, update and evaluation. Patch only the membership provider."""
import json
import os
import random
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import runtime23 as rt
import train23 as old
import metrics22
from radius_gate import verified_release
from check23 import same_graph

w = rt.worker
OP = Path(__file__).resolve().parent
RUN = Path(os.environ["FC_MV_RUN"])
M5 = RUN.parent / "task23_fine"
D = rt.DATA
SCALES = ("Yeo7_strict","Yeo17_strict","CAB12","Schaefer100")
N = 4113
source_matrices = rt.arm_matrices

def put(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    w.atomic_json(path,obj)

@lru_cache(None)
def hard(cell, arm):
    entry = w.read(OP/"matrices/index.json")[cell]
    p = OP/"matrices"/entry["file"]
    assert w.sha(p)==entry["sha256"]
    with np.load(p,allow_pickle=False) as z:
        return [torch.from_numpy(z[arm+"_"+s].copy()) for s in SCALES]

@contextmanager
def use(arm):
    def select(cell, model_arm):
        assert model_arm=="M5"
        return hard(cell,arm)
    with ExitStack() as stack:
        if arm!="M5":
            for mod in (rt,old):
                stack.enter_context(patch.object(mod,"arm_matrices",select))
        yield

def data():
    verified_release()
    assert w.sha(D/"receipt.json")=="b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4"
    receipt = w.read(D/"receipt.json")
    for name,h in receipt["files"].items():
        assert w.sha(D/name)==h
    for file,key in [("validation_masks.bin","parent_mask_file"),("validation_masks_index.json","parent_mask_index"),("v2_baselines.private.json","parent_validation_denominators")]:
        assert w.sha(Path("private")/file)==receipt[key]
    rows=w.read(D/"index.private.json")
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="validation"]
    assert (len(train),len(val))==(N,217)
    return train,val

def model():
    m=rt.Model(rt.config("C0"),"M5")
    assert sum(p.numel() for p in m.parameters())==2253697
    return m

def cpu():
    train,_=data()
    checked={}
    models={a:model().eval() for a in ("H1","H2")}
    for r in train:
        ds=r["dataset"]
        atlases=r["atlases"] + (["AAL116sphere"] if "additional" in r else [])
        if all(ds+"/"+a in checked for a in atlases): continue
        for atlas,fc,xyz in w.views(r,D,set()):
            cell=ds+"/"+atlas
            if cell in checked: continue
            mk=w.mask(r,atlas,fc,1)
            ij=mk.triu(1).nonzero().T
            other=fc.clone();other[mk]=-fc[mk]
            assert not torch.equal(other,fc)
            for arm,m in models.items():
                mat=hard(cell,arm)
                for v,soft in zip(mat,source_matrices(cell,"M5")):
                    assert v.shape==soft.shape and ((v==0)|(v==1)).all() and (v.sum(1)<=1).all()
                    assert torch.equal(v.sum(1)>0,soft.sum(1)>0)
                a,b=[rt.prepare(x,mk,xyz,mat,"M5") for x in (fc,other)]
                same_graph(a.fine,b.fine)
                assert torch.equal(a.fine.x[:,-3:],xyz)
                with torch.no_grad():
                    y=m(a,ij)
                    assert torch.equal(y,m(b,ij)) and y.isfinite().all()
                if not checked:
                    (m(a,ij)-fc[tuple(ij)]).square().mean().backward()
                    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
            checked[cell]=len(fc)
    assert len(checked)==26
    put(RUN/"cpu.json",dict(cells=checked,parameters=2253697,invariance_checks=52,backward=["H1","H2"]))

def pilot(arm):
    assert (RUN/"cpu.json").is_file()
    w.configure_gpu()
    train,_=data()
    m=model().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01)
    order=torch.randperm(N,generator=torch.Generator().manual_seed(12)).tolist()
    indices=order[:24]
    # Include the five-view HCP update to cover the widest graph.
    indices.append(next(i for i in order if len(train[i]["atlases"])==5))
    with use(arm):
        t0=time.monotonic()
        for t,i in enumerate(indices,1):
            r=train[i]
            rec=rt.update(m,opt,r,list(w.views(r,D,set())),1,t,.0005)
            assert rec["event"] is None and np.isfinite([rec["loss"],rec["grad_norm_preclip"]]).all()
        torch.cuda.synchronize()
    put(RUN/arm/"pilot.json",dict(steps=t,seconds_per_step=(time.monotonic()-t0)/t,
        reserved_MiB=torch.cuda.max_memory_reserved()/2**20,process_MiB=w.process_mib()))

def v21(m, val, seen, dest):
    active=[]
    def tagged(r, base, checked):
        for a,fc,xyz in w.views(r,base,checked):
            active[:]=[r["dataset"]+"/"+a]
            yield a,fc,xyz
    def graph(fc,mk,t,_):
        return rt.prepare(fc,mk,t["true"],rt.arm_matrices(active[0],"M5"),"M5")
    with patch.object(metrics22,"views",tagged),patch.object(metrics22,"prepare_graph",graph),patch.object(metrics22,"predict",lambda _,g,ij:m(g,ij)):
        return metrics22.internal_eval(m,val,seen,dest)

def seal(last,name):
    path=last.with_name(name);tmp=path.with_suffix(".incoming")
    tmp.unlink(missing_ok=True);os.link(last,tmp);os.replace(tmp,path)

def restore(ck,m,opt):
    m.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
    torch.set_rng_state(ck["torch_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"])
    np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])

def run(arm):
    w.configure_gpu()
    train,val=data()
    cache=w.dev_data();tables=w.coordinates(w.T10)
    for key,hashkey in (("validation","validation_data_sha256"),("second","validation_rest2_sha256")):
        assert len(cache[key])==72 and w.data_digest(cache[key])==w.CONTEXT[hashkey]
    c=rt.config("C0");m=model().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=.01)
    dest=RUN/arm;dest.mkdir(parents=True,exist_ok=True)
    last=dest/"last.pt";hist=[];flags={};best=None;seen=set()
    bind=[arm,w.sha(OP/"matrices/index.json"),w.sha(OP/"protocol.md")]
    replay=arm=="M5";archive=w.read(M5/"aggregate/M5_epochs.json")["history"]
    start_epoch=1
    if last.exists() or replay:
        ck=torch.load(last if last.exists() else M5/"M5/epoch_005.pt",map_location="cpu",weights_only=False)
        expected_binding=bind if last.exists() else [verified_release(),"M5"]
        assert ck["binding"]==expected_binding
        assert ck["config"]==c and ck["step"]==len(ck["history"])*N
        restore(ck,m,opt);hist=ck["history"];flags=ck["flags"];best=ck["best"];start_epoch=len(hist)+1
        if last.exists():
            if len(hist)%5==0:seal(last,f"epoch_{len(hist):03}.pt")
            if hist[-1].get("best_now"):seal(last,"best.pt")
    with use(arm):
        for ep in range(start_epoch,11):
            begin=time.monotonic()
            d=dest/f"e{ep:02}";d.mkdir(exist_ok=True)
            m.train()
            order=torch.randperm(N,generator=torch.Generator().manual_seed(11+ep)).tolist()
            with (dest/f"steps_{ep:02}.jsonl").open("w") as f:
                for pos,idx in enumerate(order,1):
                    r=train[idx];t=(ep-1)*N+pos
                    rec=rt.update(m,opt,r,list(w.views(r,D,seen)),ep,t,c["lr"])
                    if rec["event"]:flags.setdefault(rec["event"],t)
                    if pos%50==0 or pos==N or rec["event"]:
                        f.write(json.dumps(dict(epoch=ep,step=t,**rec))+"\n");f.flush()
                    if pos%200==0:
                        put(dest/"pace.json",dict(epoch=ep,step=t,seconds=(time.monotonic()-begin)*N/pos))
            m.eval()
            # The original HCP evaluator uses ep only to name saved errors.
            scores,att=old.hcp(m,cache,tables,10 if ep in (8,9) else ep,d)
            if ep in (8,9): (d/"e10.private.npy").replace(d/f"e{ep:02}.private.npy")
            v=v21(m,val,seen,d) if ep%5==0 else None
            if replay:
                np.testing.assert_allclose(scores,[archive[ep-1][k] for k in ("REST1","REST2")],rtol=0,atol=1e-7)
                if ep==10:
                    prior=torch.load(M5/"M5/epoch_010.pt",map_location="cpu",weights_only=False)
                    assert all(torch.equal(p.cpu(),prior["model"][k]) for k,p in m.state_dict().items())
                    np.testing.assert_array_equal(np.load(d/"e10.private.npy"),np.load(M5/"M5/e10.private.npy"))
                    for key,entry in v.items():
                        if key=="all" or key.startswith("cell/"):
                            np.testing.assert_allclose(entry["E"],archive[-1]["v21"][key.removeprefix("cell/")]["E"],rtol=0,atol=1e-7)
            if hist and hist[-1]["REST2"]-scores[1]>5:flags.setdefault("drop_gt5",ep)
            if ep==10 and scores[1]<21.76:flags["final_below_PCA"]=True
            better=bool(v and (best is None or v["all"]["MSE"]<best))
            if better:best=v["all"]["MSE"]
            hist.append(dict(epoch=ep,REST1=scores[0],REST2=scores[1],v21=v,attention=att,best_now=better,
                epoch_seconds=time.monotonic()-begin,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
            w.save_state(last,m,opt,c,t,hist,flags,best,bind)
            if ep%5==0:seal(last,f"epoch_{ep:03}.pt")
            if better:seal(last,"best.pt")
            put(RUN/"aggregate"/(arm+"_epochs.json"),dict(history=hist,flags=flags,parameters=2253697))
    put(RUN/"aggregate"/(arm+"_epochs.json"),dict(history=hist,flags=flags,parameters=2253697))
    put(dest/"complete.json",dict(epoch=10,replay_verified=replay))
    if not replay and all((RUN/a/"complete.json").is_file() for a in ("H1","H2")):
        put(RUN/"release_reference.json",dict(completed=["H1","H2"]))

if __name__=="__main__":
    action=sys.argv[1]
    if action=="cpu":cpu()
    elif action=="formal":
        arm=sys.argv[2]
        if not (RUN/arm/"pilot.json").exists():pilot(arm)
        run(arm)
    elif action=="reference":run("M5")
    else:raise ValueError(action)
