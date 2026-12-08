"""Screen the fixed 59-domain knowledge branch on task 38's X0 sampling schedule."""
import argparse
import json
import os
import random
import sys
import resource
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if os.environ.get("TASK38_OPS"):
    sys.path.insert(0, os.environ["TASK38_OPS"])
import train38 as x0
from audit import decode, train_rows
from knowledge import Bank, Knowledge, sha, target

e = x0.e
ROOT = Path(os.environ["TASK39_ROOT"])
BANK = ROOT / "bank"
ARMS = ("K1","K1P","K1r","K1-f","K1-a")


class Model(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.base = x0.Net("X0")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(39)
            self.module = Knowledge(256,Bank(BANK,arm),arm)

    @property
    def encoder(self):
        return self.base.model.encoder

    def states(self, fine, cell, membership):
        h,_ = self.base.encode(self.base.model,fine,membership)
        return h,self.module.nodes(h,cell)

    def forward(self, views, edges):
        cell = views.fine.task39_cell
        _,nodes = self.states(views.fine,cell,self.module.bank.weights(cell))
        return decode(self.base.model,nodes,edges)


def scan_bank():
    for folder in (e.FC/"runs/task37/private", e.FC/"data/task37_fusion/private"):
        p = folder / "scans.json"
        if p.is_file() and sha(p) == "b6f4db062294dfd6545c4e0e006305248527eb49dc1cbdeaeefa569b9f653ffa":
            return folder,json.loads(p.read_text())["people"]
    raise ValueError("Missing signed same-scan table for X0")


def items(batch, epoch, folder, manifest, seen, device):
    for person,chosen in batch:
        rec = manifest.get(person["dataset"]+"/"+person["id"],{})
        extra = {}
        if "file" in rec:
            path = folder / rec["file"]
            assert sha(path) == rec["sha256"]
            with np.load(path) as z:
                extra = {a:torch.from_numpy(z[a]) for a in chosen if a in z}
        views = {a:(extra.get(a,fc),xyz) for a,fc,xyz in e.w.views(person,e.DATA,seen) if a in chosen}
        for atlas in chosen:
            fc,xyz = views[atlas]
            cell = person["dataset"]+"/"+atlas
            mask = e.w.mask(person,atlas,fc,epoch)
            edges = mask.triu(1).nonzero().T
            graph = x0.prepare(fc,mask,xyz,[e.membership(cell,s,False) for s in e.B],"M5").fine
            common = torch.cat([e.membership(cell,s,False) for s in ("Schaefer100","TianS1")],1)
            yield cell,graph.to(device),common.to(device),edges.to(device),fc[tuple(edges)].to(device)


def worst_batch(groups, bank):
    import itertools
    candidates = []
    for ds,rows in groups.items():
        pairs = {}
        for r in rows:
            for pair in itertools.combinations(sorted(r["atlases"]),2):
                pairs.setdefault(pair,[]).append(r)
        for pair,people in pairs.items():
            if len(people) >= 4:
                sizes = sorted([len(bank.weights(ds+"/"+a)) for a in pair],reverse=True)
                candidates.append((sizes,ds,pair,people[:4]))
    sizes,ds,pair,rows = max(candidates,key=lambda v: (v[0],v[1]))
    return [(r,pair) for r in rows],dict(dataset=ds,atlases=pair,nodes=sizes)


def step(net,opt,views,lf,lc,parity=False):
    opt.zero_grad(set_to_none=True)
    recs,funcs = [],[]
    checked = 0
    for cell,g,m,edges,y in views:
        rng = torch.get_rng_state() if parity else None
        h,post = net.states(g,cell,m)
        pred = decode(net.base.model,post,edges)
        rec = F.mse_loss(pred,y)
        if parity:
            with torch.random.fork_rng(devices=[]),torch.no_grad():
                torch.set_rng_state(rng)
                # Reference is the actual X0 forward, including its own decoder.
                with patch.object(net.base.model.encoder.decoder,"forward",wraps=net.base.model.encoder.decoder.forward) as hook:
                    captured = []
                    handle = net.base.model.encoder.decoder.register_forward_hook(lambda _,args,out: captured.append(out.flatten()))
                    try:
                        reference,_ = net.base.one(g,m,edges,y)
                    finally:
                        handle.remove()
                assert hook.call_count == 1 and torch.equal(pred,captured[0]) and torch.equal(reference,rec)
                checked += 1
        if net.module.arm == "K1-f":
            func = rec.new_zeros(())
        else:
            expected,valid = target(net.module.bank.weights(cell),edges,y)
            predicted = net.module.functional_prediction(h,cell)
            func = F.mse_loss(predicted[valid],expected[valid]) if valid.any() else predicted.sum()*0
        ((rec + lf*func)/8).backward()
        recs.append(rec.detach().item())
        funcs.append(func.detach().item())
    assert len(recs) == 8
    cont = net.module.contrast()
    (lc*cont).backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(fc=float(np.mean(recs)),func=float(np.mean(funcs)),cont=cont.detach().item(),grad_norm=float(norm),parity=checked)


def evaluate(net,cfg,ep,d,cache,tables,val,seen):
    original = e.graph
    def tagged(config,cell,fc,mask,xyz):
        result = original(config,cell,fc,mask,xyz)
        result.fine.task39_cell = cell
        return result
    with patch.object(e,"graph",tagged):
        return e.evaluate(net,cfg,ep,d,cache,tables,val,seen,True)


def run(arm,mode,*,cpu_epoch_test=False,end_epoch=10):
    torch.set_num_threads(1)
    device = "cpu" if cpu_epoch_test or mode in ("calibrate","check") else "cuda"
    if device == "cuda":
        e.configure()
        cap = int(os.environ["CAP_MIB"])
        torch.cuda.set_per_process_memory_fraction((cap-640)*2**20/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
    if mode == "train":
        tr,val,cache,tables = e.data()
    else:
        tr = train_rows()
    folder,manifest = scan_bank()
    groups = x0.groups(tr,manifest)
    n = len(x0.batches(groups,1))
    net = Model(arm).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)
    d = ROOT / "epoch_smoke" / arm if cpu_epoch_test else ROOT / arm
    d.mkdir(parents=True,exist_ok=True)
    spec = e.specification("V1",11)
    spec.update(x0.config("C0"),statistics_width=192,coordinate_width=64,knowledge_arm=arm)
    if cpu_epoch_test:
        assert mode=="train" and end_epoch in (1,2)
        spec["cpu_test_steps_per_epoch"]=24
    weights = ROOT/"calibration.json"
    if mode == "train":
        scales = json.loads(weights.read_text())
        lf,lc = scales["lambda_func"],scales["lambda_cont"]
    else:
        lf,lc = 1.,1.
    bind = dict(arm=arm,weights=[lf,lc],inputs=e.binding(),files={p.name:sha(p) for p in (
        Path(x0.__file__),Path(__file__),Path(__file__).with_name("knowledge.py"),
        Path(__file__).with_name("audit.py"),BANK/"text.npz",BANK/"domains.tsv",BANK/"index.json")})
    hist, best, seen, logs = [], None, set(), []
    last = d/"last.pt"
    if mode == "train" and last.exists():
        ck = torch.load(last,map_location="cpu",weights_only=False)
        assert ck["binding"] == bind and ck["config"] == spec
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        hist,best = ck["history"],ck["best"]
        torch.set_rng_state(ck["torch_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        x0.seal(d,len(hist),hist[-1]["best_now"],True)
    for ep in range(len(hist)+1,end_epoch+1):
        start = time.monotonic()
        batches = x0.batches(groups,ep)
        if cpu_epoch_test:
            batches=batches[:spec["cpu_test_steps_per_epoch"]]
        if mode == "measure":
            worst,combo = worst_batch(groups,net.module.bank)
            batches = [worst]*32
            process_peak = 0
        for pos,batch in enumerate(batches,1):
            t = (ep-1)*len(batches)+pos
            opt.param_groups[0]["lr"] = x0.learning_rate(t,.0005,1668,n*10,True)
            data = items(batch,ep,folder,manifest,seen,device)
            record = step(net,opt,data,lf,lc,parity=(mode in ("calibrate","check") and pos==1))
            if mode == "measure":
                from gps_capacity_run import process_mib
                torch.cuda.synchronize()
                process_peak = max(process_peak,process_mib())
                if pos==32:
                    reserved = torch.cuda.max_memory_reserved()/2**20
                    e.dump(d/"measure.json",dict(arm=arm,steps=pos,views_per_step=8,batch=combo,
                        device=torch.cuda.get_device_name(),allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                        reserved_MiB=reserved,process_MiB=process_peak,measurement_cap_MiB=cap,
                        reserve_mib=int(np.ceil(max(process_peak,reserved+640)/128)*128+128),
                        seconds=time.monotonic()-start,binding=bind))
                    return
            if mode in ("calibrate","check"):
                logs.append(record)
                if pos==1 or pos%10==0:
                    e.dump(d/(mode+"_progress.json"),dict(step=pos,seconds=time.monotonic()-start))
                if (mode=="check" and pos==2) or (mode=="calibrate" and pos==200):
                    summary = {k:float(np.median([r[k] for r in logs])) for k in ("fc","func","cont")}
                    result = dict(medians=summary,records=logs,steps=pos,steps_per_epoch=n,arm=arm,
                        peak_cpu_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                        seconds=time.monotonic()-start,binding=bind)
                    if mode=="calibrate":
                        assert arm=="K1" and min(summary.values())>0
                        result.update(lambda_func=.15*summary["fc"]/summary["func"],
                                      lambda_cont=.15*summary["fc"]/summary["cont"])
                        e.dump(weights,result)
                    else:
                        e.dump(d/"check.json",result)
                    return
            if mode=="train" and pos%25==0:
                e.dump(d/"pace.json",dict(step=t,seconds=(time.monotonic()-start)*n/pos))
        assert mode == "train"
        net.eval()
        h,v = evaluate(net,spec,ep,d/f"e{ep:02}",cache,tables,val,seen)
        net.train()
        better = bool(best is None or v["all"]["MSE"] < best)
        best = min(v["all"]["MSE"],best) if best is not None else v["all"]["MSE"]
        hist.append(dict(epoch=ep,hcp=h,v21=v,best_now=better,seconds=time.monotonic()-start))
        e.w.save_state(last,net,opt,spec,t,hist,{},best,bind)
        x0.seal(d,ep,better,True)
        e.dump(d/"epochs.json",dict(history=hist))
    e.dump(d/"done.json",dict(epoch=end_epoch))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    p.add_argument("mode",choices=("calibrate","check","measure","train"))
    run(**vars(p.parse_args()))
