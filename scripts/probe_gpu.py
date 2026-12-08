"""Measure real five-view update time and resident GPU memory on a shared card."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from fcfoundation.device_gps import DeviceGPS
from fcfoundation.model import build_graph, edge_mask, reconstruction_loss
from fcfoundation.training import atomic_json,seed_all


def smi(query, kind="gpu"):
    return subprocess.check_output(["nvidia-smi","--query-"+kind+"="+query,
                                   "--format=csv,noheader,nounits"],text=True).strip().splitlines()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    used,total=map(int,smi("memory.used,memory.total")[a.gpu].split(","))
    cap=int(total*.90)-used-1024
    if cap < 1024:raise RuntimeError("Insufficient VRAM headroom")
    torch.cuda.set_device(a.gpu)
    torch.cuda.set_per_process_memory_fraction(cap/total, a.gpu)
    samples=torch.load(a.cache,mmap=True,map_location="cpu",weights_only=False)["train"][:10]
    results=[]
    for label,width,layers,ratio in [("reference",32,2,.5),("mask30",32,2,.3),("wide",64,2,.5),("deep",32,4,.5)]:
        seed_all(11)
        model=DeviceGPS(width=width,layers=layers,heads=4).to(a.gpu)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        torch.cuda.reset_peak_memory_stats(a.gpu)
        times=[]
        for i,s in enumerate(samples):
            start=time.monotonic()
            opt.zero_grad()
            for v in s["views"]:
                fc=v["fc"]
                m=edge_mask(fc,ratio,17+i)
                pred=model([build_graph(fc,m)])[0]
                (reconstruction_loss(pred,fc,m)/5).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();torch.cuda.synchronize(a.gpu)
            if i>=2:times.append(time.monotonic()-start)
        process_rows=smi("pid,used_gpu_memory","compute-apps")
        resident=sum(int(line.split(",")[1]) for line in process_rows if int(line.split(",")[0])==os.getpid())
        result={"label":label,"peak_allocated_MiB":torch.cuda.max_memory_allocated(a.gpu)/2**20,
                "peak_reserved_MiB":torch.cuda.max_memory_reserved(a.gpu)/2**20,
                "resident_MiB":resident,"people_per_minute":60*len(times)/sum(times)}
        results.append(result);print(json.dumps(result),flush=True)
        del pred,model,opt
        torch.cuda.empty_cache()
    atomic_json(a.output,{"gpu":a.gpu,"before_MiB":used,"total_MiB":total,"samples_per_case":10,"results":results})


if __name__=="__main__":
    main()
