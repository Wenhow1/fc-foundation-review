"""One full-population reconstruction arm, followed by matched attention readouts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch_geometric.data import Batch

from compare_fusion import evaluate as evaluate_fusion
from train_pooling import fit
from fcfoundation.device_gps import DeviceGPS
from fcfoundation.fusion import AtlasFusion, subsets
from fcfoundation.model import SharedGPS, build_graph, edge_mask
from fcfoundation.pooling import AtlasReadout
from fcfoundation.training import (
    atomic_checkpoint, atomic_json, digest, evaluate, masks_for,
    mean_targets, seed_all, seed_for, train_epoch,
)


@torch.no_grad()
def node_cache(model, samples, width, phase):
    nodes = [116,246,349,379,416]
    arrays = {n:torch.empty(len(samples),n,width) for n in nodes}
    model.eval()
    for i,s in enumerate(samples):
        assert sorted(len(v["fc"]) for v in s["views"])==nodes
        for v in s["views"]:
            fc = v["fc"]
            seed = seed_for(11,s["subject_key"],v["atlas_id"],phase,int(phase=="train"))
            graph = build_graph(fc, edge_mask(fc,0.5,seed))
            arrays[len(fc)][i] = model.encode(Batch.from_data_list([graph]))
    return list(arrays.values())


@torch.no_grad()
def projected(head, views):
    return torch.stack([head([v[i:i+1] for v in views]).squeeze(1) for i in range(len(views[0]))])


def main():
    parser=argparse.ArgumentParser()
    for k in ("cache","config","root","stage1"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--factor", required=True)
    parser.add_argument("--value",required=True)
    parser.add_argument("--gpu",type=int)
    args=parser.parse_args()
    protocol=json.loads(args.config.read_text())
    value=json.loads(args.value)
    assert args.factor == "baseline" or value in protocol["levels"][args.factor]
    settings=dict(protocol["base"])
    if args.factor != "baseline":
        settings[args.factor]=value
    assert sum(settings[k]!=v for k,v in protocol["base"].items())==int(args.factor != "baseline")
    out=args.root/(args.factor+"_"+args.value)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        raise FileExistsError(out)
    data=torch.load(args.cache,weights_only=False,map_location="cpu",mmap=True)
    stage1=json.loads((args.stage1/"protocol.json").read_text())
    assert data["split_sha256"]==stage1["provenance"]["split_sha256"]
    train,val,second=(data[k] for k in ("train","validation","second"))
    assert (len(train),len(val),len(second))==(1668,72,72)
    assert [s["subject_key"] for s in val]==[s["subject_key"] for s in second]
    seed_all(protocol["seed"])
    model_class = SharedGPS if args.gpu is None else DeviceGPS
    model=model_class(width=settings["width"],layers=settings["layers"],heads=4)
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        total=torch.cuda.get_device_properties(args.gpu).total_memory
        torch.cuda.set_per_process_memory_fraction((2*1024**3)/total,args.gpu)
        model.to(args.gpu)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings["lr"],weight_decay=.01)
    ckpt=out/"epoch_001.pt"
    start=time.monotonic()
    if ckpt.exists():
        state=torch.load(ckpt,map_location="cpu",weights_only=False)
        assert state["settings"]==settings and state["split_sha256"]==data["split_sha256"]
        model.load_state_dict(state["model"])
        record=state["training"]
    else:
        train_masks=masks_for(train, {"seed":11,"mask_ratio":settings["mask_ratio"]}, "train",1)
        record=train_epoch(model,optimizer,train,train_masks,11,1)
        del train_masks
        atomic_checkpoint(ckpt,{"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":1,
                                "settings":settings,"split_sha256":data["split_sha256"],"training":record})
        for alias in ("last.pt","best.pt"):
            (out/alias).hardlink_to(ckpt)
    print("evaluating reconstruction", flush=True)
    vm=masks_for(val,{"seed":11,"mask_ratio":.5},"validation")
    mask_sha=hashlib.sha256(b"".join(m.numpy().tobytes() for ms in vm for m in ms)).hexdigest()
    assert mask_sha==json.loads((args.stage1/"verified.json").read_text())["validation_mask_sha256"]
    reconstruction=evaluate(model,val,vm,mean_targets(train))
    model.requires_grad_(False)
    print("encoding fixed readout inputs", flush=True)
    tables={"train":node_cache(model,train,settings["width"],"train"),
            "validation":node_cache(model,val,settings["width"],"validation")}
    retest=node_cache(model,second,settings["width"],"stage3_rest2")
    gpu_usage = None
    if args.gpu is not None:
        gpu_usage = {"device":args.gpu, "peak_reserved_MiB":torch.cuda.max_memory_reserved(args.gpu)/2**20,
                     "peak_allocated_MiB":torch.cuda.max_memory_allocated(args.gpu)/2**20}
        del optimizer, model
        torch.cuda.empty_cache()
    mean_nodes=torch.cat([v.mean(1) for v in tables["train"]])
    center=mean_nodes.mean(0)
    scale=mean_nodes.std(0,unbiased=False).clamp_min(1e-5)
    readout_cfg={"width":settings["width"],"output_width":32,"lr":.001,"weight_decay":.01,
                 "epochs":10,"batch_size":48,"temperature":.1}
    results=[]
    for seed in protocol["readout_seeds"]:
        folder=out/f"attention_{seed}"
        if not (folder/"epoch_010.pt").exists():
            # Interrupted readout attempts are preserved for diagnosis.
            if folder.exists():
                folder.rename(out/f"interrupted_{seed}_{time.time_ns()}")
            fit("attention",seed,tables,readout_cfg,center,scale,out)
        state=torch.load(folder/"epoch_010.pt", weights_only=False,map_location="cpu")
        assert state["epoch"]==10 and state["config_hash"]==digest(readout_cfg)
        head=AtlasReadout(settings["width"],True,center,scale,output_width=32).eval()
        head.load_state_dict(state["model"])
        scans=torch.stack([projected(head,tables["validation"]),projected(head,retest)])
        fusion=evaluate_fusion(AtlasFusion(5,False),scans,
                               {"nodes":[116,246,349,379,416],"temperature":.1},subsets(5))
        results.append({"seed":seed,"complete":fusion["matched_availability"]["by_size"]["5"],
                        "missing":fusion["independent_missing"],
                        "checkpoint_sha256":hashlib.sha256((folder/"epoch_010.pt").read_bytes()).hexdigest()})
    atomic_json(out/"complete.json",{"factor":args.factor,"value":value,"settings":settings,
              "gpu_usage":gpu_usage,"protocol_sha256":digest(protocol),"split_sha256":data["split_sha256"],
              "validation_mask_sha256":mask_sha,"reconstruction":reconstruction,"train":record,
              "runs":results,"seconds_this_invocation":time.monotonic()-start,
              "checkpoint_sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest()})


if __name__=="__main__":
    main()
