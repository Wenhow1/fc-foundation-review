"""Verify the paired checkpoints, then rank observed factor ranges on the validation set."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from fcfoundation.training import atomic_json, digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    for name in ("root","baseline","stage1","config","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    stage1=json.loads((args.stage1/"verified.json").read_text())
    base=json.loads(args.baseline.read_text())
    assert base["all_validation_scores_reproduced"]
    assert base["config"]["split_sha256"]==stage1["protocol"]["provenance"]["split_sha256"]
    assert sum(base["cohorts"]["validation"].values())==72
    anchor_runs=[]
    for run in base["runs"]:
        anchor_runs.append({"seed":run["seed"],"complete":run["mean"]["matched_availability"]["by_size"]["5"],
                            "missing":run["mean"]["independent_missing"]})
    anchor={"settings":cfg["base"],"runs":anchor_runs,
            "reconstruction":stage1["history"][-1]["validation"],"reused":True}
    results={}
    for factor,levels in cfg["levels"].items():
        results[factor]=[]
        for value in levels:
            folder=args.root/("baseline_0" if value==cfg["base"][factor] else f"{factor}_{value}")
            arm=json.loads((folder/"complete.json").read_text())
            assert arm["settings"]=={**cfg["base"],factor:value}
            assert arm["protocol_sha256"]==digest(cfg) and arm["gpu_usage"] is not None
            assert arm["split_sha256"]==base["config"]["split_sha256"]
            assert arm["validation_mask_sha256"]==stage1["validation_mask_sha256"]
            assert arm["train"]["optimizer_steps"]==1668
            assert sha(folder/"epoch_001.pt")==arm["checkpoint_sha256"]
            for run in arm["runs"]:
                saved=folder/f"attention_{run['seed']}"/"epoch_010.pt"
                assert sha(saved)==run["checkpoint_sha256"]
                state=torch.load(saved,map_location="cpu",weights_only=False)
                assert state["epoch"]==10 and len(state["history"])==10
            assert [r["seed"] for r in arm["runs"]]==cfg["readout_seeds"]
            top=[r["complete"]["top1"] for r in arm["runs"]]
            results[factor].append({"value":value,"top1":statistics.mean(top),
                "mrr":statistics.mean(r["complete"]["mrr"] for r in arm["runs"]),
                "missing_top1":statistics.mean(r["missing"]["top1"] for r in arm["runs"]),
                "reconstruction_mse":arm["reconstruction"]["mse"],"per_seed_top1":top,
                "evidence":arm})
    ranges={factor:100*(max(r["top1"] for r in entries)-min(r["top1"] for r in entries))
            for factor,entries in results.items()}
    report={"config":cfg,"results":results,"range_percentage_points":ranges,
            "ranked_factors":sorted(ranges,key=ranges.get,reverse=True),
            "train_people":1668,"validation_people":72,"test_evaluations":0,
            "historical_cpu_anchor":anchor, "baseline_receipt_sha256":sha(args.baseline)}
    workspace=args.root.parent
    report["gpu_scheduler"]=json.loads((args.root/"queue.json").read_text())
    report["gpu_probes"]=[json.loads((workspace/f"gpu{i}.json").read_text()) for i in (0,1)]
    report["cpu_anchor_replay"]=json.loads((workspace/"runs/anchor.json").read_text())
    report["cpu_mask_controls"]=[json.loads(p.read_text()) for p in sorted((workspace/"runs").glob("mask_ratio_*/complete.json"))]
    root=Path(__file__).resolve().parents[1]
    sources=list((root/"src/fcfoundation").glob("*.py")) + [
        root/"scripts"/name for name in ("prepare_sweep.py","run_sweep_arm.py","dispatch_gpu_sweep.py",
        "train_pooling.py","compare_fusion.py","probe_gpu.py","replay_ofat_anchor.py","summarize_ofat.py")]
    report["source_sha256"]={str(p.relative_to(root)):sha(p) for p in sources}
    atomic_json(args.output,report)


if __name__=="__main__":
    main()
