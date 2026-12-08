"""Check that the sweep evaluation reproduces the frozen third-stage anchor."""
import argparse
import json
from pathlib import Path

import torch
from cache_stage3 import load_heads
from compare_fusion import evaluate
from run_sweep_arm import node_cache, projected
from fcfoundation.fusion import AtlasFusion, subsets
from fcfoundation.model import SharedGPS
from fcfoundation.training import atomic_json, seed_all


def main():
    parser=argparse.ArgumentParser()
    for name in ("cache","stage1","stage2","baseline","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    seed_all(11)
    previous=json.loads(a.baseline.read_text())
    cfg=previous["config"]
    heads=load_heads(a.stage2,cfg)
    data=torch.load(a.cache,mmap=True,map_location="cpu",weights_only=False)
    model=SharedGPS()
    model.load_state_dict(torch.load(a.stage1/"last.pt",map_location="cpu",weights_only=False)["model"])
    v=node_cache(model,data["validation"],32,"validation")
    r=node_cache(model,data["second"],32,"stage3_rest2")
    checks=[]
    for old in previous["runs"]:
        seed=old["seed"]
        scans=torch.stack([projected(heads[seed],v),projected(heads[seed],r)])
        result=evaluate(AtlasFusion(5,False),scans,cfg,subsets(5))
        assert result==old["mean"]
        checks.append(seed)
    atomic_json(a.output,{"all_metrics_identical":True,"seeds":checks,"people":len(data["validation"])})


if __name__=="__main__":
    main()
