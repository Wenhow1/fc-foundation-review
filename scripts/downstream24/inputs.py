"""Hash-bound private input and strict checkpoint adapters for project GPS runs."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from gps_capacity_run import make_model, prepare_graph
from multiview23 import model23

from cohorts import TASKS, digest, read_index, check_folds


def cohort(root, private, public, task):
    spec = json.loads((public/"freeze.json").read_text())[task]
    if spec["status"]!="frozen":
        raise ValueError(f"{task} pending phenotype/eligibility")
    roster = private/(task+".json")
    if digest(roster)!=spec["roster_sha256"]:
        raise ValueError("Private roster changed")
    rows=json.loads(roster.read_text())
    pos={r["key"]:i for i,r in enumerate(rows)}
    if len(pos)!=len(rows):
        raise ValueError("Repeated person")
    folds=[]
    for k in range(5):
        p=public/task/f"fold{k}.txt"
        if digest(p)!=spec["files"][p.name]:
            raise ValueError("Frozen fold changed")
        folds.append([pos[key] for key in p.read_text().splitlines()])
    check_folds(rows,folds,spec["kind"]=="regression")
    allowed={r["dataset"]+"/"+r["id"]:r for r in read_index(root)}
    views=[]
    atlas,_,datasets=TASKS[task]
    for r in rows:
        entry=allowed[r["key"]]
        ds=entry["dataset"]
        if ds not in datasets or atlas not in entry["atlases"] or (ds.startswith("HCP-") and entry["split"]!="train"):
            raise ValueError("Outside signed task eligibility")
        path=(root/entry["cache"]).resolve()
        if not path.is_relative_to((root/"people").resolve()) or digest(path)!=entry["sha256"]:
            raise ValueError("FC cache changed")
        with np.load(path,allow_pickle=False) as z:
            fc=z["fc_"+atlas]
            xyz=z["xyz_"+atlas]
            if not (z["valid_"+atlas].all() and np.isfinite(fc).all() and np.isfinite(xyz).all() and
                    xyz.shape==(len(fc),3) and np.allclose(fc,fc.T,rtol=0,atol=1e-5)):
                raise ValueError("Invalid FC/coordinates")
            views.append((torch.from_numpy(fc),torch.from_numpy(xyz),ds+"/"+atlas))
    return spec, rows, folds, views


@lru_cache(None)
def matrices(cell, arm, base_hash, fine_hash):
    def get(var, expected, scales):
        default=Path(__file__).resolve().parents[2]/"reports/multiview_v1/radius10"
        folder=Path(os.environ.get(var, default/("fine_scale/matrices" if var=="FC_FINE_MATRICES" else "matrices")))
        idx=folder/"index.json"
        if digest(idx)!=expected:
            raise ValueError("Multiview geometry index mismatch")
        entry=json.loads(idx.read_text())[cell]
        p=folder/entry["file"]
        if digest(p)!=entry["sha256"]:
            raise ValueError("Multiview matrix mismatch")
        with np.load(p,allow_pickle=False) as z:
            return [torch.from_numpy(z[name]) for name in scales]
    scales=["Yeo7_strict","Yeo17_strict","CAB12"]
    if arm not in ("M5","M6"):
        scales.append("Block96")
    if arm in ("M2","M4"):
        scales=[s+"_random" for s in scales]
    result=get("FC_MV_MATRICES",base_hash,scales)
    if arm=="M5":
        result+=get("FC_FINE_MATRICES",fine_hash,["Schaefer100"])
    return result


class SelfPairReadout(nn.Module):
    # The native decoder receives [h_i+h_j, abs(h_i-h_j), h_i*h_j].
    # Requesting (i,i) exposes the exact post-fusion node representation.
    def forward(self, pairs):
        return pairs.chunk(3,dim=-1)[0]*0.5


class Encoder(nn.Module):
    def __init__(self, config, arm, gate, weights):
        super().__init__()
        self.arm,self.gate=arm,gate
        if arm.startswith("M"):
            self.model=model23.Model(config,arm)
        else:
            self.model=make_model(config,arm)
        if weights is not None:
            self.model.load_state_dict(weights,strict=True)
        if arm.startswith("M"):
            self.model.encoder.decoder=SelfPairReadout()
        else:
            self.model.decoder=nn.Identity()
        self.width=config["width"]

    def forward(self,view):
        fc,xyz,cell=view
        mask=torch.zeros_like(fc,dtype=torch.bool)
        device=next(self.parameters()).device
        if self.arm.startswith("M"):
            mats=matrices(cell,self.arm,self.gate["base_index_sha256"],self.gate["fine_index_sha256"])
            g=model23.prepare(fc,mask,xyz,mats,self.arm).to(device)
            idx=torch.arange(len(fc),device=device).expand(2,-1)
            return self.model(g,idx).reshape(len(fc),self.width)
        graph=prepare_graph(fc,mask,{"true":xyz},self.arm)
        return self.model.encode(Batch.from_data_list([graph]).to(device))


def blueprint(path, spec=None):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    if spec is not None:
        cfg=json.loads(spec.read_text())
        arm=cfg.pop("arm","A2")
        gate=cfg.pop("geometry",{})
        if not {"width","heads","layers"}<=cfg.keys():
            raise ValueError("Explicit architecture needs width, heads, layers")
        cfg.setdefault("seed",24)
        return cfg,arm,gate,ck.get("model",ck.get("state_dict",ck))
    if "config" in ck:
        cfg=dict(ck["config"])
    elif "frozen" in ck and "updates" in ck:
        cfg=dict(width=256,layers=3,heads=8,seed=ck["seed"],arm="A2")
    else:
        raise ValueError("Unknown architecture metadata; add a strict checkpoint adapter")
    arm=cfg.get("arm","A2")
    gate={}
    bind=ck.get("binding")
    if isinstance(bind,(list,tuple)) and len(bind)==2 and bind[-1] in ("M1","M2","M3","M4","M5","M6"):
        gate,arm=bind
    if arm not in ("A0","A1","A2","M1","M2","M3","M4","M5","M6"):
        raise ValueError(f"Unsupported checkpoint arm {arm}")
    return cfg,arm,gate,ck["model"]
