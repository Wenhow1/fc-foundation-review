"""Lock participants and folds before encoding; materialize paired server-private features."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch
from torch_geometric.data import Batch
from fcfoundation.data import validate_fc
from fcfoundation.model import SharedGPS, build_graph, edge_mask
from fcfoundation.training import seed_for, digest

run, root, dataset = map(Path, sys.argv[1:4])
cfg = json.loads((run/"downstream_hcp.json").read_text())
stage = root/"stage1_scale_20261111/run"
qc = root/"hcp_qc_20261110/reports"


def read(path, sep=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=sep))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes() == payload, f"Frozen file disagrees: {path.name}"
    else:
        with path.open("xb") as f:
            f.write(payload)


def prepare():
    split = json.loads((stage/"split.private.json").read_text())
    spec = json.loads((stage/"protocol.json").read_text())
    manifest = qc/"eligible_subject_manifest.tsv"
    assert digest(split) == spec["provenance"]["split_sha256"]
    assert sha(manifest) == spec["provenance"]["manifest_sha256"]
    keys = sorted(map(tuple, split["train"] + split["validation"]))
    assert len(set(keys)) == len(keys) == 1740
    assert set(keys).isdisjoint(map(tuple,split["test"]))
    ya = {r["Subject"]:r for r in read(dataset/"HCP/meta/HCP_metadata.csv")}
    sub = {r["Subject"] for r in read(dataset/"HCP/meta/Unrelated_S900_Subject_multilist1_with_physio.csv")}
    aging = {r["src_subject_id"]:r for r in read(root/"task1_preflight_20261111/hca_completeness.csv") if r["visit"]=="V1"}
    rows = []
    for cohort, key in keys:
        if cohort=="A01":
            r=ya[key]
            y=r[cfg["target"]]
            rows.append([cohort,key,r["Gender"],r["Age"],float(y) if y.strip() else None,key in sub])
        else:
            r=aging[key]
            rows.append([cohort,key,r["sex"],int(r["interview_age"])/cfg["age_year_divisor"],None,False])
    folds={}
    for cohort, target, small in [('A01','cognition',False),('A01','sex',False),('A02','age',False),('A02','sex',False),('A01','cognition',True),('A01','sex',True)]:
        ix=[i for i,r in enumerate(rows) if r[0]==cohort and (target!='cognition' or r[4] is not None) and (not small or r[5])]
        name=cohort+"_"+target+("_339" if small else "")
        reps=[]
        for j in range(1 if small else cfg["repeats"]):
            rep=[None]*len(ix)
            cv=StratifiedKFold(cfg["folds"],shuffle=True,random_state=cfg["split_seed"]+j)
            for k,(_,test) in enumerate(cv.split(ix,[rows[i][2] for i in ix])):
                for idx in test:
                    rep[idx]=k
            assert set(rep)==set(range(5))
            reps.append(rep)
        folds[name]={"ix":ix,"fold":reps}
    assert [len(folds[n]["ix"]) for n in folds]==[1072,1088,652,652,337,339]
    freeze(run/"people.private.json",rows)
    freeze(run/"folds.private.json",folds)
    print("locked",[(k,len(v["ix"])) for k,v in folds.items()],flush=True)
    return rows,split,spec,manifest


def extract(rows, split, spec, manifest):
    weight=stage/"best.pt"
    assert sha(weight)==cfg["backbone_sha256"]
    models={}
    for seed in cfg["random_encoder_seeds"]:
        torch.manual_seed(seed)
        models["rnd"+str(seed)]=SharedGPS(**spec["config"]["model"])
    models["pre"]=SharedGPS(**spec["config"]["model"])
    models["pre"].load_state_dict(torch.load(weight,map_location="cpu",weights_only=False)["model"])
    for model in models.values():
        model.eval().requires_grad_(False)
    maps={(r["dataset_id"],r["subject_id"]): json.loads(r["core_fc_paths"])["116"] for r in read(manifest,"\t")}
    want={maps[tuple(r[:2])] for r in rows}
    paths={}
    with (qc/"matrix_checks.jsonl").open() as f:
        for line in f:
            a=json.loads(line)
            if a["path"] in want:
                assert a["atlas"]==cfg["atlas"] and a["numeric_candidate"]
                paths[a["path"]]=a["txt_path"]
    assert len(paths)==len(rows)
    train=set(map(tuple,split["train"]))
    upper=np.triu_indices(116,1)
    out={"raw":np.empty((len(rows),len(upper[0])),dtype=np.float32)}
    for tag in models:
        for mask in ("full","half"):
            out[tag+"_"+mask]=np.empty((len(rows),32),dtype=np.float32)
    mask_hash=hashlib.sha256()
    with torch.inference_mode():
        for i,row in enumerate(rows):
            key=tuple(row[:2])
            a=np.loadtxt(paths[maps[key]],dtype=np.float32)
            validate_fc(a,116)
            limit=cfg["fisher_clip"]
            out["raw"][i]=np.arctanh(np.clip(a[upper],-limit,limit))
            fc=torch.from_numpy(a)
            part="train" if key in train else "validation"
            seed=seed_for(11,key,cfg["atlas"],part,int(part=="train"))
            half=edge_mask(fc,0.5,seed)
            mask_hash.update(half.numpy().tobytes())
            for name,m in (("full",torch.zeros_like(half)),("half",half)):
                graph=Batch.from_data_list([build_graph(fc,m)])
                for tag,model in models.items():
                    out[tag+"_"+name][i]=model.encode(graph).mean(0).numpy()
            if (i+1)%400==0:
                print("encoded",i+1,flush=True)
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(run/"features.private.npz",**out)
    freeze(run/"receipt.json",{p.name:sha(p) for p in (weight,run/"people.private.json",run/"folds.private.json",run/"features.private.npz",run/"downstream_hcp.json")}|{"masks":mask_hash.hexdigest()})

torch.set_num_threads(1)
extract(*prepare())
