"""Bind admitted views to acquisitions on the school CPU; export only allowed FC."""
import csv
import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path("/data2/project-user/neurostorm_2d/fc_foundation")
DATA = BASE/"coordinate_v2_task17/revision-6ibr87eg"
OUTPUT = BASE/"task37_fusion/private"
ROOT = Path("/data/data_repo/FC_dataset")
FREEZE = "3fd2f09efd60bc5955e405b6568a085f1b5de1c68a971537194617e6931965ec"
MANIFEST = "3c8d3c4a94aa2695825661a7feeb76abf1b86cf6603020e5a02db75d8a32300b"
ATLASES = {"ABIDE-I":["AAL116","CC200"], "ADHD-200":["Power264","AAL116sphere","CC200sphere"],
           "COBRE":["Power264","AAL116sphere"], "SZ_UCLA":["Power264","AAL116sphere"]}
SITE = {"Peking":"PKU","OHSU":"OHSU","NeuroIMAGE":"NI","KKI":"KKI","Pittsburgh":"PITT","WashU":"WUSTL"}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def table(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)

def school_inputs():
    root=BASE/"task24_downstream"
    freeze=root/"splits/freeze.json"
    assert sha(freeze)==FREEZE
    specs=json.loads(freeze.read_text())
    roster={}
    for task in ("asd","adhd","sz_cobre","sz_ucla"):
        p=root/"private"/(task+".json")
        assert sha(p)==specs[task]["roster_sha256"]
        for r in json.loads(p.read_text()):
            assert r["ds"] in ATLASES and (r["ds"]!="ADHD-200" or r["site"] in SITE.values())
            assert r["key"] not in roster
            roster[r["key"]]=r
    path=DATA/"views.private.tsv"
    assert sha(path)==MANIFEST
    views=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            key=r["dataset"]+"/"+r["person_id"]
            if key in roster and r["atlas"] in ATLASES[r["dataset"]]:
                assert r["atlas"] not in views[key]
                views[key][r["atlas"]]=r
    return roster,views

def abide_sources(roster):
    inv=BASE/"abide_person_inventory_20261111"
    file_ids={}
    sources=defaultdict(set)
    for r in table(inv/"people.private.csv"):
        key="ABIDE-I/"+str(int(r["SUB_ID"]))
        if key in roster:
            assert key not in file_ids
            file_ids[key]=r["FILE_ID"]
    cpac=defaultdict(set)
    with gzip.open(inv/"history.csv.gz","rt",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k="ABIDE-I/"+str(int(r["subject_id"]))
            if k in file_ids and r["pipeline"]=="cpac" and r["strategy"]=="filt_noglobal":
                cpac[k].add(r["file_id"])
    for r in table(inv/"view_sources.private.csv"):
        k="ABIDE-I/"+str(int(r["SUB_ID"]))
        if k in file_ids and r["source"] in ("PCP_C-PAC","PCP_C-PAC_restored") and r["status"]=="complete":
            sources[k].add((r["atlas"],r["path"],r["row"]))
    return file_ids,cpac,sources

def adhd_run(path):
    m=re.fullmatch(r"(.+?)[-_](\d+)_session_(\d+)_rest_(\d+)_power_.+\.npy",path.name)
    assert m and "nyu" not in str(path).lower()
    return SITE[m[1].removesuffix("_preproc_filtfix")],int(m[2]),int(m[3]),int(m[4])

def adhd(key,site,views):
    power=Path(views["Power264"]["path"])
    s,_,session,run=adhd_run(power)
    # The signed manifest maps the Power filename's FILE_ID to SCANDIR_ID.
    assert power.parent==ROOT/"ADHD-200/fmri/processed" and s==site
    replacements={}
    frame_counts=[]
    for atlas,n in (("AAL116sphere",116),("CC200sphere",200)):
        candidates=[Path(p) for p in json.loads(views[atlas]["locator"])]
        assert all(p.parent==ROOT/"ADHD-200/fmri/raw"/("Processed_ADHD_"+atlas.removesuffix("sphere")) for p in candidates)
        target=(site,int(key.split("/")[1]),session,run)
        matching=[p for p in candidates if adhd_run(p)==target]
        if len(matching)!=1:
            return None,{}
        ts=np.load(matching[0],allow_pickle=False)
        assert ts.shape[0]==n and np.isfinite(ts).all() and (np.ptp(ts,axis=1)>0).all()
        frame_counts.append(ts.shape[1])
        if len(candidates)>1:
            fc=np.corrcoef(ts).astype(np.float32)
            fc=np.clip((fc+fc.T)*.5,-1,1)
            np.fill_diagonal(fc,1)
            replacements[atlas]=fc
    assert len(set(frame_counts))==1
    return f"{key}/session-{session}/rest-{run}",replacements

def main():
    os.umask(0o077)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    rows,views=school_inputs()
    file_ids,cpac,sources=abide_sources(rows)
    result={}
    excluded=defaultdict(Counter)
    for key,r in sorted(rows.items()):
        ds,pid=key.split("/")
        v=views[key]
        if set(v)!=set(ATLASES[ds]):
            excluded[ds]["missing_atlas"]+=1
            continue
        replacement={}
        if ds=="ABIDE-I":
            scan=file_ids[key]
            assert cpac[key]=={scan} and scan not in ("","no_filename")
            assert all((a,rec["path"],rec["locator"]) in sources[key] for a,rec in v.items())
        elif ds=="ADHD-200":
            scan,replacement=adhd(key,r["site"],v)
        else:
            names={Path(rec["path"]).name for rec in v.values()}
            assert len(names)==1 and pid in next(iter(names))
            bold=list((ROOT/ds/"bids"/pid).glob("**/*task-rest*bold.nii*"))
            if ds=="COBRE":
                ses=re.search(r"(ses-[^_.]+)",next(iter(names)))[1]
                bold=[p for p in bold if ses in p.parts or ses in p.name.split("_")]
            scan=bold[0].name if len(bold)==1 else None
        if not scan:
            excluded[ds]["ambiguous_or_missing_common_scan"]+=1
            continue
        rec=dict(scan=scan)
        if replacement:
            out=OUTPUT/(pid+".npz")
            np.savez(out,**replacement)
            rec.update(file=out.name,sha256=sha(out),replace=sorted(replacement))
        result[key]=rec
    dest=OUTPUT/"scans.json"
    dest.write_text(json.dumps(dict(freeze=FREEZE,manifest=MANIFEST,people=result,excluded=excluded),sort_keys=True))
    print("aligned",dict(Counter(k.split("/")[0] for k in result)),"single-run replacements",sum("file" in r for r in result.values()),"excluded",dict(excluded),"scan manifest",sha(dest))

if __name__=="__main__":
    main()
