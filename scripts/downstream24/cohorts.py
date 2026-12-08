"""School-side roster builder. Publish only the fold files and aggregate freeze."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

INDEX = "b8c0ee907de3ae9a2cef63e142be407501fc235498e0443113404e3732a220cd"
SEED = 24
TASKS = {
    "asd": ("AAL116", "classification", ["ABIDE-I"]),
    "adhd": ("Power264", "classification", ["ADHD-200"]),
    "sz_cobre": ("Power264", "classification", ["COBRE"]),
    "sz_ucla": ("Power264", "classification", ["SZ_UCLA"]),
    "sz_pooled": ("Power264", "classification", ["COBRE", "SZ_UCLA"]),
    "sex": ("Schaefer116", "classification", ["HCP-YA", "HCP-Aging"]),
    "age": ("Schaefer116", "regression", ["HCP-YA", "HCP-Aging"]),
    "adni": ("Power264", "classification", ["ADNI2"]),
}
SITES = {"KKI_preproc_filtfix":"KKI", "NeuroIMAGE":"NI", "OHSU_preproc_filtfix":"OHSU",
         "Peking_preproc_filtfix":"PKU", "Pittsburgh":"PITT", "WashU":"WUSTL"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, sep=","):
    with path.open(encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp, delimiter=sep)


def read_index(root):
    path = root/"index.private.json"
    if digest(path) != INDEX:
        raise ValueError("Expected task-17 signed non-held-out roster")
    return json.loads(path.read_text())


def unique(dest, key, value):
    if key in dest and dest[key] != value:
        raise ValueError("Conflicting phenotype or visit mapping")
    dest[key] = value


def load_labels(base, source):
    labels = {}
    for r in table(base/"abide_person_inventory_20261111/people.private.csv"):
        unique(labels, ("ABIDE-I",str(int(r["SUB_ID"]))), (r["site"], {"ASD":1,"对照":0}[r["diagnosis"]]))
    for folder, site in SITES.items():
        for p in sorted((source/"ADHD-200/fmri/raw"/folder).glob("*phenotypic.csv")):
            for r in table(p):
                if r["DX"].strip() in {"0","1","2","3"}:
                    pid = str(int(r.get("ScanDir ID", r.get("ScanDirID"))))
                    unique(labels, ("ADHD-200",pid), (site,int(r["DX"].strip() != "0")))
    for ds, col, codes in [
        ("COBRE","dx",{"No_Known_Disorder":0, "Schizophrenia_Strict":1}),
        ("SZ_UCLA","diagnosis",{"CONTROL":0, "SCHZ":1}),
    ]:
        for r in table(source/ds/"bids/participants.tsv","\t"):
            if r[col] in codes:
                unique(labels,(ds,r["participant_id"]), (ds,codes[r[col]]))
    return labels


def assign(rows, n, seed, regression=False):
    # No family can straddle partitions. Non-family strata differ by at most one
    # per fold; carrying the offset forward also balances total fold sizes.
    strata = [r["site"] if regression else (r["site"],r["y"]) for r in rows]
    if any(r["ds"].startswith("HCP-") for r in rows):
        cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        splits = cv.split(np.zeros(len(rows)), [str(s) for s in strata], [r["group"] for r in rows])
        return [list(b) for _,b in splits]
    cells = defaultdict(list)
    for i,s in enumerate(strata):
        cells[s].append(i)
    folds = [[] for _ in range(n)]
    offset = 0
    for s, inds in sorted(cells.items()):
        inds.sort(key=lambda i: hashlib.sha256(f"{seed}|{rows[i]['key']}".encode()).digest())
        for i in inds:
            folds[offset % n].append(i)
            offset += 1
    return folds


def check_folds(rows, folds, regression):
    all_indices = [i for fold in folds for i in fold]
    if sorted(all_indices) != list(range(len(rows))) or any(not f for f in folds):
        raise ValueError("Incomplete fold coverage")
    groups = {}
    classes = {r["y"] for r in rows}
    for k,fold in enumerate(folds):
        if not regression and {rows[i]["y"] for i in fold} != classes:
            raise ValueError("A fold lacks a class")
        for i in fold:
            unique(groups,rows[i]["group"],k)


def build(args):
    if (args.public/"freeze.json").exists():
        raise FileExistsError("Frozen splits already exist; regenerate into a new directory")
    root = args.base/"coordinate_v2_task17/revision-6ibr87eg"
    idx = read_index(root)
    labels = load_labels(args.base,args.source)
    # Optional phenotype inputs are authorized, train-only exports for HCP and
    # candidate-only for ADNI. Ambiguous people are excluded from new freezes.
    phen = {}
    visits = {}
    def known(value):
        return value.strip().casefold() not in {"", "na", "n/a", "nan", "unknown", "none", "-"}
    if args.hcp:
        entries=defaultdict(set)
        for r in table(args.hcp,"\t"):
            if known(r["family"]) and known(r["site"]):
                entries[r["dataset"],r["id"]].add(tuple(r[k].strip() for k in ("family","site","sex","age")))
        for key,values in entries.items():
            if len(values)==1:
                phen[key]=dict(zip(("family","site","sex","age"),next(iter(values))))
    if args.adni:
        entries=defaultdict(set)
        for r in table(args.adni,"\t"):
            date=r["fc_visit"].strip()
            if known(date) and date==r["diagnosis_visit"].strip() and r["dx"] in ("NC","MCI","AD") and known(r["site"]):
                entries[r["id"]].add((r["site"].strip(),["NC","MCI","AD"].index(r["dx"]),date))
        for pid,values in entries.items():
            if len(values)==1:
                site,y,_=next(iter(values))
                visits[pid]=(site,y)
    args.public.mkdir(parents=True,exist_ok=True)
    args.private.mkdir(parents=True,exist_ok=True)
    freeze = {}
    single_folds = {}
    for task,(atlas,kind,cohorts) in TASKS.items():
        rows = []
        eligible = Counter()
        for x in idx:
            ds,pid = x["dataset"],x["id"]
            if ds not in cohorts or atlas not in x["atlases"] or (ds.startswith("HCP-") and x["split"]!="train"):
                continue
            eligible[ds]+=1
            key = ds+"/"+pid
            group = key
            if ds.startswith("HCP-"):
                if (ds,pid) not in phen or not known(phen[ds,pid][task]):
                    continue
                r = phen[ds,pid]
                group,site = r["family"], ds+"/"+r["site"]
                try:
                    y = int(r[task]) if task=="sex" else float(r[task])
                except ValueError:
                    continue
                if not np.isfinite(y) or (task=="sex" and y not in (0,1)):
                    continue
            else:
                match = visits.get(pid) if task=="adni" else labels.get((ds,pid))
                if match is None:
                    continue
                site,y = match
            rows.append(dict(ds=ds,key=key,group=group,site=site,y=y,pretrain=x["split"]))
        rows.sort(key=lambda r:r["key"])
        info = freeze[task] = dict(atlas=atlas,kind=kind,eligible=dict(eligible),matched=len(rows),seed=SEED)
        required_classes = {0,1,2} if task=="adni" else {0,1}
        if not rows or (kind=="classification" and {r["y"] for r in rows}!=required_classes):
            info["status"]="pending"
            continue
        if task=="sz_pooled":
            folds = [[i for i,r in enumerate(rows) if single_folds[r["key"]]==k] for k in range(5)]
        else:
            try:
                folds = assign(rows,5,SEED,kind=="regression")
                check_folds(rows,folds,kind=="regression")
            except ValueError as err:
                if task not in ("sex","age","adni"):
                    raise
                info.update(status="pending",reason=str(err))
                continue
        check_folds(rows,folds,kind=="regression")
        files = {}
        for k,fold in enumerate(folds):
            if task in ("sz_cobre","sz_ucla"):
                single_folds.update({rows[i]["key"]:k for i in fold})
            p = args.public/task/f"fold{k}.txt"
            p.parent.mkdir(exist_ok=True)
            p.write_text("".join(rows[i]["key"]+"\n" for i in sorted(fold)))
            files[p.name]=digest(p)
        path = args.private/(task+".json")
        encoded=json.dumps(rows,sort_keys=True)
        if path.exists() and path.read_text()!=encoded:
            raise ValueError("Private roster already exists with different contents")
        path.write_text(encoded)
        path.chmod(0o600)
        info.update(status="frozen",files=files,roster_sha256=digest(path),fold_sizes=list(map(len,folds)),
                    pretraining=dict(Counter(r["pretrain"] for r in rows)))
    (args.public/"freeze.json").write_text(json.dumps(freeze,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("base","source","private","public"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("hcp","adni"):
        p.add_argument("--"+name,type=Path)
    build(p.parse_args())
