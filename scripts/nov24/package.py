"""Seal only complete aggregate reports. The finished bundles contain tables and figures."""
import csv
import math
import os
import tarfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root = Path("/root/autodl-tmp/fc/runs/nov24")
reports = root / "reports"
packages = root / "packages"
tasks = ("asd", "adhd", "sz_cobre", "sz_ucla", "sz_pooled")
scales = ("Yeo7", "Yeo17", "CAB", "S100", "Tian", "S200")


def complete(name):
    state = root / (name + ".state")
    return state.exists() and state.read_text().strip() == "complete"


def rows(name, size=None):
    with (reports/name).open() as file:
        data = list(csv.DictReader(file, delimiter="\t"))
    assert data and (size is None or len(data) == size), name
    for row in data:
        for key in ("estimate", "low", "high"):
            assert math.isfinite(float(row[key])), name
        assert float(row["low"]) <= float(row["high"])
    return data


def plot_group(stage, data, group_keys):
    fig, axes = plt.subplots(len(group_keys), 1, figsize=(11, 3.7*len(group_keys)), constrained_layout=True)
    for ax, (title, points, unit) in zip(axes, group_keys):
        keys = list(dict.fromkeys(item[0] for item in points))
        groups = list(dict.fromkeys(item[1] for item in points))
        for j, group in enumerate(groups):
            items = [(keys.index(k)+(j-(len(groups)-1)/2)*.13, r) for k,g,r in points if g == group]
            xx=[x for x,r in items]
            ax.vlines(xx,[float(r['low']) for _,r in items],[float(r['high']) for _,r in items],colors=f'C{j}',alpha=.65)
            ax.plot(xx,[float(r['estimate']) for _,r in items], 'o-' if stage=='B5' else 'o',color=f'C{j}',label=group)
        ax.set_xticks(range(len(keys)),keys,rotation=18,ha="right")
        ax.set(title=title,ylabel=unit)
        if stage=="B2": ax.axhline(0,color="0.5",lw=.8)
        ax.legend(fontsize=8,ncols=min(4,len(groups)))
    name=f"{stage}_summary.png"
    fig.savefig(reports/name,dpi=145)
    plt.close(fig)
    return name


def files(stage):
    out=[]
    if stage=="B1":
        if not complete("b1"):return []
        for t in tasks:
            name=f"{t}_concepts.tsv"; rr=rows(name,59)
            assert len({r["concept"] for r in rr})==59
            assert all(1/201<=float(r['p'])<=float(r['q'])<=1 for r in rr)
            assert all((root/"private"/t/f"null{i}.npz").is_file() for i in range(200))
            out.extend((name, f"{t}_concepts.png"))
    if stage=="B2":
        if not complete(stage):return []
        r=rows("B2_reconstruction.tsv",18);p=rows("B2_probe.tsv",150)
        panels=[("Reconstruction: intact minus shuffled",[(v['scale'],v['endpoint'],v) for v in r],"E difference (points)")]
        panels.append(("Downstream: intact minus shuffled",[(v['arm'][5:],v['task'],v) for v in p if v['arm'].startswith("drop_")],"AUROC difference"))
        out=["B2_reconstruction.tsv","B2_probe.tsv",plot_group(stage,p,panels)]
    if stage=="B3":
        if not all(complete(f"B3_{t}") for t in tasks):return []
        for t in tasks:
            n=f"{t}_ROI.tsv";rows(n,232 if t=='asd' else 528)
            m=f"{t}_networks.tsv";rows(m)
            out.extend((n,m,f"{t}_ROI_V4_S2.png",f"{t}_ROI_raw.png"))
    if stage=="B4":
        ts=[t for t in tasks if t!='adhd']
        if not all(complete(f"B4_{t}") for t in ts):return []
        panels=[]
        for t in ts:
            n=f"B4_{t}.tsv";rr=rows(n,26 if t=='asd' else 14);out.append(n)
            m=f"B4_{t}_paired.tsv";rows(m,21 if t=="asd" else 11);out.append(m)
            panels.append((t,[(v['training'].split('_')[0]+' / '+v['test'],v['model'],v) for v in rr],"AUROC"))
        out.append(plot_group(stage,[],panels))
    if stage=="B5":
        if not complete(stage):return []
        n="B5_probe.tsv";rr=rows(n,180)
        panels=[(t,[(r["epoch"],r["arm"].split('_')[0],r) for r in rr if r["task"]==t and r["seed"]=="mean" and r["arm"].endswith("_full")],"AUROC") for t in tasks]
        out=[n,plot_group(stage,rr,panels)]
    for name in out:
        if name.endswith(".png"):
            with Image.open(reports/name) as im:im.verify()
    return out


def seal(stage):
    target=packages/f"{stage}.tgz"
    if target.exists():return
    names=files(stage)
    if not names:return
    tmp=target.with_suffix(".partial")
    with tarfile.open(tmp,"w:gz") as archive:
        for name in names:archive.add(reports/name,arcname=name,recursive=False)
    os.replace(tmp,target)
    print(stage,len(names),"aggregates ready",flush=True)


if __name__=="__main__":
    packages.mkdir(exist_ok=True)
    stages=("B1","B2","B3","B4","B5")
    while True:
        for stage in stages:
            try:seal(stage)
            except Exception as error:print(stage,repr(error),flush=True)
        if all((packages/f"{s}.tgz").exists() for s in stages):break
        time.sleep(180)
