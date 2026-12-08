"""Freeze hard assignments, preserving the task-23 M5 soft support eligibility."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import multiscale_views as ms

BASE = Path("reports/multiview_v1/radius10")
FINE = BASE / "fine_scale/matrices"
OUT = Path("reports/multiview_c5/hard")
SCALES = ("Yeo7_strict", "Yeo17_strict", "CAB12", "Schaefer100")

def read(path):
    return json.loads(path.read_text())

def table(cell, filename):
    path = ms.COORDS / filename
    if not path.exists():
        path = Path("reports/task16_atlas_order/reference") / filename
    df = pd.read_csv(path, sep="\t")
    np.testing.assert_array_equal(df.fc_row, np.arange(1, len(df)+1))
    if "tissue" in df:
        return df
    ds, atlas = cell.split("/")
    ref = "AAL116" if ds in ("OWN-A24", "MS-A12") else atlas.replace("sphere","")
    meta = pd.read_csv(ms.COORDS / f"ABIDE_{ref}.tsv", sep="\t").set_index("fc_row")
    rows = df.get("reference_best_row", df.get("reference_row", df.fc_row))
    for col in ("tissue","hemisphere"):
        df[col] = rows.map(meta[col])
    return df

def targets(ref):
    hashes = dict(line.split(maxsplit=1)[::-1] for line in Path("reports/multiscale_views/reference_sha256.txt").read_text().splitlines())
    for name,digest in hashes.items():
        if name.startswith(("Buckner","Choi","Human/","Yeo","CortexSubcortex","MMP","geometry")):
            assert ms.sha(ref/name) == digest, name
    with np.load(ref/"geometry.npz") as geom:
        _, controls, _, _ = ms.references(ref, geom, ms.get_ledgers(geom))
    source = read(Path("reports/multiview_v1/fine_scale/source.json"))["files"]
    volume = next(ref/k for k in source if k.endswith(".nii.gz"))
    assert ms.sha(volume) == source[volume.name]["sha256"]
    xyz, ids = ms.Volume.load(volume).points()
    labels = pd.read_csv("reports/multiview_v1/fine_scale/labels.tsv", sep="\t")
    keys = labels.key.to_numpy()
    np.testing.assert_array_equal(keys,np.unique(ids))
    coords = np.stack([xyz[ids==i].mean(0) for i in keys])
    sides = labels.label.str.split("_").str[1]
    controls["Schaefer100","cortex"] = {side:(keys[take],coords[take]) for side,take in
        [("L",sides=="LH"),("R",sides=="RH"),("both",np.ones(len(keys),bool))]}
    return controls

def build(ref):
    controls = targets(ref)
    indexes = {d: read(d/"index.json") for d in (BASE/"matrices", FINE)}
    lookup = read(BASE/"checks/rows.json")
    details, summary, index = [], [], {}
    assert len(lookup)==26
    out = OUT/"matrices"
    out.mkdir(exist_ok=True,parents=True)
    for cell, info in sorted(lookup.items()):
        df = table(cell,info["coordinate_table"])
        assert len(df)==info["rows"]
        hcp = cell.startswith("HCP-")
        previous = Path("reports/multiscale_views")/((("HCP_" if hcp else "ABIDE_")+cell.split("/")[1])+".tsv")
        historical = pd.read_csv(previous,sep="\t").set_index(["fc_row","scale"]) if (hcp or cell.startswith("ABIDE-I/")) else None
        bundle = {}
        for scale in SCALES:
            folder = FINE if scale=="Schaefer100" else BASE/"matrices"
            source = indexes[folder][cell]
            path = folder/source["file"]
            assert ms.sha(path)==source["sha256"]
            with np.load(path) as f:
                soft = f[scale]
            live = soft.max(1)>0
            h1, h2 = np.zeros_like(soft), np.zeros_like(soft)
            h2[live,soft[live].argmax(1)] = 1
            mixed=checked=0
            for i in np.flatnonzero(live):
                row=df.iloc[i]
                domain = row.tissue
                if scale=="Schaefer100":
                    # M5 samples only the cortical target volume. Keep mixed ROI cortical support explicit.
                    mixed+=int(domain!="cortex")
                    domain="cortex"
                elif scale.startswith("Yeo") and domain=="subcortex":
                    domain="striatum"
                elif scale=="CAB12" and domain=="cortex":
                    domain="hcp_cortex" if hcp else "abide_cortex"
                assert (scale,domain) in controls and np.isfinite(row[ms.XYZ].to_numpy(float)).all(), (cell,i,domain)
                key,dist=ms.nearest(controls[scale,domain],SimpleNamespace(**row.to_dict()))
                assert key is not None and np.isfinite(dist)
                h1[i,key-1]=1
                if historical is not None and scale!="Schaefer100":
                    old=historical.loc[(i+1,scale)]
                    if pd.notna(old.nearest_id):
                        assert key==old.nearest_id and abs(old.nearest_mm-dist)<2e-5,(cell,i,scale)
                        checked+=1
                details.append((cell,i+1,scale,row.tissue,domain,row.hemisphere,key,dist,soft[i].argmax()+1))
            for arm, hard in [("H1",h1),("H2",h2)]:
                np.testing.assert_array_equal(hard.sum(1),live.astype(int))
                bundle[arm+"_"+scale]=hard
            same=((h1==h2).all(1) & live).sum()
            summary.append(dict(cell=cell,scale=scale,rows=len(df),eligible=int(live.sum()),same=int(same),
                agreement=float(same/live.sum()),both_zero=int((~live).sum()),historical_checks=checked,
                primary_tissue_outside_cortical_target=mixed,positive_argmax_ties=int(((soft[live]==soft[live].max(1,keepdims=True)).sum(1)>1).sum())))
        dest=out/(cell.replace("/","_")+".npz")
        np.savez_compressed(dest,**bundle)
        index[cell]={"file":dest.name,"sha256":ms.sha(dest)}
    (out/"index.json").write_text(json.dumps(index,indent=2)+"\n")
    pd.DataFrame(summary).to_csv(OUT/"agreement.tsv",sep="\t",index=False)
    assignments=pd.DataFrame(details,columns=["cell","fc_row","scale","primary_tissue","reference_domain","hemisphere","H1","distance_mm","H2"])
    assignments.to_csv(OUT/"assignments.tsv",sep="\t",index=False)
    mixed=assignments[(assignments.scale=="Schaefer100") & (assignments.primary_tissue!="cortex")].copy()
    mixed["same"]=mixed.H1==mixed.H2
    assert len(mixed)==271
    mixed.to_csv(OUT/"schaefer100_mixed_rows.tsv",sep="\t",index=False)
    by_cell=mixed.groupby("cell").same.agg(["size","sum"]).reindex(sorted(index),fill_value=0)
    by_cell.columns=["rows","same"]
    by_cell["agreement"]=by_cell.same/by_cell.rows.where(by_cell.rows>0)
    by_cell.to_csv(OUT/"schaefer100_mixed_by_cell.tsv",sep="\t",na_rep="NA")
if __name__=="__main__":
    build(Path(sys.argv[1]))
