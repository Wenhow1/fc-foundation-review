"""School CPU: local time-series and FC checks on the fixed training-side calibration people."""
import csv
import json
import os
import time
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT=Path(__file__).resolve().parent
WORK=ROOT/"calibration20"
OUT=WORK/"audit-design"
TRI=np.triu_indices(116,1)
RECIPES=("motion24_comp5","motion24_comp5_wmcsf","motion24_wmcsf")


def dump(p,data):
    f=p.with_suffix(".tmp")
    f.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    f.replace(p)


def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])


def fisher_edges(a):
    return np.arctanh(np.clip(a,-.9999999,.9999999))


def roi_temporal(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))


def collect(i):
    folder=WORK/str(i)
    bold,=list((folder/"derivatives").rglob("*space-MNI152NLin6Asym*desc-preproc_bold.nii.gz"))
    conf_path,=list((folder/"derivatives").rglob("*desc-confounds_timeseries.tsv"))
    image=nib.load(bold)
    mask=nib.load(str(bold).replace("desc-preproc_bold","desc-brain_mask"))
    atlas=ROOT.parent/"task14_cerebellar_control_20261118/templates/aal.nii.gz"
    labels=np.asarray(resample_from_to(nib.load(atlas),(mask.shape,mask.affine),order=0).dataobj)
    with (ROOT.parent/"sealed1125/code/ABIDE_AAL116.tsv").open() as f:
        keys=[int(r["label_key"]) for r in csv.DictReader(f,delimiter="\t")]
    official=np.loadtxt(ROOT/"pcp_series/cpac/filt_noglobal"/f"{i}.1D")
    with conf_path.open() as f:conf=list(csv.DictReader(f,delimiter="\t"))
    meta=json.loads(conf_path.with_suffix(".json").read_text())
    js,=list((folder/"bids").rglob("*_bold.json"))
    tr=float(json.loads(js.read_text())["RepetitionTime"])
    raw=image.get_fdata(dtype=np.float32,caching="unchanged")
    good=np.asarray(mask.dataobj)>0
    means=[];counts=[];snr=[]
    for k in keys:
        data=raw[(labels==k)&good]
        if not len(data):raise ValueError("Empty calibrated ROI")
        counts.append(len(data));means.append(data.mean(0,dtype=np.float64))
        sd=data.std(1);ok=sd>0
        snr.append(float(np.median(data.mean(1)[ok]/sd[ok])) if ok.any() else None)
    del raw
    y=np.stack(means,axis=1)
    assert len(y)==len(conf) and official.shape[1]==116 and len(official)<=len(y)
    motion=[p+s for p in ("trans_x","trans_y","trans_z","rot_x","rot_y","rot_z") for s in ("","_derivative1","_power2","_derivative1_power2")]
    comp=sorted(k for k in conf[0] if k.startswith("a_comp_cor_") and meta.get(k,{}).get("Mask","").lower()=="combined" and meta[k].get("Retained",True))[:5]
    assert len(comp)==5
    t=np.linspace(-1,1,len(y))
    official_edges=np.corrcoef(official.T)[TRI]
    mid=len(official)//2
    half=corr(fisher_edges(np.corrcoef(official[:mid].T)[TRI]),fisher_edges(np.corrcoef(official[mid:].T)[TRI]))
    pack=dict(official=official_edges)
    rows={}
    fd=[float(c["framewise_displacement"]) for c in conf if c["framewise_displacement"] not in ("n/a","")]
    for recipe,extra in zip(RECIPES,(comp,comp+["white_matter","csf"],["white_matter","csf"])):
        X=np.array([[0. if i0==0 and "derivative1" in k and q[k]=="n/a" else float(q[k]) for k in motion+extra] for i0,q in enumerate(conf)])
        X=np.column_stack([np.ones_like(t),t,t*t,X]);assert np.isfinite(X).all()
        clean=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
        filtered=sosfiltfilt(butter(2,[.01,.1],fs=1/tr,btype="bandpass",output="sos"),clean,axis=0)
        edge=np.corrcoef(filtered.T)[TRI]
        pack[recipe]=edge
        diff=len(y)-len(official)
        # Different frame counts: report both alignments as sensitivity only. Do not choose by correlation.
        temporal={}
        for offset in sorted({0,diff}):
            rv=roi_temporal(filtered[offset:offset+len(official)],official)
            temporal[str(offset)]=dict(median=float(np.median(rv)),below_05=(np.flatnonzero(rv<.5)+1).tolist())
        rows[recipe]=dict(edge_r=corr(edge,official_edges),edge_z_r=corr(fisher_edges(edge),fisher_edges(official_edges)),
                          mae=float(np.mean(abs(edge-official_edges))),mean_r=float(edge.mean()),roi_temporal=temporal)
    check=json.loads((folder/"comparison.json").read_text())
    assert abs(rows[RECIPES[0]]["edge_r"]-check["r"])<1.e-4
    with (OUT/f"{i}.npz.tmp").open("wb") as f:np.savez(f,**pack)
    (OUT/f"{i}.npz.tmp").replace(OUT/f"{i}.npz")
    dump(OUT/f"{i}.json",dict(frames=len(y),official_frames=len(official),tr=tr,mean_fd=float(np.mean(fd)),roi_voxels=counts,
                  median_voxel_tsnr_by_roi=snr,official_mean_r=float(official_edges.mean()),official_half_r=half,recipes=rows))


def report(slots):
    meta=[json.loads((OUT/f"{i}.json").read_text()) for i in slots]
    rows={}
    for recipe in RECIPES:
        off=[];pred=[]
        for i in slots:
            with np.load(OUT/f"{i}.npz") as d:
                off.append(d["official"]);pred.append(d[recipe])
        n=len(slots); sim=np.corrcoef(np.vstack([pred,off]))[:n,n:]
        rows[recipe]=dict(group_mean_r=corr(np.mean(pred,axis=0),np.mean(off,axis=0)),
                           top1_correct=int((sim.argmax(1)==np.arange(n)).sum()),n=n,
                           median_edge_z_r=float(np.median([m["recipes"][recipe]["edge_z_r"] for m in meta])))
    return dict(n=n,half_reliability_median=float(np.median([m["official_half_r"] for m in meta])),
                criteria_final_only=n==20,recipes=rows)


if __name__=="__main__":
    os.umask(0o077);OUT.mkdir(exist_ok=True)
    while True:
        for i in range(20):
            if (WORK/str(i)/"comparison.json").exists() and not (OUT/f"{i}.json").exists():collect(i)
        slots=[i for i in range(20) if (OUT/f"{i}.json").exists()]
        for n in (5,20):
            if len(slots)>=n and not (OUT/f"summary{n}.json").exists():dump(OUT/f"summary{n}.json",report(slots[:n]))
        dump(OUT/"status.json",dict(completed=len(slots),total=20,time=time.time()))
        if len(slots)==20:break
        time.sleep(120)
