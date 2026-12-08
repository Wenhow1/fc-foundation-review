"""Only tables, histogram bin counts and plots leave the private computation directory."""
import csv
import itertools
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
from experiment import TASKS,atlases,cohort,read,dump,digest,OUT as FIRST_OUT
from report import distribution,table
from summary37 import estimates
from shared_space import geometry,identify
from worker import mapping

def modalities(distances):
    if np.ptp(distances)<1e-8:
        return [1,1,1]
    base=gaussian_kde(distances)
    grid=np.linspace(distances.min()-distances.std(),distances.max()+distances.std(),512)
    modes=[]
    for factor in (.8,1.,1.25):
        kde=gaussian_kde(distances,bw_method=base.factor*factor)
        curve=kde(grid)
        modes.append(len(find_peaks(curve,prominence=.05*curve.max())[0]))
    return modes

def retrieve(root,task,a,b,arms,models,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrices={}
    for arm in arms:
        with np.load(root/"private/fits"/task/arm/f"similarity-{a}-{b}.npz") as z:
            matrices[arm]=[z[k] for k in ("aa","bb","ab")]
    if len(models)>1:
        matrices["seed_mean"]=[np.mean([matrices[m][j] for m in models],axis=0) for j in range(3)]
    results=[];bins=[];ds={}
    for arm,(aa,bb,ab) in matrices.items():
        assert np.isfinite(aa).all() and np.isfinite(bb).all() and np.isfinite(ab).all()
        for sim in (aa,bb):
            np.testing.assert_allclose(np.diag(sim),1,atol=1e-7)
        info,dist=geometry(aa,bb,ab)
        ds[arm]=dist
        modes=modalities(dist)
        center_sq=max(0,float(aa.mean()+bb.mean()-2*ab.mean()))
        for src,dst,sim in [(a,b,ab),(b,a,ab.T)]:
            t1,t5=identify(sim);n=len(dist)
            uniform=dict(info)
            if src==b:
                uniform["uniformity_A"],uniform["uniformity_B"]=info["uniformity_B"],info["uniformity_A"]
            results.append(dict(task=task,source=src,target=dst,model=arm,n=n,top1=t1,top5=t5,
                chance_top1=1/n,chance_top5=min(5,n)/n,centroid_distance=np.sqrt(center_sq),
                distance_mean=dist.mean(),kde_modes_080=modes[0],kde_modes_100=modes[1],kde_modes_125=modes[2],**uniform))
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,subset in zip(axes,[["raw"],[m for m in ds if m!="raw"]]):
        edges=np.histogram_bin_edges(np.concatenate([ds[m] for m in subset]),bins=30)
        for arm in subset:
            hist,_=np.histogram(ds[arm],edges)
            assert sum(hist)==len(ds[arm])
            ax.stairs(hist,edges,label=arm)
            bins.extend(dict(task=task,atlas_A=a,atlas_B=b,model=arm,left=l,right=r,count=int(h))
                        for l,r,h in zip(edges[:-1],edges[1:],hist))
        ax.set(xlabel="Same-person Euclidean distance",ylabel="People")
        ax.legend(fontsize=8)
    fig.suptitle(f"{task}  |  {a} / {b}")
    fig.savefig(out/f"hist_{task}_{a}_{b}.png",dpi=140)
    plt.close(fig)
    return results,bins

def collect_folds(root,task,arm):
    rows,folds=cohort(task)
    pieces={}
    names=atlases(task)
    wanted={*names,"concat","prob_mean","stack",*(a+">"+b for a,b in itertools.product(names,repeat=2))}
    for k,ix in enumerate(folds):
        with np.load(root/"private/fits"/task/arm/f"fold{k}.npz",allow_pickle=False) as z:
            assert set(z.files)==wanted|{"keys","y"}
            assert z["keys"].tolist()==[rows[i]["key"] for i in ix]
            np.testing.assert_array_equal(z["y"],[rows[i]["y"] for i in ix])
            for m in sorted(wanted):
                p=z[m]
                assert p.shape==(len(ix),2) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
                np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
                pieces.setdefault(m,[]).append(p)
    return {k:np.concatenate(v) for k,v in pieces.items()}

def report(root):
    out=root/"reports"
    out.mkdir(exist_ok=True)
    arms=read(root/"config.json")["arms"];models=[m for m in arms if m!="raw"]
    retrieval=[];hist=[];scores=[];transfer_pairs=[];fusion_pairs=[];coverage={}
    for task in TASKS:
        names=atlases(task);rows,parts=cohort(task)
        for ds in {r["ds"] for r in rows}:
            for a in names:
                _,mass=mapping(ds+"/"+a)
                coverage[ds+"/"+a]=dict(total=len(mass),covered=int((mass>0).sum()),zero_columns=np.flatnonzero(mass==0).tolist())
        y=np.array([rows[i]["y"] for part in parts for i in part])
        for a,b in itertools.combinations(names,2):
            rr,hh=retrieve(root,task,a,b,arms,models,out);retrieval.extend(rr);hist.extend(hh)
        preds={m:collect_folds(root,task,m) for m in arms}
        if len(models)>1:
            preds["seed_mean"]={k:np.mean([preds[m][k] for m in models],axis=0) for k in preds[models[0]]}
        stats={}
        for arm,methods in preds.items():
            for name,p in methods.items():
                point,draws=distribution(y,p)
                stats[arm,name]=point,draws
                scores.append(dict(task=task,n=len(y),model=arm,readout=name,**estimates(point,draws)))
        def paired(dest,arm,m,ref_arm,ref):
            p,d=stats[arm,m];q,v=stats[ref_arm,ref]
            dest.append(dict(task=task,n=len(y),model=arm,readout=m,reference_model=ref_arm,
                             reference_readout=ref,**estimates(p-q,d-v)))
        for arm in preds:
            for a,b in itertools.permutations(names,2):
                paired(transfer_pairs,arm,a+">"+b,arm,b+">"+b)
            for m in ("concat","prob_mean","stack"):
                paired(fusion_pairs,arm,m,arm,names[0])
                if arm!="raw":
                    paired(fusion_pairs,arm,m,"raw",m)
            for ref in ("concat","prob_mean"):
                paired(fusion_pairs,arm,"stack",arm,ref)
    if all("cached" in arms[m] for m in models) and len(models)==3:
        # Preserve the first round's 80 contrasts exactly, including its outer-fold ordering.
        lookup={(r["task"],r["model"],r["readout"],r["reference_model"],r["reference_readout"]):r for r in fusion_pairs}
        with (FIRST_OUT/"paired.tsv").open() as f:
            previous=list(csv.DictReader(f,delimiter="\t"))
        assert len(previous)==80
        for old in previous:
            key=tuple(old[k].replace("mean_11_12_13","seed_mean") for k in ("task","model","readout","reference_model","reference_readout"))
            for metric in ("AUROC","balanced_accuracy"):
                for suffix in ("","_low","_high"):
                    field=metric+suffix
                    assert abs(float(old[field])-lookup[key][field])<1e-12
    for name,items in [("retrieval",retrieval),("distance_bins",hist),("metrics",scores),("transfer_paired",transfer_pairs),("fusion_paired",fusion_pairs)]:
        table(out/(name+".tsv"),items)
    dump(out/"coverage.json",coverage)
    n=len(arms)+(len(models)>1)
    assert len(retrieval)==14*n and len(transfer_pairs)==14*n and len(scores)==51*n and len(fusion_pairs)==5*(5+8*(n-1))
    names=["coverage.json","retrieval.tsv","distance_bins.tsv","metrics.tsv","transfer_paired.tsv","fusion_paired.tsv"]
    names+=sorted(p.name for p in out.glob("hist_*.png"))
    assert len(names)==13
    dump(out/"verification.json",dict(fold_files=25*len(arms),models=list(arms),geometry_rows=len(retrieval),
         metric_rows=len(scores),transfer_pairs=len(transfer_pairs),fusion_pairs=len(fusion_pairs),histograms=7,
         sha256={n:digest(out/n) for n in names}))
