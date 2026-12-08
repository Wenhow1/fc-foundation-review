"""Descriptive scores and common-person bootstrap on the frozen person and view order."""
from collections import defaultdict
import csv
from experiment import D, M5, RUN, N, rt, w, put
from pathlib import Path
import numpy as np
from gps_capacity_run import V1

def paired(base,alt,den):
    assert base.shape==alt.shape==den.shape and len(den)>0
    assert np.isfinite([base,alt,den]).all() and (den>0).all()
    ix=np.random.default_rng(11).integers(len(den),size=(10000,len(den)))
    delta=base-alt
    return [100*delta.mean()/den.mean(),*np.percentile(100*delta[ix].mean(1)/den[ix].mean(1),[2.5,97.5])]

def collect():
    agg=RUN/"aggregate";m5hist=w.read(M5/"aggregate/M5_epochs.json")["history"]
    c0=w.read(RUN.parent/"task21/aggregate/C0_epochs.json")["history"]
    hden=np.load(V1/"hcp_errors.private.npy")[:,:,0,:].mean(1)
    refs=w.read(Path("private/v2_baselines.private.json"));refs.update(w.read(D/"new_baselines.private.json"))
    groups=defaultdict(lambda:defaultdict(list));dens=[]
    for r in w.read(D/"index.private.json"):
        if r["split"]!="validation":continue
        ds,p=r["dataset"],r["id"]
        for a in r["atlases"]+(["AAL116sphere"] if "additional" in r else []):
            for group in ("all","HCP" if ds.startswith("HCP-") else "non-HCP",ds+"/"+a):
                groups[group][ds,p].append(len(dens))
            dens.append(refs["|".join([ds,p,a])][0])
    assert len(groups)==29 and len(groups["all"])==217 and len(dens)==672
    dens=np.asarray(dens); result={}; errors={}
    def score(x,den):return 100*(1-x.mean()/den.mean())
    for arm in ("C0","M5","H1","H2"):
        hist=c0 if arm=="C0" else m5hist if arm=="M5" else w.read(agg/(arm+"_epochs.json"))["history"]
        assert [e["epoch"] for e in hist]==list(range(1,11))
        internal=hist[-1]["v21"]
        if arm!="M5":
            internal={k.removeprefix("cell/").removeprefix("group/"):v for k,v in internal.items()}
        points={g:internal[g]["E"] for g in groups}
        for j,name in enumerate(("REST1","REST2")):
            values=[e["hcp"]["E"][j] if arm=="C0" else e[name] for e in hist]
            points["e10/"+name]=values[-1]
            points["e08-10/"+name]=np.mean(values[-3:])
        result[arm]=points
        if arm=="C0":continue
        def arr(e):
            p=M5/"M5/e10.private.npy" if arm=="M5" and e==10 else RUN/arm/f"e{e:02}"/f"e{e:02}.private.npy"
            z=np.load(p);assert z.shape==(72,5,2)
            return z.mean(1)
        h=arr(10)
        avg=np.stack([arr(e) for e in (8,9,10)]).mean(0) if arm!="M5" or (RUN/"M5/complete.json").exists() else None
        errors[arm]={}
        for j,name in enumerate(("REST1","REST2")):
            for ep,z in [("e10",h),("e08-10",avg)]:
                if z is None:continue
                key=ep+"/"+name
                np.testing.assert_allclose(score(z[:,j],hden[:,j]),points[key],rtol=0,atol=1e-7)
                errors[arm][key]=(z[:,j],hden[:,j])
        v=np.load((RUN/"reference" if arm=="M5" else RUN/arm/"e10")/"internal.private.npy")
        assert v.shape==(672,)
        for g,people in groups.items():
            x,b=np.array([[v[i].mean(),dens[i].mean()] for i in people.values()]).T
            np.testing.assert_allclose(score(x,b),points[g],rtol=0,atol=1e-7)
            errors[arm][g]=(x,b)
    rows=[]
    for left,right in [("H1","M5"),("H2","M5"),("H1","H2")]:
        for key in result[left]:
            if key in errors[left] and key in errors[right]:
                x,b=errors[left][key];y,b2=errors[right][key];np.testing.assert_array_equal(b,b2)
                delta,lo,hi=paired(y,x,b)
            else:
                delta=result[left][key]-result[right][key];lo=hi=None
            rows.append(dict(left=left,right=right,endpoint=key,delta_pp=delta,lo=lo,hi=hi))
    with (agg/"paired.tsv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter="\t");wr.writeheader();wr.writerows(rows)
    put(agg/"final.json",dict(endpoints=result,paired=rows,bootstrap_draws=10000,bootstrap_seed=11,
        reference_e08_e09_verified=(RUN/"M5/complete.json").exists(),unit="person"))
if __name__=="__main__":collect()
