"""Check cohort independence at the subject/FC level and calibrate cognition shuffle variation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler


root=Path(sys.argv[1])
cfg=json.loads((root/"downstream_hcp.json").read_text())
rows=json.loads((root/"people.private.json").read_text())
folds=json.loads((root/"folds.private.json").read_text())
with np.load(root/"features.private.npz") as z:
    raw=z["raw"]
    pre=z["pre_full"]
assert raw.shape==(1740,6670) and len({tuple(r[:2]) for r in rows})==len(rows)
dupes=len(rows)-len({hashlib.sha256(v.tobytes()).hexdigest() for v in raw})
for key,spec in folds.items():
    ids=spec["ix"]
    assert len(ids)==len(set(ids))
    for rep in spec["fold"]:
        assert len(rep)==len(ids) and set(rep)==set(range(5))
spec=folds["A01_cognition"]
ix=np.array(spec["ix"])
fold=np.asarray(spec["fold"][0])
y=np.array([rows[i][4] for i in ix])
cov=np.array([[rows[i][3]==s for s in ("26-30","31-35","36+")]+[rows[i][2]=="F"] for i in ix],dtype=float)
seeds=range(cfg["label_permutation_seed"],cfg["label_permutation_seed"]+200)
targets=np.column_stack([np.random.default_rng(seed).permutation(y) for seed in seeds])
controls={}
for arm,x in (("raw",raw[ix]),("pre_full",pre[ix])):
    by_fold=[]
    for k in range(5):
        tr,te=fold!=k,fold==k
        adj=LinearRegression().fit(cov[tr],targets[tr])
        yt=targets[tr]-adj.predict(cov[tr])
        yv=targets[te]-adj.predict(cov[te])
        norm=StandardScaler().fit(x[tr].astype(float))
        model=Ridge(alpha=cfg["ridge_alpha"],solver="cholesky").fit(norm.transform(x[tr].astype(float)),yt)
        pred=model.predict(norm.transform(x[te].astype(float)))
        a,b=yv-yv.mean(0),pred-pred.mean(0)
        by_fold.append((a*b).sum(0)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0)))
    vals=np.mean(by_fold,axis=0)
    original=json.loads((root/"A01_cognition.json").read_text())["summary"]["r"]["shuffle_"+arm]
    assert abs(original-vals[0])<1e-6
    controls[arm]={"draws":len(vals),"mean":float(vals.mean()),"q025_q975":np.quantile(vals,[.025,.975]).tolist(),"original_single_shuffle":original}
nuisance_r=[]
for rep in spec["fold"]:
    labels=np.array(rep)
    for k in range(5):
        tr,te=labels!=k,labels==k
        out=LinearRegression().fit(cov[tr],y[tr]).predict(cov[te])
        nuisance_r.append(float(np.corrcoef(y[te],out)[0,1]))
(root/"sanity.json").write_text(json.dumps({"development_people":len(rows),"duplicate_clipped_FC_vectors":dupes,
    "YA_nuisance_only_r_original_unresidualized_target":float(np.mean(nuisance_r)),
    "all_folds_disjoint":True,"YA_cognition_first_partition_shuffle_controls":controls},indent=2)+"\n")
