"""One archived dev fold, same C, signed regional explanation of the full-width R head."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

BASE = Path("/root/autodl-tmp/fc/runs")
ORIGINAL = BASE / "task6-dev20-full"
OUT = BASE / "ucla-fullwidth-region-logit-fold0"
sys.path.insert(0,str(ORIGINAL / "code"))
import dev20_h1 as h


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maximum(a, b):
    return float(np.max(np.abs(a-b)))


def run():
    old = ORIGINAL / "region-width-check/ucla"
    ref = h.read(old / "fold0.private.json")
    full = ORIGINAL / "code/dev20_fullwidth.py"
    assert fingerprint(OUT / "protocol.md") == "03bc95b2b6b6aac9ca9cb1b31d004a005e3a757824a7c07c651be4d54bee33b5"
    assert fingerprint(full) == ref["source"] == "f73f8f6384b983f675f4538ef2e5182a7213cf9594e184bd06af1526a46d68d1"
    assert fingerprint(Path(h.__file__)) == "15534145539507fa43235e4a03ade5ce7e8f83547f114122ed93e307c8f56e97"
    assert (ref["fusion"],ref["seed"],ref["summary"]["fold"],ref["summary"]["C"]) == ("R",11,0,10000.)
    _,rows=h.roster(ORIGINAL,"ucla",False)
    x,owner,support,bank=h.source_bank(ORIGINAL,rows)
    assert bank==ref["bank"]==h.read(old/"done.json")["bank_sha256"]
    y=np.asarray([r["y"] for r in rows]); keys=np.asarray([r["key"] for r in rows])
    folds=np.asarray([r["fold"] for r in rows]); tr,te=np.flatnonzero(folds!=0),np.flatnonzero(folds==0)
    assert len(tr)==136 and len(te)==35 and keys[te].tolist()==ref["ids"] and y[te].tolist()==ref["y"]
    start=np.unique(owner,return_index=True)[1]
    coverage=np.add.reduceat(support.astype(int),start,axis=0)
    person=np.add.reduceat(x.transpose(1,0,2),start,axis=0)
    person/=np.maximum(coverage,1)[:,:,None]
    in_train=np.isin(owner,tr)
    mu_view=x[:,in_train].sum(axis=1,dtype=np.float64)/support[in_train].sum(0).clip(1)[:,None]
    v=(person-mu_view.astype(np.float32))*(coverage>0)[:,:,None]
    flat=v.reshape(len(y),-1); ids=np.arange(len(y)); weights=np.ones(len(y))
    left,right,ia,ib=h.coordinates(flat,ids,weights,tr,te)
    assert np.array_equal(ia,tr) and np.array_equal(ib,te)
    model=LogisticRegression(C=ref["summary"]["C"],max_iter=2000,tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning); model.fit(left,y[tr])
    p=model.predict_proba(right)[:,1]; z=model.decision_function(right)
    archive=np.asarray(ref["prob"]); assert len(p)==len(archive)
    # h.coordinates uses G=Xc Xc^T/scale, left=U sqrt(lambda).
    # Xc^T U diag(1/sqrt(lambda)) beta/scale maps its learned coefficients to input space.
    mu_person=np.average(flat[tr].astype(np.float64),axis=0,weights=weights[tr])
    train=flat[tr].astype(np.float64)-mu_person
    scale=max(float(np.average(np.einsum("ij,ij->i",train,train),weights=weights[tr])),1e-12)
    eigenvalues=np.einsum("ij,ij->j",left,left); assert np.all(eigenvalues>0)
    dual=left@(model.coef_[0]/eigenvalues)
    beta=(train.T@dual/scale).reshape(116,1024)
    centered=v[te].astype(np.float64)-mu_person.reshape(116,1024)
    contributions=np.einsum("prd,rd->pr",centered,beta,optimize=False)
    intercept=float(model.intercept_[0])
    z_replay=intercept+contributions.sum(axis=1)
    # Alternate constant baseline with zero contribution at each unsupported region.
    zero_intercept=intercept-float(mu_person@beta.ravel())
    zero_contrib=np.einsum("prd,rd->pr",v[te].astype(np.float64),beta,optimize=False)
    assert np.all(zero_contrib[coverage[te]==0]==0)
    first=maximum(p,archive); second=maximum(z_replay,z)
    summary=dict(task="SZ_UCLA",fold=0,n_train=len(tr),n_test=len(te),C=ref["summary"]["C"],
                 features=[116,1024],max_abs_p_replay_vs_archived=first,
                 max_abs_logit_region_sum_vs_model=second,max_abs_p_region_sum_vs_model=maximum(expit(z_replay),p),
                 max_abs_p_region_sum_vs_archived=maximum(expit(z_replay),archive),
                 max_abs_logit_zero_reference_vs_model=maximum(zero_intercept+zero_contrib.sum(1),z),
                 tested_predictions_same_at_05=int(np.count_nonzero((p>=.5)==(archive>=.5))),
                 rank_order_equal=bool(np.array_equal(np.argsort(p,kind="stable"),np.argsort(archive,kind="stable"))),
                 predicted_auc_replay=float(h.metrics(y[te],p,.5)["AUC"]),
                 archived_auc=ref["summary"]["AUC"],predeclared_prob_tolerance=1e-6,
                 predeclared_logit_tolerance=1e-9,fold_sha256=fingerprint(old/"fold0.private.json"),
                 bank_sha256=bank,code_sha256=fingerprint(Path(__file__)),protocol_sha256=fingerprint(OUT/"protocol.md"))
    summary["pass"]=first<=1e-6 and second<=1e-9 and summary["rank_order_equal"] and summary["tested_predictions_same_at_05"]==len(te)
    (OUT/"private").mkdir(exist_ok=True)
    dest=OUT/"private/fold0.npz"; tmp=dest.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,person=keys[te],label=y[te],prob=p,logit=z,contributions=contributions,
                            weights=beta,mean_training_view=mu_view,mean_training_person=mu_person.reshape(116,1024),
                            intercept=intercept,coverage=coverage[te],zero_reference_intercept=zero_intercept)
    tmp.replace(dest)
    h.write(OUT/"aggregate.json",summary)
    print(json.dumps(summary,allow_nan=False),flush=True)
    assert summary["pass"]


if __name__=="__main__":
    os.umask(0o077)
    with (OUT/"audit.lock").open("a") as lock,threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
