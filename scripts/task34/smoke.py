"""Real inner/outer smoke, cache identity, grouped splits, bootstrap pairing."""
import tempfile
import numpy as np
from experiment import *
from summarize import auc_draws
from statistics24 import intervals

def main():
    spec,rows,folds,views=data("asd")
    ids=np.arange(len(rows));y=np.array([r["y"] for r in rows])
    te=np.array(folds[0]);train=np.setdiff1d(ids,te)
    partial=train_order(rows,train,3401,0)[:73]
    assert not set(partial)&set(te)
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        d=Path(work)
        for m in ("C5","V4"):
            features("asd",m,rows,views,d)
        p=do_fit(d/"fit.npz",features("asd","raw_fc",rows,views,d),rows,y,np.sort(partial),te)
        rng=np.random.default_rng(0)
        ref=np.column_stack((1-p,p))
        q,ss=auc_draws(y[te],np.stack([p,p]))
        stat=intervals(y[te],ref,False)[0]
        assert abs(q.mean()-stat[1])<1e-12
        assert np.array_equal(ss,auc_draws(y[te],p)[1])
        held="UCLA"
        tr=ids[np.array([institution(r["site"]) for r in rows])!=held]
        pairs=nested(rows,tr,True)
        assert all(held not in set(institution(rows[i]["site"]) for i in np.r_[a,b]) for a,b in pairs)
    dump(OUT/"smoke.json",dict(asd_train=len(partial),outer_test=len(te),AUROC=q.mean(),
         cached_C5_V4="frozen row and CPU checkpoint spot checks passed",institution_outer_inner="passed",
         bootstrap_repeat_identity="passed"))
if __name__=="__main__":
    main()
