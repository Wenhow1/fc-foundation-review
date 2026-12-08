"""Validate pooled, subject-aligned outer-fold probabilities and compute paired intervals."""
import numpy as np
from report import distribution, table
from experiment import BANK, OUT, TASKS, MODELS, atlases, cohort, digest, dump

def predictions(task,arm):
    rows,parts=cohort(task)
    names=[*atlases(task),"concat","prob_mean"]
    data={name:[] for name in names}
    for k,indices in enumerate(parts):
        path=BANK/"fits"/task/arm/f"fold{k}.npz"
        with np.load(path,allow_pickle=False) as z:
            assert z["keys"].tolist()==[rows[i]["key"] for i in indices]
            np.testing.assert_array_equal(z["y"],[rows[i]["y"] for i in indices])
            assert len(z["regularization"])==len(names)-1 and np.isin(z["regularization"],[.01,1,100]).all()
            for name in names:
                p=z[name]
                assert p.shape==(len(indices),2) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
                np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
                data[name].append(p)
            np.testing.assert_array_equal(z["prob_mean"],np.mean([z[a] for a in atlases(task)],axis=0))
    return {name:np.concatenate(batch) for name,batch in data.items()}

def estimates(point,draws):
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return dict(AUROC=point[0],AUROC_low=lo[0],AUROC_high=hi[0],balanced_accuracy=point[1],
                balanced_accuracy_low=lo[1],balanced_accuracy_high=hi[1],valid_draws=len(draws))

def calculate(task,y,arms):
    names=atlases(task)
    arms["mean_11_12_13"]={name:np.mean([arms[s][name] for s in ("11","12","13")],axis=0)
                          for name in arms["11"]}
    main=[];paired=[];stats={}
    for arm,methods in arms.items():
        for method,p in methods.items():
            point,samples=distribution(y,p)
            stats[arm,method]=(point,samples)
            main.append(dict(task=task,n=len(y),model=arm,readout=method,**estimates(point,samples)))
    for arm in arms:
        if arm=="raw":
            continue
        for fusion in ("concat","prob_mean"):
            point,draws=stats[arm,fusion]
            for ref_model,ref_readout in [(arm,names[0]),("raw",fusion)]:
                other,ref_draws=stats[ref_model,ref_readout]
                paired.append(dict(task=task,n=len(y),model=arm,readout=fusion,reference_model=ref_model,
                                   reference_readout=ref_readout,**estimates(point-other,draws-ref_draws)))
    return main,paired

def publish():
    main=[];paired=[]
    for task in TASKS:
        rows,folds=cohort(task)
        y=np.array([rows[i]["y"] for part in folds for i in part])
        a,b=calculate(task,y,{arm:predictions(task,arm) for arm in MODELS})
        main.extend(a);paired.extend(b)
    assert len(main)==105 and len(paired)==80
    table(OUT/"metrics.tsv",main)
    table(OUT/"paired.tsv",paired)
    dump(OUT/"verification.json",dict(outer_fold_files=len(TASKS)*len(MODELS)*5,metrics_rows=len(main),
         paired_rows=len(paired),bootstrap_seed=24,draws=2000,
         sha256={n:digest(OUT/n) for n in ("metrics.tsv","paired.tsv","design.json","smoke.json")}))
