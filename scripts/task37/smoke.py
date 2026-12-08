import time
from experiment import *
from summary37 import calculate

@torch.inference_mode()
def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getpriority(os.PRIO_PROCESS,0)>0
    torch.set_num_threads(1)
    freeze()
    start=time.monotonic()
    scans,_=sources()
    seen={}
    # Exercise every admitted dataset/atlas matrix bank and all three frozen encoders.
    for seed in HASHES:
        enc=model(seed)
        for task in ("asd","adhd","sz_cobre","sz_ucla"):
            rows,_=cohort(task)
            row=next(r for r in rows if task!="adhd" or "replace" in scans["people"][r["key"]])
            for atlas,v in views(row,atlases(task)).items():
                x=vector(v,enc)
                assert x.shape==(len(v[0])*512,) and np.isfinite(x).all()
                seen[f"{row['ds']}/{atlas}"]=x.size
    # Test real train-only regularization, concatenation and probability averaging on a fixed outer fold.
    task="sz_cobre"
    rows,parts=cohort(task)
    tr0=sum(parts[1:],[])
    def sample(pool,n):
        return [i for c in (0,1) for i in [j for j in pool if rows[j]["y"]==c][:n]]
    train=sample(tr0,6);test=sample(parts[0],3)
    ids=train+test
    tr=np.arange(len(train));te=np.arange(len(train),len(ids))
    y=np.array([rows[i]["y"] for i in ids])
    local=[rows[i] for i in train];ip=assign(local,3,25);check_folds(local,ip,False)
    inner=[(np.setdiff1d(tr,tr[idx]),tr[idx]) for idx in ip]
    data={}
    enc=model(11)
    for arm,extractor in (("raw",None),("11",enc)):
        bank={a:[] for a in atlases(task)}
        for i in ids:
            for a,v in views(rows[i],atlases(task)).items():
                bank[a].append(vector(v,extractor))
        bank={a:np.stack(b) for a,b in bank.items()}
        bank["concat"]=np.concatenate(list(bank.values()),axis=1)
        data[arm]={a:linear(x,y,tr,te,inner,False,False)[0] for a,x in bank.items()}
        data[arm]["prob_mean"]=np.mean([data[arm][a] for a in atlases(task)],axis=0)
    # Identical-seed inputs are a unit check for averaging and paired sampling only.
    records,pairs=calculate(task,y[te],dict(data,**{"12":data["11"],"13":data["11"]}))
    assert len(records)==20 and len(pairs)==16
    for a in atlases(task):
        sm=[r for r in records if r["readout"]==a and r["model"] in ("11","mean_11_12_13")]
        assert np.isclose(sm[0]["AUROC"],sm[1]["AUROC"])
    dump(OUT/"smoke.json",dict(device="cpu",seed_checks=list(HASHES),verified_feature_widths=seen,
         real_outer_train=len(train),real_outer_test=len(test),nested_train_folds=3,
         checked_readouts=["single","concat","prob_mean"],duration_seconds=round(time.monotonic()-start,2)))

if __name__=="__main__":
    main()
