"""Read all matched inner/outer scores and emit only cohort aggregates."""
import csv
from pathlib import Path
import sys

import numpy as np
from data_b7 import RUN,TASKS,SEEDS,cohort,directory,h1,read,dump,digest
from metrics40 import youden,weights,measure
from report import table

HEADS=("H1","H2","H3","H4","H5")
METRICS=("AUROC","ACC","sensitivity","specificity")
OUT=RUN/"reports"
ORDER=("asd","adhd","sz_cobre","sz_ucla","sz_pooled")


def margin_youden(y,scores):
    cuts=np.unique(np.r_[scores,0.,np.nextafter(scores.max(),np.inf)])
    pos=np.sort(scores[y==1]);neg=np.sort(scores[y==0])
    obj=np.searchsorted(neg,cuts)*len(pos)-np.searchsorted(pos,cuts)*len(neg)
    ties=cuts[obj==obj.max()]
    return ties[np.lexsort((-ties,np.abs(ties)))[0]]


def pooled(t,arm,head,y,w):
    pred=np.full(len(y),np.nan);hit=np.zeros(len(y),bool)
    parts=["raw"] if arm=="raw" else [f"{arm}_{s}" for s in SEEDS]
    for k in range(5):
        outer=[];inner=[]
        with np.load(h1(t,"raw",k)) as base:tr,te=base["tr"],base["te"]
        assert np.array_equal(tr,np.setdiff1d(np.arange(len(y)),te)) and np.isnan(pred[te]).all()
        for a in parts:
            path=h1(t,a,k) if head=="H1" else directory(t,a)/head/f"fold{k}.npz"
            with np.load(path) as z:
                assert np.array_equal(te,z["te"]) and np.array_equal(tr,z["tr"])
                assert z["inner"].shape==tr.shape and z["test"].shape==te.shape
                assert np.isfinite(z["inner"]).all() and np.isfinite(z["test"]).all()
                outer.append(z["test"]);inner.append(z["inner"])
        avg=np.mean(inner,axis=0)
        threshold=(margin_youden if head in ("H2","H3","H4") else youden)(y[tr],avg)
        pred[te]=np.mean(outer,axis=0);hit[te]=pred[te]>=threshold
    assert np.isfinite(pred).all()
    return measure(y,pred,hit,w)[0][:,[0,1,3,4]]


def fields(x):
    out={}
    for j,m in enumerate(METRICS):
        v=x[1:,j];v=v[np.isfinite(v)];assert len(v)==2000
        out[m]=x[0,j];out[m+"_lo"],out[m+"_hi"]=np.quantile(v,[.025,.975])
    return out


def generate():
    main=[];secondary=[];diff=[];extra=[];flags=[]
    with (RUN/"h1_reference.tsv").open() as f:
        baseline={(r["task"],r["model"]):r for r in csv.DictReader(f,delimiter="\t") if r["rule"]=="youden" and r["model"] in ("raw","V4_mean")}
    for t in ORDER:
        _,y=cohort(t);w=weights(len(y));bank={}
        for arm in ("raw","V4","S2"):
            for head in HEADS:
                vals=pooled(t,arm,head,y,w);bank[arm,head]=vals
                r=dict(task=t,n=len(y),feature=arm,head=head,**fields(vals))
                if arm!="S2":main.append(r)
                if arm!="V4":secondary.append(r)
                if head=="H1" and arm!="S2":
                    ref=baseline[t,"raw" if arm=="raw" else "V4_mean"]
                    for m in METRICS:np.testing.assert_allclose(r[m],float(ref[m]),rtol=0,atol=1e-12)
        def compare(dst,a,h,b,g):
            dst.append(dict(task=t,n=len(y),feature=a,head=h,reference_feature=b,reference_head=g,**fields(bank[a,h]-bank[b,g])))
        for a in ("raw","V4","S2"):
            for h in HEADS[1:]:compare(diff,a,h,a,"H1")
        for a in ("V4","S2"):
            for h in HEADS:compare(diff,a,h,"raw",h)
        for h in ("H3","H4","H5"):compare(extra,"raw",h,"V4","H1")
    for a in ("raw","V4","S2"):
        for h in HEADS[1:]:
            rr=[r for r in diff if r["feature"]==r["reference_feature"]==a and r["head"]==h]
            assert len(rr)==5
            delta=float(np.mean([r["AUROC"] for r in rr]));n=sum(r["AUROC_lo"]>0 for r in rr)
            flags.append(dict(feature=a,head=h,mean_AUROC_delta=delta,positive_lower_bounds=int(n),flag=bool(delta>0 and n>=2)))
    outputs={"main.tsv":(main,50),"secondary.tsv":(secondary,50),"paired.tsv":(diff,110),"raw_nonlinear_vs_V4_H1.tsv":(extra,15),"flags.tsv":(flags,12)}
    for name,(rows,n) in outputs.items():
        assert len(rows)==n;table(OUT/name,rows)
    txt=["# B7 · 分类头对照结果","","主表继续采用 H1。每项结论依据五折合并的按人配对差；使用内层 Youden 阈值。以下区间为 AUROC 差的 95% 区间。","",
         "|队列|H1 恒定 V4 − FC|H2 恒定 V4 − FC|H3 恒定 V4 − FC|H4 恒定 V4 − FC|H5 恒定 V4 − FC|","|---|---|---|---|---|---|"]
    def cell(r):return f"{r['AUROC']:+.3f} [{r['AUROC_lo']:+.3f}, {r['AUROC_hi']:+.3f}]"
    for t in ORDER:
        vals=[cell(r) for r in diff if r["task"]==t and r["feature"]=="V4" and r["reference_feature"]=="raw"]
        txt.append("|"+"|".join([t,*vals])+"|")
    txt+=["","|队列|原始 FC H3 − V4 H1|原始 FC H4 − V4 H1|原始 FC H5 − V4 H1|","|---|---|---|---|"]
    for t in ORDER:txt.append("|"+"|".join([t,*[cell(r) for r in extra if r["task"]==t]])+"|")
    txt+=["","达到预定提示条件的组合为 "+("、".join(f"{r['feature']} {r['head']}" for r in flags if r["flag"]) or "无")+"。","",
          "[恒定 V4 主比较](main.tsv) · [S2 次要比较](secondary.tsv) · [配对差](paired.tsv) · [原始 FC 非线性头与 V4 H1](raw_nonlinear_vs_V4_H1.tsv) · [提示条件](flags.tsv) · [预注册](README.md)"]
    (OUT/"results.md").write_text("\n".join(txt)+"\n")
    dump(OUT/"verification.json",dict(frozen_folds=25,bootstrap=2000,rows={n:k for n,(_,k) in outputs.items()},sha256={n:digest(OUT/n) for n in [*outputs,"results.md"]}))
    dump(RUN/"status.json",dict(state="complete",verified=True))


if __name__=="__main__":generate()
