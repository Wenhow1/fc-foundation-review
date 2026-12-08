"""CPU reference: fold-local fixed AAL116 region selection and full-width L2 logistic regression."""
import argparse
import fcntl
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dev20_h1 as h
import fullwidth_topk as source


PLAN = {
    "name": "fixed-region L2 logistic regression on original Clean/full E20",
    "data": "development only, registered outer five and grouped stratified inner three, seed 25",
    "ranking": "Within each candidate-fitting population, cross-fit each region using three fresh "
               "person/group folds. Fit an L2 logistic model C=1 on that fold's training people. "
               "Rank by pooled person OOF AUC, ties by ascending AAL116 row. Exclude regions absent "
               "from all three training partitions combined. An absent region in one partition "
               "predicts that training partition's weighted class prior.",
    "scaling": "Training-covered, equal-person weighted regional mean, missing coverage imputed to "
               "that mean (centered zero). One training RMS L2 norm for one ranker or concatenated head. "
               "All 1024 coordinates retained. Gram coordinates compute the exact linear L2 model.",
    "selection": "For each of three inner training folds rank regions using only that fold's people "
                 "and their internal three-way OOF scores. Evaluate every K=16,32 and nine C values "
                 "on the corresponding held-out people. Maximize pooled inner OOF AUC; exact ties "
                 "prefer smaller K, then smaller C. Recompute ranking on all outer-training people, "
                 "then refit chosen K and C. Select Youden threshold on chosen inner OOF probabilities.",
    "fusion": "P fits atlas views with inverse view-count weights and averages probabilities per "
              "person. R averages each full-width regional vector within person over supporting atlases.",
    "endpoints": "AUC, ACC at 0.5, SEN, SPE, balanced accuracy, log loss and secondary training-side "
                 "Youden. Store train in-sample, inner validation, outer training and held-out per-person "
                 "probabilities with private roster. LR curves are solver endpoints. Save ranking "
                 "cross-fit predictions, region AUCs, selected rows and linear-head fit iterations.",
    "scope": "Three separate development diseases. No sealed/external data. Fixed region and linear "
             "head are a joint reference versus person-specific neural readouts.",
    "encoder_sha256": source.ENCODER, "development_sha256": source.DEVELOPMENT,
    "manifest_sha256": source.MANIFEST, "bank_sha256": source.BANKS,
    "K": list(source.KS), "C": list(h.CS), "cpu_threads": 1,
}


def freeze(out):
    receipt = dict(plan=PLAN, script_sha256=h.digest(Path(__file__).read_bytes()),
                   helper_sha256=h.digest(Path(h.__file__).read_bytes()),
                   bank_definitions_sha256=h.digest(Path(source.__file__).read_bytes()),
                   sklearn=h.sklearn.__version__, numpy=np.__version__)
    receipt["fingerprint"] = h.digest(h.serialize(receipt))
    p = out / "plan.json"
    if p.exists():
        h.check(h.read(p) == receipt, "Frozen CPU plan/code differs; use a new output directory")
    else:
        h.write(p, receipt)
    return receipt["fingerprint"]


def probabilities(x, ev, y, weights, c):
    if not np.any(x):
        prior = float(np.average(y, weights=weights))
        return np.full(len(x), prior), np.full(len(ev), prior), 0
    lr = LogisticRegression(C=c, max_iter=2000, tol=1e-8, solver="lbfgs")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr.fit(x, y, sample_weight=weights)
    return lr.predict_proba(x)[:, 1], lr.predict_proba(ev)[:, 1], int(lr.n_iter_[0])


class Bank:
    def __init__(self, values, support, owners, weights):
        self.x, self.mask, self.owner, self.w = values, support, owners, weights

    def regional(self, region, a, b):
        arr = self.x[region]
        covered = self.mask[a, region]
        weight = self.w[a] * covered
        if not weight.any():
            return np.zeros((len(a),1)), np.zeros((len(b),1))
        mean = np.average(arr[a], weights=weight, axis=0)
        left = (arr[a] - mean) * covered[:, None]
        right = (arr[b] - mean) * self.mask[b, region, None]
        return left, right

    def views(self, people):
        return np.flatnonzero(np.isin(self.owner, people))


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def rank(folder, bank, y, keys, groups, train, tag):
    """Each validation member gets exactly one internal OOF score for every ROI."""
    folder.mkdir(parents=True, exist_ok=True)
    finish = folder / "ranking.private.json"
    if finish.exists():
        r = h.read(finish)
        h.check(r["train"] == keys[train].tolist() and r["tag"] == tag, "Invalid cached ranking")
        return r["ranking_0based"]
    oof = np.full((len(y), h.NREG), np.nan)
    for split, (tr, ev) in enumerate(h.inner_partition(train, y, groups)):
        path = folder / f"rank{split}.private.npz"
        a, b = bank.views(tr), bank.views(ev)
        if not path.exists():
            train_p, valid_p = np.empty((len(tr), h.NREG)), np.empty((len(ev), h.NREG))
            steps = np.empty(h.NREG, dtype=np.int64)
            for i in range(h.NREG):
                left, right = bank.regional(i, a, b)
                length = np.einsum("ij,ij->i", left, left)
                scale = max(float(np.sqrt(np.average(length, weights=bank.w[a]))), 1e-6)
                p, q, steps[i] = probabilities(left / scale, right / scale, y[bank.owner[a]], bank.w[a], 1.)
                train_p[:, i] = h.average_person(p, bank.owner[a], tr)
                valid_p[:, i] = h.average_person(q, bank.owner[b], ev)
            save_npz(path, train_person=keys[tr], validation_person=keys[ev], train_y=y[tr],
                     validation_y=y[ev], train_p=train_p, validation_p=valid_p, iterations=steps)
        with np.load(path, allow_pickle=False) as z:
            h.check(np.array_equal(z["train_person"], keys[tr]) and np.array_equal(z["validation_person"],keys[ev]),
                    "Invalid ranker cache identities")
            oof[ev] = z["validation_p"]
            regional_end = []
            for i, count in enumerate(z["iterations"]):
                regional_end.append(dict(roi=i+1, iterations=int(count),
                                         train=stats(y[tr],z["train_p"][:,i]),
                                         validation=stats(y[ev],oof[ev,i])))
            h.write(folder / f"rank{split}.endpoints.json", regional_end)
    h.check(np.isfinite(oof[train]).all(), "Incomplete regional OOF predictions")
    present = bank.mask[bank.views(train)].any(0)
    auc = [float(roc_auc_score(y[train], oof[train,i])) for i in range(h.NREG)]
    ordering = sorted(np.flatnonzero(present).tolist(), key=lambda i: (-auc[i], i))
    h.check(len(ordering) >= max(source.KS), "Too few train-supported regions")
    h.write(finish, dict(tag=tag, train=keys[train].tolist(), ranking_0based=ordering,
                         auc_by_1based_AAL_order=auc, ranker_C=1, inner_seed=h.INNER_SEED,
                         source="three_fold_train_side_person_OOF_AUC"))
    return ordering


def stats(y, p):
    m = h.metrics(y, p, 0.5)
    return {name:m[name] for name in ("n","AUC","ACC_05","SEN_05","SPE_05","BA_05","loss")}


def gram_coordinates(bank, reg, tr, ev):
    # Sum exact per-ROI dot products. No truncation/PCA, no dense K*1024 feature copy.
    a, b = bank.views(tr), bank.views(ev)
    gram = np.zeros((len(a), len(a)))
    cross = np.zeros((len(b), len(a)))
    for i in reg:
        left, right = bank.regional(i, a, b)
        gram += left @ left.T
        cross += right @ left.T
    scale = max(float(np.average(gram.diagonal(), weights=bank.w[a])), 1e-12)
    eig, u = np.linalg.eigh(gram / scale)
    keep = eig > max(1., eig[-1]) * 1e-12
    if not keep.any():
        return np.zeros((len(a),1)), np.zeros((len(b),1)), a, b
    root = np.sqrt(eig[keep])
    return u[:,keep]*root, ((cross / scale) @ u[:,keep]) / root, a, b


def fit_split(folder, bank, y, keys, groups, tr, ev, candidates, tag):
    done = folder / "result.private.json"
    if done.exists():
        rec = h.read(done)
        h.check(rec["train"] == keys[tr].tolist() and rec["eval"] == keys[ev].tolist() and
                rec["tag"] == tag and [(r["k"],r["C"]) for r in rec["fits"]] == candidates,
                "Cached head fit differs from plan")
        return rec
    order = rank(folder, bank, y, keys, groups, tr, tag)
    fits = []
    for k in sorted({k for k,c in candidates}):
        reg = sorted(order[:k])
        left, right, a, b = gram_coordinates(bank, reg, tr, ev)
        for _, c in [pair for pair in candidates if pair[0] == k]:
            tp, ep, steps = probabilities(left, right, y[bank.owner[a]], bank.w[a], c)
            train_p = h.average_person(tp, bank.owner[a], tr)
            eval_p = h.average_person(ep, bank.owner[b], ev)
            fits.append(dict(k=k,C=c,iterations=steps,train_p=train_p.tolist(),eval_p=eval_p.tolist(),
                             train_endpoint=stats(y[tr],train_p),eval_endpoint=stats(y[ev],eval_p),
                             selected_roi_ids_1based=[i+1 for i in reg]))
    result = dict(tag=tag, seed=h.INNER_SEED, train=keys[tr].tolist(), eval=keys[ev].tolist(),
                  train_y=y[tr].tolist(), eval_y=y[ev].tolist(), fits=fits)
    h.write(done,result)
    return result


def banks(job, task, small):
    h.check(h.digest((job/"manifest.json").read_bytes()) == source.MANIFEST, "Unexpected manifest")
    manifest, rows = h.roster(job,task,False)
    receipt = h.read(job/"results"/task/"done.json")
    h.check(manifest["development_sha256"] == source.DEVELOPMENT and
            receipt["model"] == "V2-full-2L-E20/AAL116-filled/H1" and
            receipt["bank_sha256"] == source.BANKS[task], "Unexpected source receipt")
    x,owner,support,sha = h.source_bank(job,rows)
    h.check(sha == source.BANKS[task], "Frozen bank verification failed")
    if small:
        _, small_rows = h.roster(job, task, True)
        wanted = {r["key"] for r in small_rows}
        keep=np.array([r["key"] in wanted for r in rows])
        view=keep[owner]
        x,support,owner=x[:,view],support[view],np.cumsum(keep)[owner[view]]-1
        rows=small_rows
    ids, starts, counts = np.unique(owner,return_index=True,return_counts=True)
    coverage = np.add.reduceat(support.astype(np.int32), starts, axis=0)
    r = np.add.reduceat(x,starts,axis=1)
    r /= np.maximum(coverage.T,1)[:,:,None]
    return rows, {"P":Bank(x,support,owner,np.repeat(1./counts,counts)), "R":Bank(r,coverage>0,ids,np.ones(len(ids)))}


def run(args, fp):
    out = args.output / args.mode / args.task
    out.mkdir(parents=True,exist_ok=True)
    file = out/"done.json"
    if file.exists():
        receipt = h.read(file)
        h.check(receipt["fingerprint"] == fp and receipt["aggregate_sha256"] == h.digest((out/"aggregate.csv").read_bytes()),
                "Completion receipt mismatch")
        return
    rows, variants = banks(args.source,args.task,args.mode=="smoke")
    keys=np.array([r["key"] for r in rows]);y=np.array([r["y"] for r in rows]);folds=np.array([r["fold"] for r in rows])
    groups=np.array([r.get("group") or r["key"] for r in rows])
    pairs=[(k,c) for k in source.KS for c in h.CS]
    outer,endpoint=[],[]
    held={m:[] for m in h.MODES}
    for fold in range(5):
        tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        for mode in h.MODES:
            base=out/f"fold{fold}"/mode
            tag=dict(task=args.task,fusion=mode,fold=fold,model=PLAN["name"],seed=h.INNER_SEED)
            oof={pair:np.full(len(y),np.nan) for pair in pairs}
            for i,(a,b) in enumerate(h.inner_partition(tr,y,groups)):
                item=dict(**tag,inner_fold=i,source="inner_validation")
                h.write(out/"progress.json",dict(**item,time=time.time()))
                rec=fit_split(base/f"inner{i}",variants[mode],y,keys,groups,a,b,pairs,item)
                for r in rec["fits"]:
                    oof[r["k"],r["C"]][b]=r["eval_p"]
                    for kind,m in (("inner_train_in_sample",r["train_endpoint"]),("inner_validation",r["eval_endpoint"])):
                        endpoint.append(dict(**tag,inner_fold=i,source=kind,K=r["k"],C=r["C"],
                                             iterations=r["iterations"],**m))
            h.check(all(np.isfinite(v[tr]).all() and np.isnan(v[te]).all() for v in oof.values()),
                    "Invalid inner OOF coverage")
            auc={p:float(roc_auc_score(y[tr],oof[p][tr])) for p in pairs}
            winner=max(pairs,key=auc.get)
            cut=h.threshold(y[tr],oof[winner][tr])
            h.write(base/"selection.private.json",dict(**tag,K=winner[0],C=winner[1],cut=cut,
                    train=keys[tr].tolist(),y=y[tr].tolist(),oof=oof[winner][tr].tolist(),
                    candidates=[dict(K=k,C=c,AUC=auc[k,c]) for k,c in pairs]))
            item=dict(**tag,inner_fold=-1,source="outer_test")
            h.write(out/"progress.json",dict(**item,time=time.time()))
            rec=fit_split(base/"refit",variants[mode],y,keys,groups,tr,te,[winner],item)
            fit=rec["fits"][0]
            held[mode].extend(rec["eval"])
            outer.append(dict(**tag,K=winner[0],C=winner[1],train_youden=cut,**h.metrics(y[te],fit["eval_p"],cut)))
            for kind,m,steps in (("outer_train_in_sample",fit["train_endpoint"],fit["iterations"]),
                                 ("outer_test",fit["eval_endpoint"],fit["iterations"]),
                                 ("inner_validation_OOF",stats(y[tr],oof[winner][tr]),None)):
                endpoint.append(dict(**tag,inner_fold=-1,source=kind,K=winner[0],C=winner[1],iterations=steps,**m))
            print(f"{args.task} {mode} fold {fold} complete",flush=True)
    summary=[]
    for mode in h.MODES:
        h.check(sorted(held[mode])==sorted(keys.tolist()), "Outer held-out people not evaluated exactly once")
        recs=[r for r in outer if r["fusion"]==mode]
        row=dict(task=args.task,model=PLAN["name"],fusion=mode,n=len(keys),folds=5)
        for name in ("AUC","ACC_05","BA_05","SEN_05","SPE_05","loss","ACC_youden","SEN_youden","SPE_youden","BA_youden"):
            v=[r[name] for r in recs]
            row[name+"_mean"]=float(np.mean(v));row[name+"_sd"]=float(np.std(v,ddof=1))
        summary.append(row)
    h.table(out/"fold_metrics.csv",outer);h.table(out/"loss_endpoints.csv",endpoint);h.table(out/"aggregate.csv",summary)
    h.write(file,dict(task=args.task,mode=args.mode,fingerprint=fp,aggregate_sha256=h.digest((out/"aggregate.csv").read_bytes()),
                      development_only=True,n=len(keys),outer_folds=5,inner_folds=3,ranking_folds=3))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=("plan","smoke","train"),required=True)
    p.add_argument("--task",choices=source.BANKS)
    args=p.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode!="plan":
            h.check(args.task and (args.output/"plan.json").is_file(), "Freeze the prescoring plan first")
        fp=freeze(args.output)
        if args.mode=="plan":
            return
        local=Path(tempfile.gettempdir())/f"fc-region-lr-{os.getuid()}-{args.mode}-{args.task}.lock"
        with local.open("a") as unit,threadpool_limits(limits=1):
            fcntl.flock(unit,fcntl.LOCK_EX|fcntl.LOCK_NB)
            h.write(args.output/"aal116_labels.json",dict(id_base=1,labels=source.LABELS))
            run(args,fp)


if __name__ == "__main__":
    main()
