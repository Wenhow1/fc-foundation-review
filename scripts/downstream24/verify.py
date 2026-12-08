"""Recompute the released aggregates from site-private predictions; export counts only."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import confusion_matrix
from cohorts import TASKS, digest


def verify(public,private,output,task,fold):
    spec=json.loads((public/"freeze.json").read_text())[task]
    assert digest(private/(task+".json"))==spec["roster_sha256"]
    roster=json.loads((private/(task+".json")).read_text())
    keyed={r["key"]:r for r in roster}
    ids=(public/task/f"fold{fold}.txt").read_text().splitlines()
    assert len(ids)==len(set(ids))
    table=list(csv.DictReader((output/"metrics.tsv").open(),delimiter="\t"))
    methods=sorted({r["method"] for r in table})
    checked=0
    for method in methods:
        with np.load(output/f"{method}_{fold}.private.npz",allow_pickle=False) as z:
            y,p=z["y"],z["p"]
            assert z["keys"].tolist()==ids and [keyed[k]["y"] for k in ids]==y.tolist()
        if TASKS[task][1]=="regression":
            expected=dict(MAE=np.abs(y-p).mean(),Pearson_r=np.corrcoef(y,p)[0,1])
        else:
            auc=[]
            for k,score in enumerate(p.T):
                target=y==k
                n=target.sum()
                auc.append((rankdata(score)[target].sum()-n*(n+1)/2)/(n*(len(y)-n)))
            cm=confusion_matrix(y,p.argmax(1))
            expected=dict(AUROC=np.mean(auc),balanced_accuracy=np.mean(cm.diagonal()/cm.sum(1)))
        actual={r["metric"]:float(r["estimate"]) for r in table if r["method"]==method and r["fold"]==str(fold)}
        assert expected.keys()==actual.keys()
        np.testing.assert_allclose([actual[k] for k in expected],list(expected.values()),rtol=0,atol=1e-12)
        checked+=len(expected)
    return dict(metrics_checked=checked,methods=methods,test_people=len(ids),
                test_labels=dict(Counter(keyed[k]["y"] for k in ids)),
                pretrain_overlap=dict(Counter(keyed[k]["pretrain"] for k in ids)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("public","private","output"):
        p.add_argument(name,type=Path)
    p.add_argument("task",choices=TASKS)
    p.add_argument("fold",type=int)
    print(json.dumps(verify(**vars(p.parse_args())),indent=2))
