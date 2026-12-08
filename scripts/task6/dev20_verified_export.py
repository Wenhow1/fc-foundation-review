"""Emit only rechecked five-fold summaries, one development task at a time."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from sklearn.metrics import roc_auc_score
import numpy as np


def rd(p):
    return json.loads(p.read_text())


def export(base, model, task, head_root=None):
    rows = rd(base/'manifest.json')['tasks'][task]
    expected = {r['key']:(r['fold'],r['y']) for r in rows}
    if head_root is not None:
        root = head_root
        receipt = rd(root / "done.json")
        if model == "fixed-regions":
            audit = rd(root / "audit.json")
            if not audit["independently_recomputed"] or audit["n_per_fusion"] != len(rows):
                raise ValueError("Missing independent fixed-region fold audit")
            if receipt["task"] != task or receipt["ranking_folds"] != 3 or not receipt["development_only"]:
                raise ValueError("Unexpected fixed-region protocol")
        else:
            protocol = rd(root / "protocol.json")
            if (protocol["task"] != task or model != "fullwidth-" + protocol["aggregation"] or
                    receipt["fingerprint"] != protocol["fingerprint"]):
                raise ValueError("Full-width readout protocol differs")
        if receipt["mode"] != "train" or receipt["aggregate_sha256"] != hashlib.sha256((root / "aggregate.csv").read_bytes()).hexdigest():
            raise ValueError("Full-width readout output differs")
        labels = ["P", "R"]
    elif model in ('1L','2L'):
        root=base/model/'train'
        root=root/('only-'+task) if model=='1L' else root
        root=root/task
        labels=['primary']
    elif model in ('H2','H3'):
        root=base/model/'train'/task
        labels=['P','R']
    else:
        root=base/'results'/task
        labels=['P','R']
        if not (root/'done.json').is_file():return None
        if rd(root/'done.json')['smoke']:raise ValueError('unexpected smoke output')
    if model in ('1L','2L','H2','H3') and not all((root/f'fold{i}'/('scores.json' if model[0]=='H' else 'refit/outer.private.json')).exists() for i in range(5)):
        return None
    result=[]
    for mode in labels:
        seen=set();scores=[]
        for fold in range(5):
            d=root/f'fold{fold}'
            if model == "fixed-regions":
                rec = rd(d / mode / "refit" / "result.private.json")
                fit, = rec["fits"]
                people, y, p = rec["eval"], rec["eval_y"], fit["eval_p"]
                check = fit["eval_endpoint"]["AUC"]
            elif head_root is not None:
                rec = rd(d / mode / "refit" / "result.private.json")["evaluated"]
                people, y, p = rec["person"], rec["y"], rec["probability"]
                check = rec["metrics"]["AUC"]
            elif model in ('1L','2L'):
                rec=rd(d/'refit/outer.private.json')
                people,y,p=rec['people'],rec['y'],rec['probability']
                check=rec['metrics']['auc']
            elif model in ('H2','H3'):
                rec=rd(d/(mode+'.private.json'))
                people,y,p=rec['people'],rec['y'],rec['prob']
                check=next(r['AUC'] for r in rd(d/'scores.json') if r['fusion']==mode)
            else:
                with (root/'private/predictions.csv').open() as f:
                    preds=[r for r in csv.DictReader(f) if int(r['fold'])==fold and r['fusion']==mode and r['source']=='outer_test']
                people=[r['person'] for r in preds];y=[int(r['y']) for r in preds];p=[float(r['probability']) for r in preds]
                with (root/'fold_metrics.csv').open() as f:
                    check=next(float(r['AUC']) for r in csv.DictReader(f) if r['fusion']==mode and int(r['fold'])==fold)
            assert len(set(people))==len(people)==len(y)==len(p) and not seen.intersection(people)
            assert all(expected[person]==(fold,label) for person,label in zip(people,y))
            seen.update(people)
            yy=np.array(y);pp=np.array(p)
            assert np.isfinite(pp).all() and ((0<=pp)&(pp<=1)).all()
            auc=float(roc_auc_score(yy,pp));assert abs(auc-check)<1e-8
            h=pp>=.5
            scores.append([auc,float(np.mean(h==yy)),float(np.mean(h[yy==1])),float(np.mean(~h[yy==0]))])
        assert seen==set(expected)
        met={}
        for i,k in enumerate(('AUC','ACC','SEN','SPE')):
            col=[v[i] for v in scores];met[k+'_mean']=statistics.mean(col);met[k+'_sd']=statistics.stdev(col)
        if head_root is not None:
            with (root / "aggregate.csv").open() as fp:
                row = next(r for r in csv.DictReader(fp) if r["fusion"] == mode)
            for reported, actual in met.items():
                metric, stat = reported.split("_")
                field = metric + ("" if metric == "AUC" else "_05") + "_" + stat
                if abs(actual - float(row[field])) > 1e-10:
                    raise ValueError(f"Full-width aggregate check failed for {field}")
        result.append(dict(model=model,task=task,fusion=mode,people=len(seen),folds=5,**met))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('model')
    parser.add_argument('task',choices=('asd','adhd','ucla'))
    parser.add_argument("--head-root", type=Path)
    a=parser.parse_args()
    print(json.dumps(export(a.base,a.model,a.task,a.head_root),allow_nan=False))
