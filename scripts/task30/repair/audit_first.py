"""Read the signed first-round baseline predictions and validation histories, aggregate only."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common import *
from preflight import data
from report import score

def run():
    report={}
    for task in TASKS:
        spec,rows,folds,views=data(task)
        iu=np.triu_indices(len(views[0][0]),1)
        upper=np.stack([v[0].numpy()[iu] for v in views])
        table=report[task]=dict(atlas=spec["atlas"],n=len(rows),positive=sum(r["y"] for r in rows),
              input="raw Pearson r; no FC z-scoring",edge_mean=float(upper.mean()),edge_sd=float(upper.std()),
              diag_mean=float(np.mean([v[0].diag().mean().item() for v in views])),methods={})
        for m in BASELINES:
            d=PRIVATE/"fits"/name(task,m,11,1)
            byfold=[]
            for k,ix in enumerate(folds):
                with np.load(d/f"fold{k}.npz",allow_pickle=False) as z:
                    assert z["keys"].tolist()==[rows[i]["key"] for i in ix]
                    assert z["y"].tolist()==[rows[i]["y"] for i in ix]
                    y,p=z["y"],z["p"]
                curves={}
                for path in sorted((d/f"fold{k}").glob("lr*/last.pt")):
                    ck=torch.load(path,weights_only=False,map_location="cpu")
                    curves[path.parent.name]=[float(h["score"]) for h in ck["hist"]]
                    del ck
                byfold.append(dict(fold=k,auc=float(roc_auc_score(y,p[:,1])),score_sd=float(p[:,1].std()),
                                   predicted_asd_fraction=float((p.argmax(1)==1).mean()),validation_auc=curves,
                                   chosen=read(d/f"fold{k}.json")))
            table["methods"][m]=byfold
    dump(RUN/"repair/diagnosis/first_round_audit.json",report)
if __name__=="__main__":
    run()
