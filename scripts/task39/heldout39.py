"""School CPU. Use task 38's signed unseen panels and the post-attention ROI state."""
import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import train39 as train
import heldout38 as ref

ROOT = Path(os.environ["TASK39_ROOT"])


def summarize(data):
    retrieval = []
    distances = defaultdict(list)
    for panel, dataset in sorted({key[:2] for key in data}):
        atlases = sorted(a for p, ds, a in data if (p, ds) == (panel, dataset))
        for a, b in itertools.combinations(atlases, 2):
            left, right = (data[panel, dataset, atlas] for atlas in (a, b))
            people = sorted(left.keys() & right.keys())
            if not people:
                continue
            x, y = (np.stack([side[k] for k in people]).astype(float) for side in (left,right))
            similarity = ref.unit(x) @ ref.unit(y).T
            for key, value in zip(people, 2-2*np.clip(similarity.diagonal(),-1,1)):
                distances[panel,key].append(value)
            for mode in ("raw","centered"):
                if mode == "centered" and len(people)<2:
                    continue
                scores = similarity if mode=="raw" else ref.unit(x-x.mean(0)) @ ref.unit(y-y.mean(0)).T
                for src,dst,s in ((a,b,scores),(b,a,scores.T)):
                    top1,top5=ref.hits(s)
                    n=len(people)
                    retrieval.append(dict(panel=panel,dataset=dataset,source=src,target=dst,mode=mode,n=n,
                                          top1=top1,top5=top5,chance1=1/n,chance5=min(5,n)/n))
    pts=[(p,k,np.mean(v)) for (p,k),v in sorted(distances.items())]
    return retrieval,pts


def encode(arm):
    dest=ROOT/arm
    ckpath=dest/"heldout-final.pt"
    from materials import verify_bank
    verify_bank(train.BANK)
    ck=torch.load(ckpath,map_location="cpu",weights_only=False)
    assert len(ck["history"])==10 and ck["config"]["knowledge_arm"]==arm
    for name in ("domains.tsv","text.npz","index.json"):
        assert train.sha(train.BANK/name)==ck["binding"]["files"][name]
    net=train.Model(arm).eval()
    net.load_state_dict(ck["model"])
    data=defaultdict(dict)
    with torch.inference_mode():
        for panel,ds,key,views in ref.panels():
            for a,(fc,xyz) in views.items():
                cell=ds+"/"+a
                g=train.x0.prepare(fc,torch.zeros_like(fc,dtype=torch.bool),xyz,
                                   [train.e.membership(cell,s,False) for s in train.e.B],"M5").fine
                m=torch.cat([train.e.membership(cell,s,False) for s in ("Schaefer100","TianS1")],1)
                _,h=net.states(g,cell,m)
                mass=m.sum(0)
                common=(m.T@h)/torch.where(mass>0,mass,1)[:,None]
                data[panel,ds,a][key]=common.flatten().numpy()
    rows,pts=summarize(data)
    coverage={p:sum(q==p for q,k,v in pts) for p in ("72","217")}
    assert coverage["72"]==72 and 0<coverage["217"]<=217
    np.savez(dest/"alignment.private.npz",panel=[p for p,k,v in pts],keys=[k for p,k,v in pts],
             loss=[v for p,k,v in pts])
    train.e.dump(dest/"heldout_retrieval.json",dict(checkpoint_sha256=train.sha(ckpath),
                 panel_implementation_sha256=train.sha(Path(ref.__file__)),
                 adhd_uniform_manifest=ref.UNIFORM_INDEX_SHA,coverage=coverage,retrieval=rows))


def run(arm):
    dest=ROOT/arm
    x0=ref.ROOT/"X0"
    receipt=dest/"heldout_retrieval.json"
    baseline=json.loads((x0/"heldout_retrieval.json").read_text())
    assert baseline["coverage"]=={"72":72,"217":179}
    assert baseline["adhd_uniform_manifest"]==ref.UNIFORM_INDEX_SHA
    prior=json.loads(receipt.read_text()) if receipt.exists() else {}
    if (prior.get("checkpoint_sha256")!=train.sha(dest/"heldout-final.pt")
            or prior.get("panel_implementation_sha256")!=train.sha(Path(ref.__file__))):
        encode(arm)
    assert json.loads(receipt.read_text())["coverage"]==baseline["coverage"]
    # The reference implementation checks participant keys and panel membership before
    # its within-panel paired bootstrap. Keep the reference files in their owner directory.
    link=ROOT/"X0"
    if not link.exists():
        link.symlink_to(x0,target_is_directory=True)
    assert link.resolve()==x0.resolve()
    with patch.object(ref,"ROOT",ROOT):
        ref.paired(arm,"X0")
    path=dest/"heldout_vs_X0.json"
    result=json.loads(path.read_text())
    result.pop("pass1",None)
    result["use"]="未参训人员跨图谱诊断，独立于 K1 成立门槛"
    train.e.dump(path,result)


if __name__=="__main__":
    torch.set_num_threads(1)
    assert sys.argv[1] in ("K1","K1P")
    run(sys.argv[1])
