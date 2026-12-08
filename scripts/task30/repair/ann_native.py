"""Legacy Caffe environment entry. Execute the original ann4brains net and solver generators."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

RUN=Path("/root/autodl-tmp/fc/runs/task30")
D=RUN/"repair"
sys.path.insert(0,str(D/"upstream/ann"))
import caffe
from ann4brains.nets import BrainNetCNN
from ann4brains.utils.h5_utils import caffe_write_h5

def dump(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)

def main(smoke=False,lower=False):
    caffe.set_mode_cpu()
    caffe.set_random_seed(333)
    np.random.seed(333)
    tag="ann_smoke" if smoke else ("ann_lower_lr" if lower else "ann_author")
    dest=RUN/"private"/tag
    dest.mkdir(parents=True,exist_ok=True)
    os.chdir(str(dest))
    path=RUN/"private/author_cc200.private.npz"
    receipt=json.loads((D/"diagnosis/cc200_preparation.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt["private_sha256"]
    z=np.load(str(path),allow_pickle=False)
    x=z["fc"][:,None];y=z["y"];site=z["site"]
    a,b=int(.7*len(y)),int(.1*len(y))
    tr,remain=next(StratifiedShuffleSplit(1,train_size=a,test_size=len(y)-a,random_state=42).split(y,site))
    ti,vi=next(StratifiedShuffleSplit(1,test_size=len(y)-a-b,random_state=1100).split(remain,site[remain]))
    va,te=remain[vi],remain[ti]
    if smoke:
        tr=tr[:14];va=va[:4];te=te[:4]
    hot=np.eye(2,dtype=np.float32)[y]
    for name,ix in [("train",tr),("val",va)]:
        caffe_write_h5(str(dest/(name+".h5")),x[ix],hot[ix])
    arch=[["e2e",dict(n_filters=32,kernel_h=200,kernel_w=200)],["e2n",dict(n_filters=64,kernel_h=1,kernel_w=200)],
          ["dropout",dict(dropout_ratio=.5)],["relu",dict(negative_slope=.33)],["fc",dict(n_filters=30)],
          ["relu",dict(negative_slope=.33)],["out",dict(n_filters=2)]]
    model=BrainNetCNN("cc200",arch,hardware="cpu")
    model.set_data_dependent_pars(x[va])
    if lower:
        model.pars["base_learning_rate"]=0.0001
    model.pars.update(dir_snapshots=str(dest),dir_caffe_proto=str(dest))
    model.create_prototxts(str(dest/"train.h5.txt"),str(dest/"val.h5.txt"))
    # The upstream solver hardcodes GPU in prototxt even for its CPU option.
    p=Path(model.solver_proto)
    p.write_text(p.read_text().replace("solver_mode: GPU","solver_mode: CPU"))
    solver=caffe.SGDSolver(str(p))
    snapshots=list(dest.glob("cc200_iter_*.solverstate"))
    if snapshots:
        solver.restore(str(max(snapshots,key=lambda p:int(p.stem.split("_")[-1]))))
    ev=caffe.Net(model.deploy_proto,caffe.TEST)
    ev.share_with(solver.net)
    def score(ix):
        scores=[]
        for i in ix:
            ev.blobs["data"].data[:]=x[i]
            scores.append(ev.forward()["out"].copy().reshape(-1))
        v=np.asarray(scores,dtype=np.float64)
        if not np.isfinite(v).all():
            raise FloatingPointError("nonfinite class output")
        return dict(auc=float(roc_auc_score(y[ix],v[:,1]-v[:,0])) if len(np.unique(y[ix]))==2 else None,
                    loss=float(((v-hot[ix])**2).sum(1).mean()/2),sd=float((v[:,1]-v[:,0]).std()))
    comp=D/"diagnosis"
    curve_file=comp/(tag+".curve.json")
    curve=json.loads(curve_file.read_text()) if curve_file.exists() else []
    curve=[r for r in curve if r["step"]<=solver.iter]
    end=1 if smoke else model.pars["max_iter"]
    checkpoints=[1,2,5,10,25,50]+list(range(100,end+1,100))+[end]
    while solver.iter<end:
        solver.step(min(v for v in checkpoints if v>solver.iter)-solver.iter)
        try:
            curve.append(dict(step=int(solver.iter),train=score(tr[::max(1,len(tr)//100)]),validation=score(va)))
        except FloatingPointError as error:
            curve.append(dict(step=int(solver.iter),error=str(error)))
            dump(curve_file,curve)
            dump(comp/(tag+".json"),dict(state="diverged",iterations=int(solver.iter),lr=model.pars["base_learning_rate"],error=str(error)))
            return
        dump(curve_file,curve)
    dump(comp/(tag+".json"),dict(iterations=int(solver.iter),n=[len(tr),len(va),len(te)],
         final_train=curve[-1]["train"],final_val=curve[-1]["validation"],final_test=score(te),solver="original ann4brains CPU",lr=model.pars["base_learning_rate"],batch=14))
if __name__=="__main__":
    main("--smoke" in sys.argv,"--lower-lr" in sys.argv)
