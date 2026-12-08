"""Exact linear/RBF kernels and deterministic CPU MLPs on nested training splits."""
import itertools
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from cohorts import assign
from data_b7 import save

GRIDS={"H2":[(c,0) for c in (.01,1,100)],
       "H3":list(itertools.product((.1,1,10,100),(.1,1,10))),
       "H4":[(1,"scale")], "H5":[.0001,.001,.01]}


def svm_scores(x,y,fit,query,candidates):
    # Accumulate dot products in float64 with bounded feature-block memory.
    n=len(fit)
    dot=np.zeros((n,n));cross=np.zeros((len(query),n));diag=np.zeros(len(query))
    total=0.; squares=0.
    for start in range(0,x.shape[1],4096):
        block=x[:,start:start+4096]
        scaler=StandardScaler().fit(block[fit])
        u=scaler.transform(block[fit]).astype("d")
        v=scaler.transform(block[query]).astype("d")
        dot+=u@u.T;cross+=v@u.T;diag+=np.einsum("ij,ij->i",v,v)
        total+=u.sum();squares+=np.einsum("ij,ij->",u,u)
    d=x.shape[1];var=squares/(n*d)-(total/(n*d))**2
    dist=np.maximum(0,dot.diagonal()[:,None]+dot.diagonal()-2*dot)
    away=np.maximum(0,diag[:,None]+dot.diagonal()-2*cross)
    scores={}
    for head,grid in candidates.items():
        vals=[]
        for c,m in grid:
            if head=="H2":k,kt=dot,cross
            else:
                gamma=(1/(d*var) if var else 1.) if m=="scale" else m/d
                k,kt=np.exp(-gamma*dist),np.exp(-gamma*away)
            clf=SVC(kernel="precomputed",C=c,probability=(head=="H4"),random_state=24)
            clf.fit(k,y[fit]);assert clf.classes_.tolist()==[0,1] and clf.fit_status_==0
            vals.append(clf.decision_function(kt))
        scores[head]=np.stack(vals)
    return scores


def mlp_scores(x,y,rows,fit,query,grid,cache):
    held=np.asarray(assign([rows[i] for i in fit],5,724)[0])
    stop=fit[held];train=np.setdiff1d(fit,stop)
    assert len(set(y[stop]))==len(set(y[train]))==2 and not np.intersect1d(fit,query).size
    sc=StandardScaler().fit(x[train])
    def tensor(ids):return torch.from_numpy(sc.transform(x[ids]).astype("f",copy=False))
    u,v=tensor(train),tensor(stop)
    targets=torch.as_tensor(y[train],dtype=torch.float32)
    test=None
    out=[]
    for wd in grid:
        pp=[]
        for init in range(701,706):
            path=cache/f"wd{wd}_{init}.npz"
            if not path.exists():
                torch.manual_seed(init)
                net=torch.nn.Sequential(torch.nn.Linear(u.shape[1],64),torch.nn.ReLU(),torch.nn.Dropout(.5),torch.nn.Linear(64,1))
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd)
                best=-1.;best_epoch=0
                for ep in range(1,201):
                    net.train();opt.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(net(u).flatten(),targets)
                    loss.backward();opt.step()
                    net.eval()
                    with torch.no_grad():auc=roc_auc_score(y[stop],net(v).flatten().numpy())
                    if auc>best:
                        best=auc;best_epoch=ep
                        state={k:w.detach().clone() for k,w in net.state_dict().items()}
                    if ep-best_epoch>=8:break
                net.load_state_dict(state);net.eval()
                if test is None:test=tensor(query)
                with torch.no_grad():p=torch.sigmoid(net(test).flatten()).numpy()
                save(path,p=p,epoch=best_epoch,stopped=ep)
            with np.load(path) as z:pp.append(z["p"])
        out.append(np.mean(pp,axis=0,dtype="d"))
    return {"H5":np.stack(out)}
