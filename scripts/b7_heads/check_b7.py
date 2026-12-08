"""Independent native-SVC replay and a five-initialization, three-fold H5 receipt."""
import time
import numpy as np
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data_b7 import RUN,dump,cohort,h1,directory,read
from heads import GRIDS
from report_b7 import margin_youden
from metrics40 import youden

if __name__=="__main__":
    task="sz_cobre";arm="raw";rows,y=cohort(task);folder=directory(task,arm)
    x=np.load(read(folder/"binding.json")["path"],mmap_mode="r")
    with np.load(h1(task,arm,0)) as z:tr,te=z["tr"],z["te"]
    sc=StandardScaler().fit(x[tr]);u=sc.transform(x[tr]);v=sc.transform(x[te])
    delta={}
    for h in ("H2","H3","H4"):
        with np.load(folder/h/"fold0.npz") as z:
            c,m=GRIDS[h][int(z["choice"])]
            clf=SVC(C=c,kernel="linear" if h=="H2" else "rbf",
                    gamma="scale" if h!="H3" else m/x.shape[1],probability=h=="H4",random_state=24)
            p=clf.fit(u,y[tr]).decision_function(v)
            np.testing.assert_allclose(z["test"],p,atol=5e-5,rtol=1e-5)
            delta[h]=float(np.max(abs(z["test"]-p)))
            scores=z["inner"];cut=margin_youden(y[tr],scores)
            def j(cut):
                pred=scores>=cut
                return int(pred[y[tr]==1].sum())*sum(y[tr]==0)-int(pred[y[tr]==0].sum())*sum(y[tr]==1)
            assert j(cut)==max(map(j,np.unique(np.r_[scores,0.,np.nextafter(scores.max(),np.inf)])))
    inits=list((folder/"init/fold0").glob("*/*.npz"));assert len(inits)==50
    epochs=[];starts=[]
    for p in inits:
        with np.load(p) as z:
            assert 1<=int(z["epoch"])<=int(z["stopped"])<=200
            epochs.append(int(z["stopped"]))
        starts.append(p.stat().st_mtime)
    with np.load(folder/"H5/fold0.npz") as z:
        probs=[np.load(p)["p"] for p in sorted((folder/"init/fold0/final").glob("*.npz"))]
        np.testing.assert_allclose(z["test"],np.mean(probs,axis=0,dtype="d"))
        assert np.isfinite(youden(y[tr],z["inner"]))
    dump(RUN/"preflight.json",dict(task=task,arm=arm,outer_fold=0,n_train=len(tr),n_test=len(te),
         sklearn=sklearn.__version__,torch=torch.__version__,svm_max_absolute_error=delta,
         mlp_fits=len(inits),mlp_stopped_epoch_range=[min(epochs),max(epochs)],
         first_to_last_init_seconds=round(max(starts)-min(starts),2)))
