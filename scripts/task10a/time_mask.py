"""CPU perturbation check for full-FC targets shared by two time views."""
import sys,os,json
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';sys.path.insert(0,str(T))
from v2_train import Clean
from v2_model import inputs
assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
data=Clean();data.use_double_holdout('Clean',design=True)
person=next(k for k in data.train if k.startswith('ABIDE-I/') and {'AAL116','CC200'}<=set(data.rows[k]['atlases']))
views={a:(x,xyz) for a,x,xyz in data.views(person)}
w=torch.from_numpy(np.load(D.parent/'arch25/task5/a0/whole-AAL116-0/ABIDE-I__CC200.npy')).gt(0).float()
def transport_targets(target,overlap):
    return (overlap.T @ target.float() @ overlap)>0
out=[]
for name,W,ats in [('B',torch.eye(200),('CC200','CC200')),('C',w,('CC200','AAL116'))]:
    g=torch.Generator().manual_seed(11)
    for fraction in (.01,.15):
        target=[]
        for n in W.shape:
            u=torch.triu(torch.rand(n,n,generator=g)<fraction,1);target.append(u|u.T)
        masks=[target[0]|transport_targets(target[1],W.T),target[1]|transport_targets(target[0],W)]
        remaining=[];changes=[]
        for a,t,m in zip(ats,target,masks):
            fc,xyz=views[a];m.fill_diagonal_(True);assert m[t].all()
            # Two different substituted values in every hidden edge, on both sides.
            def packed(x):
                _,p,g=inputs('ABIDE-I/'+a,x,xyz,m,None,False)
                return p,g.x,g.edge_index,g.edge_attr,g.pool
            before=packed(fc);after=packed(fc.masked_fill(m,-.8))
            assert all(torch.equal(x,y) for x,y in zip(before,after))
            assert torch.any(fc[t]!=-.8)
            positive=packed(fc.masked_fill(~m,.8))
            remaining.append(int((~m).triu(1).sum()));changes.append(any(not torch.equal(x,y) for x,y in zip(before,positive)))
        out.append(dict(pair=name,target_rate=fraction,visible=remaining,positive_control=changes))
(D/'time-mask.json').write_text(json.dumps(out))
