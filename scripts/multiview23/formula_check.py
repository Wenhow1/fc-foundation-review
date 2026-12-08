"""Independent scalar checks, including zero denominator, missing ROI, and empty network."""
import json
import os
from pathlib import Path
import torch
from model23 import prepare

def main():
    fc=torch.tensor([[1.,.25,-.4,.6],[.25,1.,.2,-.35],[-.4,.2,1.,.8],[.6,-.35,.8,1.]])
    mk=torch.zeros_like(fc,dtype=torch.bool);mk[0,1]=mk[1,0]=True
    xyz=torch.arange(12).view(4,3).float()/100
    base=torch.tensor([[.1,.8,0.],[.6,0.,0.],[0.,0.,0.],[.8,.15,0.]])
    m=[base.clone() for _ in range(4)]
    g=prepare(fc,mk,xyz,m,'M1')
    coarse=prepare(fc,mk,xyz,m,'M3')
    cols=12;observed=[(i,j) for i in range(4) for j in range(4) if i!=j and not mk[i,j]]
    for i in range(4):
        for k in range(3):
            d=sum(float(base[j,k]) for ii,j in observed if ii==i)
            v=sum(float(base[j,k]*fc[i,j]) for ii,j in observed if ii==i)
            assert abs(float(g.fine.x[i,5+k])-(v/d if d else 0))<1e-6
            assert abs(float(g.fine.x[i,5+cols+k])-d)<1e-6
    for h in coarse.coarse:
        assert h.num_nodes==2
        for i in range(2):
            expected=sum(base[j,i]*xyz[j] for j in range(4))/sum(base[:,i])
            torch.testing.assert_close(expected,h.x[i,-3:])
        for (a,b),edge in zip(h.edge_index.T.tolist(),h.edge_attr.flatten()):
            weights=[float(base[i,a]*base[j,b]) for i,j in observed]
            pred=sum(w*float(fc[i,j]) for w,(i,j) in zip(weights,observed))/sum(weights)
            assert abs(pred-float(edge))<1e-6
    assert all(torch.equal(t[2],torch.zeros_like(t[2])) for t in coarse.members)
    print(json.dumps(dict(roi_means=True,visible_weights=True,coarse_edges=True,coarse_xyz=True,missing_row=True,empty_group=True)))
if __name__=='__main__':main()
