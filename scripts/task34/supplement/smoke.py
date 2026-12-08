import numpy as np
import torch
from probes import *
from common import REPO
from winner import factory
def main():
    torch.set_num_threads(1)
    _,rows,folds,views=data("asd")
    checks={}
    v=views[folds[1][0]]
    fc,xyz,cell=v
    for arm in HASHES:
        c,m=encoder(arm)
        with torch.inference_mode():
            g=native.graph(c,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
            idx=torch.arange(len(fc)).expand(2,-1)
            h=m(g,idx).reshape(len(fc),-1)
            assert h.shape==(116,512) and torch.isfinite(h).all()
            if c["shuffle_all"]:
                real=native.graph(dict(c,shuffle_all=False),cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                assert not torch.equal(g.fine.x,real.fine.x)
        checks[arm]=dict(sha256=HASHES[arm],width=h.shape[1],nodes=h.shape[0],shuffle=c["shuffle_all"])
    handoff=read(HANDOFF)
    winner=factory()(True).eval()
    agreement={}
    with torch.inference_mode():
        for task in ("asd","adhd","sz_cobre","sz_ucla"):
            _,_,parts,items=data(task)
            item=items[parts[0][0]]
            fc,xyz,cell=item
            graph=native.graph(handoff["config"],cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
            index=torch.arange(len(fc)).expand(2,-1)
            expected=winner(item)
            actual=winner.model(graph,index).reshape_as(expected)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            agreement[task]=float((actual-expected).abs().max())
    # Regression test for the ordinary task-34 C0 cache/checkpoint path collision.
    import subprocess
    subprocess.run(["bash",str(REPO/"scripts/task34/run.sh"),"smoke_c0"],check=True)
    dump(OUT/"smoke.json",dict(checkpoints=checks,c0_load_and_feature_cache=True,round2_max_absolute_difference=agreement))
if __name__=="__main__":main()
