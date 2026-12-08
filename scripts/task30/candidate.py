"""Task-32 S2 final school checkpoint, staged separately from the historical AutoDL last.pt."""
import numpy as np
import torch
from common import FC,HANDOFF,OUTPUT,REPO,read,dump
from cohorts import digest
from winner import WinnerEncoder,matrix_reader

S2_SHA="bef9ad82aa67ae7cdee8003bd1f0f207d35450237fb49abeadda3a4ed1918f32"
PATH=FC/"runs/task32/S2/epoch_020.pt"

def binding():
    assert digest(PATH)==S2_SHA
    ck=torch.load(PATH,map_location="cpu",weights_only=False)
    cfg=ck["config"]
    h=read(HANDOFF)
    assert h["sha256"]=="77fe307fa7c43475ca662458e5d4bd0a6199689bc7d49b0d8390542fe09310ae"
    assert all(cfg[k]==h["config"][k] for k in h["config"])
    assert (cfg["variant"],cfg["seed"],cfg["stability_arm"],cfg["qk_norm"],cfg["cosine"])==("V4",11,"S2",True,True)
    assert ck["step"]==82260 and len(ck["history"])==20 and ck["history"][-1]["epoch"]==20
    ref=read(REPO/"reports/stability32/final.json")["epochs"]["S2"][-1]
    scores=ck["history"][-1]
    np.testing.assert_allclose([*scores["hcp"]["E"],scores["v21"]["all"]["E"]],[ref["REST1"],ref["REST2"],ref["validation"]["all"]],rtol=0,atol=1e-10)
    return cfg,h,ck["model"]

def s2_factory():
    c,h,weights=binding()
    matrices=matrix_reader(h,c)
    return lambda pretrained:WinnerEncoder(c,weights,matrices)

def check():
    from preflight import data
    from multiview23.model23 import Model,prepare
    from fcfoundation.stable_gps import configure_encoder,QKNormAttention
    c,h,weights=binding()
    native=Model(c,"M1",c["scale_sizes"])
    configure_encoder(native.encoder,qk_norm=True)
    native.load_state_dict(weights,strict=True)
    native.eval()
    matrices=matrix_reader(h,c)
    enc=WinnerEncoder(c,weights,matrices).eval()
    assert sum(isinstance(p,QKNormAttention) for p in enc.modules())==4
    results={}
    for task in ("asd","sz_cobre"):
        _,_,folds,views=data(task)
        v=views[folds[1][0]]
        fc,xyz,cell=v
        g=prepare(fc,torch.zeros_like(fc,dtype=torch.bool),xyz,matrices(cell),"M1")
        ij=torch.tensor([[0,2,5],[1,3,6]])
        with torch.no_grad():
            a=native(g,ij)
            feats=enc(v)
            u,w=feats[ij[0]],feats[ij[1]]
            b=native.encoder.decoder(torch.cat([u+w,(u-w).abs(),u*w],1)).flatten()
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        enc.zero_grad()
        head=torch.nn.Linear(feats.numel(),2)
        head(enc(v).flatten()).sum().backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in enc.parameters())
        results[task]=dict(shape=list(feats.shape),edge_prediction_error=float((a-b).abs().max()))
    dump(OUTPUT/"s2_binding.json",dict(checkpoint=str(PATH),sha256=S2_SHA,epoch=20,updates=82260,
        school_source="/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132/runs/task32/S2/epoch_020.pt",
        v4=h["sha256"],qk_normalized_blocks=4,tests=results))
if __name__=="__main__":
    torch.set_num_threads(1)
    check()
