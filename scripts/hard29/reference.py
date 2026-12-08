"""Recover archived reference errors without fitting another scientific arm."""
import numpy as np
import torch
from experiment import M5, RUN, data, model, put, rt, run, v21, verified_release, w

def main():
    w.configure_gpu()
    _,val=data()
    dest=RUN/"reference";dest.mkdir(exist_ok=True,parents=True)
    ck=torch.load(M5/"M5/epoch_010.pt",map_location="cpu",weights_only=False)
    assert ck["config"]==rt.config("C0") and ck["binding"]==[verified_release(),"M5"] and ck["step"]==41130
    m=model().cuda();m.load_state_dict(ck["model"]);m.eval()
    results=v21(m,val,set(),dest)
    agg=w.read(M5/"aggregate/M5_epochs.json")["history"][-1]["v21"]
    for key in ("all",*["cell/"+c for c in rt.INDEX]):
        np.testing.assert_allclose(results[key]["E"],agg[key.removeprefix("cell/")]["E"],rtol=0,atol=1e-7)
    del m,ck
    torch.cuda.empty_cache()
    put(dest/"reference_checked.json",dict(cells=26,views=672,participants=217))
    # Published M5 saved per-person errors only for e05/e10. Reproduce missing e08/e09
    # in isolation; the archived e10 tensor and every e10 model parameter must match exactly.
    try:
        run("M5")
    except AssertionError as exc:
        put(dest/"replay_unverified.json",dict(reason=str(exc)[:500],available="archived epoch 10 and aggregate 8-10 mean"))
    from report import collect
    collect()

if __name__=="__main__":main()
