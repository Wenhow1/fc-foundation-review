"""Exercise two shortened real epochs, with CPU transport and no CUDA RNG state."""
import json
import math
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import train39
from model23 import Views


def inspect_epoch(folder,epoch):
    hist=json.loads((folder/"epochs.json").read_text())["history"]
    assert len(hist)==epoch and [r["epoch"] for r in hist]==list(range(1,epoch+1))
    assert all(type(r["best_now"]) is bool for r in hist)
    last=torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
    assert last["step"]==epoch*24 and len(last["history"])==epoch and last["optimizer"]["state"]
    assert all(torch.isfinite(w).all() for w in last["model"].values())
    assert train39.sha(folder/"last.pt")==train39.sha(folder/f"epoch_{epoch:03}.pt")
    best_epoch=max(r["epoch"] for r in hist if r["best_now"])
    assert train39.sha(folder/"best.pt")==train39.sha(folder/f"epoch_{best_epoch:03}.pt")
    raw_type=None
    if epoch==2:
        pair=[v["v21"]["all"]["MSE"] for v in last["history"]]
        comparison=pair[1] < pair[0]
        raw_type=type(comparison).__name__
        assert hist[-1]["best_now"] is bool(comparison)
        assert np.isclose(last["best"],min(pair))
    val=hist[-1]["v21"]["all"]
    assert val["people"]==217 and val["views"]==672 and math.isfinite(val["MSE"])
    private=np.load(folder/f"e{epoch:02}/internal.private.npy")
    assert private.shape==(672,) and np.isfinite(private).all()
    rest=hist[-1]["hcp"]["E"]
    assert len(rest)==2 and all(math.isfinite(v) for v in rest)
    assert json.loads((folder/"done.json").read_text())["epoch"]==epoch
    return dict(epoch=epoch,step=last["step"],best_epoch=best_epoch,validation_people=[72,217],
                internal_views=672,best_comparison_type=raw_type,json_roundtrip=True,checkpoint_roundtrip=True)


def run(arm):
    assert arm in ("K1","K1P") and not torch.cuda.is_initialized()
    folder=train39.ROOT/"epoch_smoke"/arm
    receipts=[]
    # The original evaluators route a Views object and its tensors via .cuda().
    # Only transport is replaced; all 72/217 actual predictions, masks, aggregation,
    # JSON writes and checkpoint saves use the production entry points.
    with ExitStack() as patches:
        patches.enter_context(patch.object(torch.Tensor,"cuda",lambda x,*args,**kwargs:x.cpu()))
        patches.enter_context(patch.object(Views,"cuda",lambda v:v.to("cpu")))
        patches.enter_context(patch.object(torch.cuda,"get_rng_state",return_value=None))
        for epoch in (1,2):
            if (folder/"last.pt").exists():
                last=torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
                if len(last["history"])>epoch:
                    continue
            train39.run(arm,"train",cpu_epoch_test=True,end_epoch=epoch)
            receipts.append(inspect_epoch(folder,epoch))
    ck=torch.load(folder/"last.pt",map_location="cpu",weights_only=False)
    assert len(ck["history"])==2 and not torch.cuda.is_initialized()
    train39.e.dump(folder/"passed.json",dict(arm=arm,steps_per_epoch=24,completed_epochs=2,
        resumed_for_second_epoch=True,checks=receipts,binding=ck["binding"]))


if __name__=="__main__":
    run(sys.argv[1])
