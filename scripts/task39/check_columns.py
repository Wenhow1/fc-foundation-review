"""Check how each published cell is bound to K1 and the fixed K1P derangement."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from knowledge import Bank
from materials import verify_bank

folder=Path(os.environ["TASK39_ROOT"])/"bank"
material=verify_bank(folder)
true,permuted=(Bank(folder,arm) for arm in ("K1","K1P"))
order=permuted.column_order
assert torch.equal(order.sort().values,torch.arange(59)) and not (order==torch.arange(59)).any()
assert torch.equal(true.C,permuted.C) and torch.equal(true.r,permuted.r)
cells={}
for cell in true.cells:
    w=true.weights(cell)
    p=permuted.weights(cell)
    assert torch.equal(w[:,order],p) and not torch.equal(w,p)
    cells[cell]=hashlib.sha256(p.contiguous().numpy().tobytes()).hexdigest()
assert len(cells)==26
print(json.dumps(dict(release=material["release"],seed=39,fixed_points=0,
        column_order=order.tolist(),permuted_cell_sha256=cells),indent=2))
