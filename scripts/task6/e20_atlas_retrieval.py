"""Compare the shared pre-projector regional representation on the original 12 validation pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import dev20_features as frozen


def retrieve(left, right):
    from torch.nn import functional as F
    import torch
    a, b = F.normalize(left, dim=-1), F.normalize(right, dim=-1)
    similarities = (a.flatten(1) @ b.flatten(1).T / left.shape[1]).double().cpu().numpy()
    n = len(similarities)
    identity = np.arange(n)
    # Divide the top-1 credit across all exact ties; a constant representation scores at chance.
    row = similarities == similarities.max(1, keepdims=True)
    col = similarities == similarities.max(0, keepdims=True)
    row = row / row.sum(1, keepdims=True)
    col = col / col.sum(0, keepdims=True)
    def paired(permutation):
        return float((row[identity, permutation] + col[identity, permutation]).mean() / 2)
    observed = paired(identity)
    rng = np.random.RandomState(2130)
    null = [paired(rng.permutation(n)) for _ in range(2000)]
    own = float(np.diag(similarities).mean())
    other = float(similarities[~np.eye(n, dtype=bool)].mean())
    return dict(top1=observed, AAL_to_CC=float(np.diag(row).mean()), CC_to_AAL=float(np.diag(col).mean()),
                mean_same=own, mean_other=other, gap=own-other,
                permutation_p=(1+sum(s >= observed for s in null))/2001)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--initial", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    frozen.setup_runtime(cpu_only=False)
    import torch
    from anticollapse import regions
    from v2_train import Clean
    from formal_bn import FormalBN
    assert frozen.VARIANT in ("matched-full", "matched-noSim")
    data = Clean()
    data.use_double_holdout("Clean", design=True)
    candidates = sorted(k for k in data.validation if k.startswith("ABIDE-I/") and
                        {"AAL116","CC200"}.issubset(data.rows[k]["atlases"]))
    people = np.random.RandomState(121).choice(candidates, 12, replace=False).tolist()
    assert len(data.validation)==191 and len(set(people))==12 and not set(people).intersection(data.train)
    torch.manual_seed(11)
    if args.initial:
        model = FormalBN("full","region").eval()
        checkpoint = None
    else:
        model, config = frozen.checkpoint()
        checkpoint = frozen.E20_SHA
        assert config["arm"] == frozen.ARM
    torch.cuda.set_per_process_memory_fraction(1024*2**20 / torch.cuda.get_device_properties(0).total_memory)
    model.to("cuda")
    first,second = [],[]
    w1, ok1 = regions("ABIDE-I/AAL116")
    w2, ok2 = regions("ABIDE-I/CC200")
    good = ok1 & ok2
    assert int(good.sum()) == 115
    with torch.inference_mode():
        for key in people:
            lookup = {view[0]: view for view in data.views(key)}
            for atlas, weights, buffer in [("AAL116", w1, first), ("CC200", w2, second)]:
                view, _, _ = data.example(key, lookup[atlas], 0, 0, "full", validation=True)
                hidden, = model.encode([view])
                buffer.append(weights[good].to("cuda") @ hidden)
        a,b = torch.stack(first),torch.stack(second)
        assert a.shape == b.shape == (12,115,1024) and torch.isfinite(a).all() and torch.isfinite(b).all()
        raw = retrieve(a, b)
        centered = retrieve(a-a.mean(0), b-b.mean(0))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    frozen.write_json(args.output,dict(model="untrained" if args.initial else frozen.VARIANT,
          checkpoint=checkpoint,n=12,regions=115,width=1024,raw=raw,centered=centered,
          validation_people_sha256=hashlib.sha256(json.dumps(people).encode()).hexdigest(),
          cap_reserved_mib=torch.cuda.max_memory_reserved()/2**20))

if __name__ == "__main__":
    main()
