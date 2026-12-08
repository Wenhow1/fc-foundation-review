"""School CPU only. Read one eligible training view per cell; emit aggregate checks only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from check23 import same_graph
from model23 import Model, prepare
from runtime23 import config, load_scales, worker, DATA


@torch.inference_mode()
def main(repo, output):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.nice(0) > 0
    torch.set_num_threads(1)
    report = repo / "reports/multiscale_views_v2"
    folder = report / "matrices"
    sizes = json.loads((folder / "scales.json").read_text())
    index = json.loads((folder / "index.json").read_text())
    data_hash = json.loads((repo / "reports/scale_sweep_v1/data.json").read_text())["files"]["index.private.json"]
    source = DATA / "index.private.json"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data_hash
    ledger = json.loads((repo / "reports/multiview_v1/coordinate_readback.json").read_text())
    assert set(index) == set(ledger) and len(index) == 26
    models = {a: Model(config("C0"), a, tuple(sizes.values())).eval() for a in ("M1", "M2", "M3", "M4")}
    # Smoke-test existing frozen model widths and extension opt-in side by side.
    assert Model(config("C0"), "M1").encoder.input.statistics.in_features == 405
    assert len(Model(config("C0"), "M3").back) == 4
    rows = json.loads(source.read_text())
    train = [row for row in rows if row["split"] == "train"]
    assert len(train) == 4113
    checked, seen = {}, set()
    for row in train:
        ds = row["dataset"]
        names = row["atlases"] + (["AAL116sphere"] if "additional" in row else [])
        if all(ds + "/" + name in checked for name in names):
            continue
        for name, fc, xyz in worker.views(row, DATA, seen):
            cell = ds + "/" + name
            if cell in checked:
                continue
            table = ledger[cell]["coordinate_table"]
            path = repo / "configs/coordinates" / table
            if not path.is_file():
                path = repo / "reports/task16_atlas_order/reference" / table
            cols = np.genfromtxt(path, delimiter="\t", names=True, dtype=None, encoding="utf8")
            np.testing.assert_array_equal(cols["fc_row"], np.arange(1, len(fc) + 1))
            expected = np.column_stack([cols[f"{d}_mm"] for d in "xyz"])
            err = float(np.max(np.abs(xyz.numpy() * 100 - expected)))
            assert err <= .0051 and torch.isfinite(fc).all() and fc.shape == (len(xyz), len(xyz))
            mk = worker.mask(row, name, fc, 1)
            other = fc.clone()
            other[mk] = -fc[mk]
            assert not torch.equal(other, fc)
            ij = mk.triu(1).nonzero().T
            for arm, model in models.items():
                matrices = load_scales(folder, cell, sizes, random=arm in ("M2", "M4"))
                assert all(m.shape == (len(fc), k) for m, k in zip(matrices, sizes.values()))
                g, h = [prepare(x, mk, xyz, matrices, arm) for x in (fc, other)]
                same_graph(g.fine, h.fine)
                assert not mk[g.fine.edge_index[0], g.fine.edge_index[1]].any()
                if arm in ("M1", "M2"):
                    k = sum(sizes.values())
                    x = g.fine.x
                    assert x.shape == (len(fc), 5 + 3 * k + len(matrices) + 3)
                    assert torch.equal(x[:, 5 + 2*k:5 + 3*k].bool(), x[:, 5+k:5+2*k] == 0)
                    assert torch.equal(x[:, 5+3*k:-3].bool(), torch.stack([m.sum(1) == 0 for m in matrices], 1))
                else:
                    for a, b, m, p in zip(g.coarse, h.coarse, g.members, h.members):
                        assert torch.equal(m, p)
                        if a is None:
                            assert b is None
                        else:
                            same_graph(a, b)
                pred = model(g, ij)
                assert pred.isfinite().all() and torch.equal(pred, model(h, ij))
            checked[cell] = dict(rows=len(fc), scales=len(sizes), arms=4, max_xyz_error_mm=err)
    assert set(checked) == set(index)
    result = dict(device="cpu", nice=os.nice(0), training_updates=0, index_sha256=data_hash,
                  matrix_index_sha256=hashlib.sha256((folder / "index.json").read_bytes()).hexdigest(),
                  cells=checked, input_output_invariance_checks=len(checked)*len(models))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("output", type=Path)
    main(**vars(p.parse_args()))
