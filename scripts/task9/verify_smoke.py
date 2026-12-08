"""Reopen both epoch boundaries, the best weights, last weights, and fixed-edge probes on CPU."""
from pathlib import Path
import json
import math
import sys

import torch

folder = Path(sys.argv[1])
metrics = json.loads((folder / "metrics.json").read_text())
assert len(metrics) == 2
assert [r["epoch"] for r in metrics] == [1, 2]
assert 0 < metrics[0]["updates"] < metrics[1]["updates"]
best = min(metrics, key=lambda r: r["val_recon"])
for name, row in (("epoch_001", metrics[0]), ("epoch_002", metrics[1]), ("best", best), ("last", metrics[1])):
    ck = torch.load(folder / (name + ".pt"), map_location="cpu", mmap=True, weights_only=False)
    assert ck["epoch"] == row["epoch"] and ck["step"] == row["updates"]
    assert ck["model"] and ck["optimizer"]["state"] and ck["history"][-1] == row
    assert ck["best"] == min(r["val_recon"] for r in metrics[:ck["epoch"]])
    del ck
probes = []
for row in metrics:
    probe = json.loads((folder / f"probe-{row['updates']:06}.json").read_text())
    assert all(math.isfinite(x) for x in [row["val_recon"], *row["train"], probe["prediction_sd"]])
    assert probe["finite"] and probe["prediction_sd"] > 0
    probes.append(dict(epoch=row["epoch"], mse=row["val_recon"], prediction_variance=probe["prediction_sd"] ** 2))
assert json.loads((folder / "done.json").read_text())["updates"] == metrics[-1]["updates"]
(folder / "restore-verified.json").write_text(json.dumps(dict(epochs=2, probes=probes)))
