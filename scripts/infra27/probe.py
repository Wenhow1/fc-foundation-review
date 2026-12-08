"""Small fixed HCP-Aging development panel. REST1 visible edges predict REST2 hidden edges."""

import hashlib
import math

import numpy as np
import torch
from gps_baseline_v1 import CONTEXT, make_mask, predict, read, sha
from gps_capacity_run import V1
from updates import graph_for


def fixed_panel(cache, tables, size):
    first, second = cache["validation"], cache["second"]
    if not 1 <= size <= len(first) == len(second) == 72:
        raise ValueError("expected the 72-person development split")
    path = V1 / "hcp_errors.private.npy"
    if sha(path) != read(V1 / "hcp_result.json")["errors_sha256"]:
        raise ValueError("incorrect development denominators")
    baseline = np.load(path, mmap_mode="r")[:, :, 0, 1]
    indices = torch.randperm(72, generator=torch.Generator().manual_seed(27))[:size].tolist()
    selected = set(indices)
    masks_hash = hashlib.sha256()
    panel = {}
    for i, (r1, r2) in enumerate(zip(first, second)):
        if (
            r1["subject_key"] != r2["subject_key"]
            or len(r1["views"]) != len(r2["views"])
            or len(r1["views"]) != 5
        ):
            raise ValueError("unpaired development scans")
        for j, (a, b) in enumerate(zip(r1["views"], r2["views"])):
            if a["atlas_id"] != b["atlas_id"]:
                raise ValueError("unpaired atlas")
            hidden = make_mask(r1, a, "validation", 0)
            masks_hash.update(hidden.numpy().tobytes())
            if i in selected:
                xyz = tables[r1["subject_key"][0], len(a["fc"])]["true"]
                g, pairs, _ = graph_for(a["fc"], hidden, xyz)
                panel.setdefault(i, []).append((g, pairs, b["fc"][tuple(pairs)], float(baseline[i, j])))
    if masks_hash.hexdigest() != CONTEXT["validation_mask_sha256"]:
        raise ValueError("development mask stream differs from frozen reference")
    return [panel[i] for i in indices]


@torch.inference_mode()
def score_panel(model, panel):
    device = next(model.parameters()).device
    previous_mode = model.training
    model.eval()
    means = []
    try:
        for person in panel:
            per_view = []
            for graph, ij, target, denominator in person:
                pred = predict(model, graph.clone().to(device), ij.to(device)).double()
                mse = (pred - target.to(device).double()).square().mean().item()
                per_view.append((mse, denominator))
            means.append(np.mean(per_view, axis=0))
    finally:
        model.train(previous_mode)
    mse, baseline = map(float, np.mean(means, axis=0))
    valid = math.isfinite(mse) and math.isfinite(baseline) and baseline > 0
    return {
        "people": len(panel),
        "views": sum(map(len, panel)),
        "REST2_E": 100 * (1 - mse / baseline) if valid else None,
        "MSE": mse if math.isfinite(mse) else None,
        "baseline_MSE": baseline if math.isfinite(baseline) else None,
    }
