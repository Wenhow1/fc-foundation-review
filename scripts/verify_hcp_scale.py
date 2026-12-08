"""Recompute the fixed validation metric from the saved HCP scale checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fcfoundation.data import FCSubjectDataset
from fcfoundation.model import SharedGPS, build_graph, reconstruction_loss
from fcfoundation.training import atomic_json, digest, masks_for, seed_all


def main():
    parser = argparse.ArgumentParser()
    for name in ("qc", "metadata", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    read = lambda name: json.loads((args.run / name).read_text())
    protocol = read("protocol.json")
    split = read("split.private.json")
    progress = read("progress.json")
    history = read("history.json")
    partitions = [set(map(tuple, split[k])) for k in ("train", "validation", "test")]
    assert sum(map(len, partitions)) == len(set.union(*partitions)) == 1813
    assert digest(split) == protocol["provenance"]["split_sha256"]
    assert progress["phase"] == "complete"
    assert sum(item["optimizer_steps"] for item in history) == len(partitions[0])
    assert all(key[0] == "A02" for key in partitions[1] | partitions[2])

    config = protocol["config"]
    seed_all(config["seed"])
    checkpoint = torch.load(args.run / "last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == len(history) == config["epochs"] == 1
    model = SharedGPS(**config["model"]).eval()
    model.load_state_dict(checkpoint["model"])
    dataset = FCSubjectDataset(
        args.qc / "eligible_subject_manifest.tsv", args.qc / "matrix_checks.jsonl",
        args.metadata, partitions[1],
    )
    validation = [dataset[i] for i in range(len(dataset))]
    masks = masks_for(validation, config, "validation")
    mask_hash = hashlib.sha256(b"".join(m.numpy().tobytes() for ms in masks for m in ms)).hexdigest()
    assert mask_hash == checkpoint["validation_mask_sha256"]
    losses = []
    with torch.no_grad():
        for sample, subject_masks in zip(validation, masks):
            view_losses = []
            for view, mask in zip(sample["views"], subject_masks):
                fc = view["fc"]
                predicted = model([build_graph(fc, mask)])[0]
                view_losses.append(reconstruction_loss(predicted, fc, mask).item())
            losses.append(float(np.mean(view_losses)))
    reproduced = float(np.mean(losses))
    assert reproduced == history[-1]["validation"]["mse"]
    receipts = {}
    for filename in ("best.pt", "last.pt", "epoch_001.pt"):
        path = args.run / filename
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["fingerprint"] == progress["fingerprint"] and saved["epoch"] == 1
        assert all(torch.equal(t, saved["model"][k]) for k, t in checkpoint["model"].items())
        receipts[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(args.output, {
        "protocol": protocol, "training_people": len(partitions[0]),
        "training_views": len(partitions[0]) * 5, "validation_people": len(validation),
        "reserved_test_people": len(partitions[2]), "test_evaluations": 0,
        "history": history, "initial": progress["initial"],
        "validation_mse_reproduced": reproduced, "checkpoint_sha256": receipts,
        "validation_mask_sha256": mask_hash, "run_fingerprint": progress["fingerprint"],
    })


if __name__ == "__main__":
    main()
