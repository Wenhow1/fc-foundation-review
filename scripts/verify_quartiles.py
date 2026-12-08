"""Verify the added 25% and 75% runs against the completed GPU 50% reference."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from fcfoundation.training import atomic_json, digest


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for name in ("runs", "original", "reference", "config", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    original = json.loads(args.original.read_text())
    assert {k:v for k,v in config.items() if k!="levels"} == {
        k:v for k,v in original["config"].items() if k!="levels"}
    anchor = next(item["evidence"] for item in original["results"]["mask_ratio"] if item["value"]==0.5)
    output = []
    for ratio in (0.25,0.5,0.75):
        folder = args.reference if ratio == 0.5 else args.runs / f"mask_ratio_{ratio}"
        record = json.loads((folder/"complete.json").read_text())
        assert record["settings"] == {**config["base"], "mask_ratio": ratio}
        assert record["split_sha256"] == anchor["split_sha256"]
        assert record["validation_mask_sha256"] == anchor["validation_mask_sha256"]
        assert record["train"]["optimizer_steps"] == 1668 and record["gpu_usage"]
        if ratio == 0.5:
            assert record == anchor
        else:
            assert record["protocol_sha256"] == digest(config)
        assert file_hash(folder/"epoch_001.pt") == record["checkpoint_sha256"]
        assert [r["seed"] for r in record["runs"]] == config["readout_seeds"]
        for run in record["runs"]:
            path = folder/f"attention_{run['seed']}"/"epoch_010.pt"
            assert file_hash(path) == run["checkpoint_sha256"]
            saved = torch.load(path,map_location="cpu",weights_only=False)
            assert saved["epoch"] == 10 and len(saved["history"]) == 10
        output.append({"ratio":ratio, "top1":mean(r["complete"]["top1"] for r in record["runs"]),
                       "missing_top1":mean(r["missing"]["top1"] for r in record["runs"]),
                       "fixed_mask_mse":record["reconstruction"]["mse"], "evidence":record})
    atomic_json(args.output, {"results":output, "config":config, "baseline_reused":True,
                              "train_people":1668, "validation_people":72,"reserved_test_people":73,
                              "test_evaluations":0})


if __name__ == "__main__":
    main()
