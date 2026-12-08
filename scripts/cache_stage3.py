"""Pair two real resting scans inside the existing subject partition."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from fcfoundation.data import validate_fc
from fcfoundation.model import SharedGPS, build_graph, edge_mask
from fcfoundation.pooling import AtlasReadout
from fcfoundation.training import atomic_checkpoint, digest, seed_all, seed_for


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audited_views(path, selected_keys):
    scans = defaultdict(lambda: defaultdict(dict))
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["dataset_id"], row["subject_id"])
            if key in selected_keys and row["numeric_candidate"]:
                views = scans[key][row["scan_directory"]]
                if row["nodes"] in views:
                    raise ValueError("Duplicate atlas dimension in audited HCP scan")
                views[row["nodes"]] = row
    return scans


def load_heads(stage2, cfg):
    heads = {}
    for seed in cfg["seeds"]:
        path = stage2 / "run" / f"attention_{seed}" / "last.pt"
        assert file_hash(path) == cfg["readout_sha256"][str(seed)]
        state = torch.load(path, weights_only=False, map_location="cpu")
        assert state["epoch"] == 10 and state["mode"] == "attention"
        head = AtlasReadout(32, True, torch.zeros(32), torch.ones(32))
        head.load_state_dict(state["model"])
        heads[seed] = head.eval().requires_grad_(False)
    return heads


def main():
    parser = argparse.ArgumentParser()
    for name in ("qc", "stage1", "stage2", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    seed_all(11)
    split = json.loads((args.stage1 / "split.private.json").read_text())
    assert digest(split) == cfg["split_sha256"]
    active = {name: set(map(tuple, split[name])) for name in ("train", "validation")}
    assert not active["train"] & active["validation"]
    assert not (active["train"] | active["validation"]) & set(map(tuple, split["test"]))
    manifest = args.qc / "eligible_subject_manifest.tsv"
    assert file_hash(manifest) == cfg["manifest_sha256"]
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    scans = audited_views(args.qc / "matrix_checks.jsonl", active["train"] | active["validation"])
    weights = args.stage1 / "last.pt"
    assert file_hash(weights) == cfg["backbone_sha256"]
    model = SharedGPS(**json.loads((args.stage1 / "protocol.json").read_text())["config"]["model"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"])
    model.eval().requires_grad_(False)
    heads = load_heads(args.stage2, cfg)
    previous_config = args.stage2 / "configs/stage2_pooling.json"
    assert file_hash(previous_config) == cfg["stage2_config_sha256"]
    cache = torch.load(args.stage2 / "nodes.private.pt", weights_only=False, map_location="cpu")
    assert cache["config_hash"] == digest(json.loads(previous_config.read_text()))
    output = {"config_hash": digest(cfg), "cohorts": {}}
    with torch.no_grad():
        for part, keys in active.items():
            partition = [r for r in rows if (r["dataset_id"], r["subject_id"]) in keys]
            assert len(partition) == len(keys) == len(cache[part][0])
            pairs = []
            cohorts = defaultdict(int)
            for index, row in enumerate(partition):
                key = (row["dataset_id"], row["subject_id"])
                source = row["scan_directory"]
                alternatives = [path for path in scans[key] if path != source]
                if not alternatives:
                    continue
                assert len(alternatives) == 1
                reference = alternatives[0]
                assert Path(source).name == "rfMRI_REST1" and Path(reference).name == "rfMRI_REST2"
                assert sorted(scans[key][reference]) == cfg["nodes"]
                for n in cfg["nodes"]:
                    assert scans[key][reference][n]["atlas"] == scans[key][source][n]["atlas"]
                pairs.append((index, key, scans[key][reference]))
                cohorts[key[0]] += 1
            output["cohorts"][part] = dict(cohorts)
            vectors = {seed: torch.empty(2, len(pairs), 5, 32) for seed in heads}
            for i, (index, key, ref) in enumerate(pairs):
                first = [bank[index:index + 1] for bank in cache[part]]
                second = []
                for n in cfg["nodes"]:
                    entry = ref[n]
                    fc = np.loadtxt(entry["txt_path"], dtype=np.float32)
                    validate_fc(fc, n)
                    tensor = torch.from_numpy(fc)
                    fixed_seed = seed_for(11, key, entry["atlas"], "stage3_rest2")
                    graph = build_graph(tensor, edge_mask(tensor, 0.5, fixed_seed))
                    second.append(model.encode(Batch.from_data_list([graph])).unsqueeze(0))
                for seed, head in heads.items():
                    vectors[seed][0, i] = head(first).squeeze(1)
                    vectors[seed][1, i] = head(second).squeeze(1)
                if (i + 1) % 250 == 0:
                    print(part, i + 1, len(pairs), flush=True)
            assert len(pairs) == {"train": 1593, "validation": 72}[part]
            assert all(torch.isfinite(v).all() for v in vectors.values())
            output[part] = vectors
    atomic_checkpoint(args.output, output)


if __name__ == "__main__":
    main()
