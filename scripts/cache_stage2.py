"""Produce server-local paired node embeddings from the locked stage-one inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch_geometric.data import Batch

from fcfoundation.data import FCSubjectDataset
from fcfoundation.model import SharedGPS, build_graph, edge_mask
from fcfoundation.training import atomic_checkpoint, digest, seed_all, seed_for


def main():
    parser = argparse.ArgumentParser()
    for name in ("qc", "metadata", "run", "config", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    protocol = json.loads((args.run / "protocol.json").read_text())
    split = json.loads((args.run / "split.private.json").read_text())
    manifest = args.qc / "eligible_subject_manifest.tsv"
    weights = args.run / "last.pt"
    assert digest(split) == cfg["split_sha256"]
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == cfg["manifest_sha256"]
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == cfg["backbone_sha256"]
    seed_all(11)
    model = SharedGPS(**protocol["config"]["model"]).eval().requires_grad_(False)
    model.load_state_dict(torch.load(weights, weights_only=False, map_location="cpu")["model"])
    cache = {}
    for partition in ("train", "validation"):
        keys = set(map(tuple, split[partition]))
        dataset = FCSubjectDataset(manifest, args.qc / "matrix_checks.jsonl", args.metadata, keys)
        arrays = [torch.empty(len(keys), n, cfg["width"]) for n in cfg["nodes"]]
        identities = []
        validation_masks = hashlib.sha256()
        with torch.no_grad():
            for index, row in enumerate(dataset.rows):
                subject = dataset[index]
                identities.append(subject["subject_key"])
                graphs = {}
                for view in subject["views"]:
                    fc = view["fc"]
                    mask_seed = seed_for(11, subject["subject_key"], view["atlas_id"],
                                         partition, int(partition == "train"))
                    mask = edge_mask(fc, 0.5, mask_seed)
                    if partition == "validation":
                        validation_masks.update(mask.numpy().tobytes())
                    graphs[len(fc)] = build_graph(fc, mask)
                assert sorted(graphs) == cfg["nodes"] and len(subject["views"]) == len(arrays)
                for n, values in zip(cfg["nodes"], arrays):
                    values[index] = model.encode(Batch.from_data_list([graphs[n]]))
                if (index + 1) % 250 == 0:
                    print(partition, index + 1, flush=True)
        assert set(identities) == keys and len(keys) == len(identities)
        assert all(torch.isfinite(x).all() for x in arrays)
        if partition == "validation":
            previous = json.loads((args.run / "verified.json").read_text())
            assert validation_masks.hexdigest() == previous["validation_mask_sha256"]
        cache[partition] = arrays
    cache["config_hash"] = digest(cfg)
    atomic_checkpoint(args.output, cache)


if __name__ == "__main__":
    main()
