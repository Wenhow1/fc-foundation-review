"""Freeze HCP participant partitions and run the shared reconstruction baseline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import torch_geometric

from fcfoundation.data import FCSubjectDataset
from fcfoundation.training import atomic_json, digest, seed_all, train_run


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_split(rows, pilot, seed):
    keys = [(row["dataset_id"], row["subject_id"]) for row in rows]
    young = {key for key in keys if key[0] == "A01"}
    aging = {key for key in keys if key[0] == "A02"}
    if (len(keys), len(young), len(aging)) != (1813, 1088, 725):
        raise ValueError("Unexpected HCP cohort counts")
    if len(pilot) != 32 or not pilot <= set(keys):
        raise ValueError("Pilot manifest mismatch")
    available = sorted(aging - pilot, key=lambda key: digest([seed, *key]))
    test = set(available[:73])
    validation = set(available[73:145])
    training = (young | aging) - validation - test
    assert len(training) == 1668 and not (pilot - training)
    return {name: sorted(group) for name, group in
            [("train", training), ("validation", validation), ("test", test)]}


def main():
    parser = argparse.ArgumentParser()
    for name in ("qc", "metadata", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.qc / "eligible_subject_manifest.tsv"
    pilot_path = args.qc / "pilot_candidates.json"
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    pilot = {(r["dataset_id"], r["subject_id"]) for r in json.loads(pilot_path.read_text())["subjects"]}
    split = freeze_split(rows, pilot, config["seed"])
    split_path = args.out / "split.private.json"
    if split_path.exists():
        if digest(json.loads(split_path.read_text())) != digest(split):
            raise ValueError("Frozen partition differs")
    else:
        atomic_json(split_path, split)
    train_keys = set(split["train"])
    keys = train_keys | set(split["validation"])
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / "src").rglob("*.py")) + [Path(__file__).resolve()]
    provenance = {
        "manifest_sha256": sha256(manifest), "pilot_sha256": sha256(pilot_path),
        "split_sha256": digest(split), "torch": torch.__version__,
        "pyg": torch_geometric.__version__, "device": "cpu",
        "source_sha256": {str(p.relative_to(root)): sha256(p) for p in sources},
    }
    atomic_json(args.out / "protocol.json", {
        "config": config, "provenance": provenance,
        "participants": {name: len(group) for name, group in split.items()},
        "selection": "First previously audited eligible scan per person; five finite views.",
        "qc": "Matrix checks passed. Subject QC annotations retained. Scan FD unavailable.",
        "validation_population": "HCP-Aging; family relationships unverified.",
    })
    seed_all(config["seed"])
    dataset = FCSubjectDataset(manifest, args.qc / "matrix_checks.jsonl", args.metadata, keys)
    train, validation = [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        if sorted(len(v["fc"]) for v in sample["views"]) != [116, 246, 349, 379, 416]:
            raise ValueError("Unexpected atlas coverage")
        group = train if sample["subject_key"] in train_keys else validation
        group.append(sample)
        if (index + 1) % 100 == 0:
            print("loaded participants", index + 1, flush=True)
    train_run(train, validation, config, args.out, provenance, resume=args.resume)


if __name__ == "__main__":
    main()
