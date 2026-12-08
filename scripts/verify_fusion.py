"""Replay the full validation comparison from server-local frozen vectors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from compare_fusion import evaluate
from fcfoundation.fusion import AtlasFusion, subsets
from fcfoundation.training import atomic_json, digest, seed_all


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for name in ("cache", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "comparison.json").read_text())
    cfg = report["config"]
    cache = torch.load(args.cache, weights_only=False, map_location="cpu")
    assert cache["config_hash"] == digest(cfg)
    assert {r["seed"] for r in report["runs"]} == set(cfg["seeds"])
    masks = subsets(5)
    for record in report["runs"]:
        seed_all(record["seed"])
        path = args.run / f"weights_{record['seed']}"
        trained = record["learned"]
        assert sha(path/"last.pt") == trained["last_sha256"]
        state = torch.load(path/"last.pt", weights_only=False, map_location="cpu")
        assert state["epoch"] == cfg["epochs"] and state["config_hash"] == digest(cfg)
        learned = AtlasFusion(5, True)
        learned.load_state_dict(state["model"])
        validation = cache["validation"][record["seed"]]
        assert trained["final"] == evaluate(learned, validation, cfg, masks)
        assert record["mean"] == evaluate(AtlasFusion(5, False), validation, cfg, masks)
        assert all((path/file).is_file() for file in ("epoch_005.pt", "epoch_010.pt", "best.pt"))
    root = Path(__file__).resolve().parents[1]
    names = ["scripts/cache_stage3.py","scripts/compare_fusion.py","scripts/verify_fusion.py",
             "src/fcfoundation/fusion.py", "configs/stage3_fusion.json", "tests/test_fusion.py"]
    report["source_sha256"] = {name:sha(root/name) for name in names}
    report["paired_vector_cache_sha256"] = sha(args.cache)
    report["all_validation_scores_reproduced"] = True
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
