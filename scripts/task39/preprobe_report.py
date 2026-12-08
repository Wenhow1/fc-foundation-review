"""Verify the two downstream-independent endpoints. Export only aggregate results."""
import argparse
import json
from pathlib import Path

import numpy as np

from materials import RELEASE, sha

PANELS = ("72", "217")
COUNTS = {"72": 72, "217": 179, "pooled": 251}


def load(folder, name):
    with (folder / name).open() as stream:
        return json.load(stream)


def alignment(candidate, baseline, paired):
    np.testing.assert_array_equal(candidate["panel"], baseline["panel"])
    np.testing.assert_array_equal(candidate["keys"], baseline["keys"])
    assert len(candidate["keys"]) == len(set(candidate["keys"])) == COUNTS["pooled"]
    panel = baseline["panel"]
    x, y = baseline["loss"], candidate["loss"]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    difference = x - y
    rng = np.random.default_rng(11)
    pooled_draws = np.zeros(10000)
    result = {}
    for name in (*PANELS, "pooled"):
        selected = np.full(len(panel), True) if name == "pooled" else panel == name
        d = difference[selected]
        assert len(d) == COUNTS[name]
        if name == "pooled":
            draws = pooled_draws / len(d)
        else:
            indices = rng.integers(len(d), size=(10000, len(d)))
            draws = d[indices].mean(axis=1)
            pooled_draws += len(d) * draws
        interval = np.percentile(draws, (2.5, 97.5)).tolist()
        np.testing.assert_allclose([d.mean(), *interval], paired[name], rtol=0, atol=1e-12)
        result[name] = dict(people=len(d), baseline_mean_distance=float(x[selected].mean()),
                            candidate_mean_distance=float(y[selected].mean()),
                            improvement=float(d.mean()), paired_95pct=interval)
    return result


def report(root, rest):
    reference = root / "X0"
    ref_receipt = load(reference, "heldout_retrieval.json")
    assert ref_receipt["checkpoint_sha256"] == rest["X0"]["checkpoint_sha256"]
    assert round(rest["X0"]["mean_percent"], 3) == 25.859
    summary = dict(release=RELEASE, rest2_72=rest, alignment={},
                   comparison="X0 distance minus candidate distance; positive is improvement",
                   bootstrap=dict(unit="person", strata=list(PANELS), repetitions=10000, seed=11),
                   adhd_uniform_manifest=ref_receipt["adhd_uniform_manifest"])
    for arm in ("K1", "K1P"):
        folder = root / arm
        receipt = load(folder, "heldout_retrieval.json")
        assert receipt["coverage"] == ref_receipt["coverage"] == {"72": 72, "217": 179}
        assert receipt["adhd_uniform_manifest"] == summary["adhd_uniform_manifest"]
        assert receipt["checkpoint_sha256"] == rest[arm]["checkpoint_sha256"]
        comparison = load(folder, "heldout_vs_X0.json")
        assert comparison["revision"] == 1 and comparison["positive_is_improvement"]
        summary.setdefault("source_sha256", {})[arm] = {
            "heldout_retrieval": sha(folder/"heldout_retrieval.json"),
            "paired_result": sha(folder/"heldout_vs_X0.json"),
            "panel_implementation": receipt["panel_implementation_sha256"],
        }
        with np.load(folder / "alignment.private.npz") as candidate, np.load(reference / "alignment.private.npz") as baseline:
            summary["alignment"][arm] = alignment(candidate, baseline, comparison["paired"])
        rest[arm]["delta_vs_X0_pp"] = rest[arm]["mean_percent"] - rest["X0"]["mean_percent"]
    summary["criteria"] = dict(rest2_K1_pass=rest["K1"]["delta_vs_X0_pp"] >= -.5,
                               diagnostic_alignment_used_as_gate=False, K1_overall="pending five paired frozen probes")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "rest", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = report(args.root, json.loads(args.rest.read_text()))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
