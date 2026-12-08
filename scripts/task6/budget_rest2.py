"""Score the budget-matched checkpoint on the signed 72 internal REST1/REST2 pairs."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

import design_rest2_72 as scoring

ROOT = Path("/root/autodl-tmp/fc")
RUNS = ROOT / "runs"
JOB = RUNS / "task6-budget-rest2-1203"
ABCD = RUNS / "task6-abcd-budget1203"
CLEAN = RUNS / "task6"
OLD_AGG = JOB / "original-aggregate.json"
REFERENCE_PHASES = (82.5547219037161, 18.326901516069462)


def checkpoint(which):
    import torch
    from formal_bn import FormalBN

    root = CLEAN if which == "reference" else ABCD
    cohort = "design-clean" if which == "reference" else "design-abcd"
    directory = root / "train/design-region-v1" / cohort / "full-b16-w0.1"
    path = directory / "epoch_020.pt"
    sha = scoring.digest(path)
    done = scoring.read(directory / "done.json")
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = done["config"]
    expected = dict(cohort=cohort, arm="full", batch=16, weight=.1, epochs=20, seed=11,
                    split=scoring.MODELS[cohort][2], available_smoke=False)
    scoring.require(done["updates"] == state["step"] == state["history"][-1]["updates"] == 4660 and
                    done["epoch"] == state["epoch"] == len(state["history"]) == 20 and cfg == state["config"] and
                    all(cfg.get(k) == v for k, v in expected.items()), "Wrong checkpoint or update budget")
    if which == "reference":
        scoring.require(sha == scoring.MODELS[cohort][0], "Original Clean E20 hash changed")
    else:
        scoring.require(bool(cfg.get("budget")), "Expected the new restricted budget")
    for filename in ("v2_model.py", "v2_release.py", "formal_bn.py", "anticollapse.py"):
        loaded = Path(sys.modules[Path(filename).stem].__file__)
        scoring.require(scoring.digest(loaded) == cfg["source"][filename], "Inference source differs: " + filename)
    model = FormalBN("full", "region")
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False), sha


def run(which, smoke):
    sys.path.insert(0, str(RUNS / "task6-dev20-full/code"))
    from dev20_features import cpu_runtime
    cpu_runtime()
    import torch
    import numpy as np

    scoring.require(not torch.cuda.is_available(), "CPU required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first, second, coords, baseline, _, overlap = scoring.inputs_and_reference(
        archive_root=ROOT / "data", roster_root=CLEAN / "split-design")
    scoring.require(overlap == {"design-clean": 0, "design-abcd": 0}, "Training overlap")
    model, sha = checkpoint(which)
    private = JOB / "private" / which
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    binding = dict(weight=sha, scans=scoring.SCANS, mask=scoring.MASK, reference=scoring.MEAN,
                   scorer=scoring.digest(Path(scoring.__file__)), runner=scoring.digest(Path(__file__)))
    binding_path = private / "binding.json"
    if binding_path.exists():
        scoring.require(binding == scoring.read(binding_path), "Resume binding changed")
    else:
        scoring.require(not any(private.glob("p*.json")), "Unbound previous rows")
        scoring.save(binding_path, binding)
    errors = []
    started = time.monotonic()
    with torch.inference_mode():
        for index, (a, b) in enumerate(zip(first, second, strict=True)):
            path = private / f"person-{index:03d}.json"
            if not path.exists():
                mse = scoring.score(model, a, b, coords, smoke=(index == 0))
                scoring.save(path, {"key": list(a["subject_key"]), "mse": mse})
            row = scoring.read(path)
            m = np.asarray(row["mse"])
            scoring.require(row["key"] == list(a["subject_key"]) and m.shape == (5, 2) and np.isfinite(m).all(),
                            "Unexpected saved participant, atlas or error")
            errors.append(m)
            if smoke:
                scoring.save(JOB / (which + "-smoke.json"), dict(binding=binding, people=1, atlases=5,
                             seconds=time.monotonic() - started, training_identity_overlap=overlap))
                return
            scoring.save(JOB / "status.json", {"phase": which, "people": index + 1, "total": len(first)})
    errors = np.asarray(errors)
    e = 100 * (1 - errors.mean((0, 1)) / baseline.mean((0, 1)))
    if which == "reference":
        np.testing.assert_allclose(e, REFERENCE_PHASES, rtol=0, atol=1e-4)
        np.testing.assert_allclose(e, scoring.read(OLD_AGG)["clean_E"], rtol=0, atol=1e-4)
        scoring.save(JOB / "reference-complete.json", dict(E=e.tolist(), binding=binding, people=72))
        return

    from v2_production_worker import paired
    reference = []
    for i, a in enumerate(first):
        row = scoring.read(JOB / "private/reference" / f"person-{i:03d}.json")
        scoring.require(row["key"] == list(a["subject_key"]), "Mismatched reference person")
        reference.append(row["mse"])
    result = paired(errors, np.asarray(reference), baseline)["overall"]
    np.testing.assert_allclose(result["task10_E"], REFERENCE_PHASES, rtol=0, atol=1e-4)
    scoring.save(JOB / "aggregate.json", dict(people=72, views_per_person=5, updates_per_arm=4660,
                 scans=["REST1", "REST2"], clean_E=result["task10_E"], addition_E=result["v2_E"],
                 difference_pp=result["delta_pp"], paired_ci95=result["CI95"], binding=binding,
                 reference_binding=scoring.read(JOB / "reference-complete.json")["binding"]))
    scoring.save(JOB / "status.json", {"phase": "complete", "people": 72})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=("reference", "budget"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    with (JOB / "scoring.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.which, args.smoke)
