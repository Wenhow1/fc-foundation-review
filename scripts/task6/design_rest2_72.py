"""Run the registered paired REST1/REST2 readout for the two original full E20 models."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE = Path("/data2/project-user/neurostorm_2d/fc_foundation")
JOB = BASE / "task6/design-rest2-72"
ARCHIVE = JOB / "original-code"
REFERENCE = BASE / "gps_baseline_v1_gpu_20261117"
SPLIT = "770eab456213bf64ebe1732bd86b56c7ec9e297a143092983d3cb7e8e5ad188f"
MASK = "c2bb7303d2d6d18d5e10fa3c3cbeaa96c644b7a9748d807303f9d485f08dea64"
SCANS = {
    "validation": "3948a0414d4f0331db663f0c267ee0a998821282136e4dd03405af6a8e5a1e3c",
    "second": "3fb5677717eeba4b79abba50ee1459c72c04aece08fc04e09f90199c2d76112a",
}
MODELS = {
    "design-clean": ("2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981", 4660,
                     "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331"),
    "design-abcd": ("d9e30a8f69d4d86210c12d2d04aadba2fdd20abdd067064cbd385bf8c771af91", 16020,
                    "0c30b8e9be0ac868542a5fafdf3bee3804a3a0b46a8eea87191aef5b0ca00a9b"),
}
MEAN = "2d44cd70d207ca20c5760e32658764b5dcb4e88255056461266c7219d39ded78"


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def runtime():
    sys.path.insert(0, str(BASE / "task6/school-v2-readouts/code"))
    from school_e20_readouts import runtime as setup
    setup()
    sys.path.insert(0, str(ARCHIVE))
    import torch
    require(not torch.cuda.is_available() and torch.get_num_threads() <= 2, "CPU-only run required")
    torch.use_deterministic_algorithms(True)


def inputs_and_reference(*, archive_root=BASE, roster_root=BASE / "task6/split-design"):
    import numpy as np
    from gps_baseline_v1 import dev_data, data_digest, make_mask
    from hcp_coordinate_holdout import coordinates, FAMILIES

    cache = dev_data()
    require(cache["split_sha256"] == SPLIT, "Wrong historical split")
    for key, signed in SCANS.items():
        require(len(cache[key]) == 72 and data_digest(cache[key]) == signed, f"Changed {key} cache")
    compact = set(cache) == {"split_sha256", "validation", "second"}
    first, second = cache["validation"], cache["second"]
    keys = {"HCP-Aging/" + str(row["subject_key"][1]) for row in first}
    require(len(keys) == 72, "Duplicate person")
    overlap = {}
    design = roster_root
    for cohort, roster_file in (("design-clean", "Clean.json"), ("design-abcd", "Clean+ABCD.json")):
        roster = design / roster_file
        require(digest(roster) == MODELS[cohort][2], "Unregistered training roster")
        training = read(roster)["people"]
        require(sum(key.startswith("HCP-Aging/") for key in training) > 0, "Wrong training identity scheme")
        overlap[cohort] = len(keys.intersection(training))
    # Keep just the registered internal pair. No alternate cohort or test loader is called.
    del cache
    hasher = hashlib.sha256()
    for a, b in zip(first, second, strict=True):
        require(a["subject_key"] == b["subject_key"] and a["subject_key"][0] == "A02", "Wrong pair")
        # The compact AutoDL copy retains the signed person keys, atlas IDs and FC bytes.
        if not compact or "scan_directory" in a:
            require(Path(a["scan_directory"]).name == "rfMRI_REST1", "Unexpected source scan")
        require({len(v["fc"]) for v in a["views"]} == set(FAMILIES) and len(a["views"]) == 5,
                "Incomplete atlas coverage")
        for v, w in zip(a["views"], b["views"], strict=True):
            require(v["atlas_id"] == w["atlas_id"] and v["fc"].shape == w["fc"].shape, "Changed paired atlas")
            hasher.update(make_mask(a, v, "validation", 0).numpy().tobytes())
    require(hasher.hexdigest() == MASK, "Changed held edges")
    reference_root = archive_root / "gps_baseline_v1_gpu_20261117"
    reference = reference_root / "hcp_errors.private.npy"
    require(digest(reference) == MEAN == read(reference_root / "hcp_result.json")["errors_sha256"],
            "Reference denominator changed")
    baseline = np.load(reference, allow_pickle=False)[:, :, 0, :]
    old = archive_root / "gps_stability_20261118/jobs/S2_11"
    old_errors = np.load(old / "e20.private.npy", allow_pickle=False)
    require(baseline.shape == old_errors.shape == (72, 5, 2), "Invalid historical arrays")
    replay = 100 * (1 - old_errors.mean((0, 1)) / baseline.mean((0, 1)))
    np.testing.assert_allclose(replay, read(old / "epochs.json")[19]["E"], rtol=0, atol=1e-8)
    return first, second, coordinates(archive_root / "gps_stability_20261118"), baseline, replay.tolist(), overlap


def bind(name):
    import torch
    from formal_bn import FormalBN
    signed, steps, split = MODELS[name]
    path = JOB / "weights" / (name + "-E20.pt")
    require(digest(path) == signed, "Checkpoint digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = state["config"]
    done = read(JOB / "weights" / (name + "-done.json"))
    expected = dict(arm="full", batch=16, weight=.1, seed=11, split=split, epochs=20, cohort=name,
                    available_smoke=False, source=cfg["source"])
    require(cfg == expected and done == dict(epoch=20, updates=steps, config=expected), "Different recipe")
    require((state["epoch"], state["step"]) == (20, steps) and len(state["history"]) == 20 and
            state["history"][-1]["updates"] == steps, "Incomplete checkpoint")
    for filename, expected_sha in cfg["source"].items():
        require(digest(ARCHIVE / filename) == expected_sha, "Training source changed: " + filename)
        loaded = sys.modules[Path(filename).stem]
        require(Path(loaded.__file__).resolve() == (ARCHIVE / filename).resolve(), "Unexpected module: " + filename)
    model = FormalBN("full", "region")
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False)


def score(model, a, b, coords, smoke):
    from gps_baseline_v1 import make_mask
    from hcp_coordinate_holdout import FAMILIES
    from v2_model import inputs
    import torch
    result = []
    for v, w in zip(a["views"], b["views"], strict=True):
        fc, other = v["fc"], w["fc"]
        mask = make_mask(a, v, "validation", 0)
        ij = mask.triu(1).nonzero().T
        xyz = coords[a["subject_key"][0], len(fc)]["true"]
        cell = "HCP-Aging/" + FAMILIES[len(fc)]
        graph = inputs(cell, fc, xyz, mask, None, False)
        if smoke:
            alternate = inputs(cell, fc.masked_fill(mask, -0.83), xyz, mask, None, False)
            require(torch.equal(graph[1], alternate[1]) and
                    all(torch.equal(getattr(graph[2], k), getattr(alternate[2], k))
                        for k in ("x", "edge_index", "edge_attr")), "Held values entered V2 input")
        h = model.encode([graph])[0]
        # The original decoder consumes the same three symmetric features in 2,048-edge blocks.
        pred = []
        for block in ij.split(2048, dim=1):
            u, z = h[block[0]], h[block[1]]
            features = torch.cat((u + z, (u - z).abs(), u * z), dim=1)
            pred.append(model.decoder(features).flatten())
        values = torch.cat(pred).double()
        errors = []
        for target in (fc, other):
            truth = target[tuple(ij)]
            mse = (values - truth.double()).square().mean()
            if smoke:
                torch.testing.assert_close(mse, model.reconstruct(h, ij, truth).double(), rtol=2e-5, atol=1e-8)
            errors.append(float(mse))
        result.append(errors)
    return result


def execute(stage):
    import numpy as np
    import torch
    first, second, coords, baseline, replay, overlap = inputs_and_reference()
    binding = dict(script=digest(Path(__file__)), weights={name: s[0] for name, s in MODELS.items()},
                   scans=SCANS, split=SPLIT, mask=MASK, reference=MEAN, historical_replay_E=replay, training_identity_overlap=overlap)
    models = {name: bind(name) for name in MODELS}
    smoke_path = JOB / "smoke.json"
    with torch.inference_mode():
        if stage == "smoke":
            t = time.monotonic()
            errors = {name: score(model, first[0], second[0], coords, smoke=True) for name,model in models.items()}
            require(np.isfinite(list(errors.values())).all(), "Nonfinite smoke")
            save(smoke_path, dict(binding=binding, passed=True, people=1, paired_atlases=5, seconds=time.monotonic()-t))
            return
        require(read(smoke_path)["binding"] == binding and read(smoke_path)["passed"], "Smoke binding mismatch")
        private = JOB / "people-private"
        private.mkdir(mode=0o700, exist_ok=True)
        binding_path = private / "binding.json"
        if binding_path.exists():
            require(read(binding_path) == binding, "Resume binding mismatch")
        else:
            require(not list(private.glob("person-*.json")), "Unbound partial results")
            save(binding_path, binding)
        errors = {name: [] for name in MODELS}
        for i, (a, b) in enumerate(zip(first, second, strict=True)):
            path = private / f"person-{i:03d}.json"
            if path.exists():
                person = read(path)
                require(person["key"] == list(a["subject_key"]), "Saved person order changed")
            else:
                scores = {name: score(model,a,b,coords,smoke=False) for name,model in models.items()}
                person = dict(key=list(a["subject_key"]), errors=scores)
                save(path, person)
            for name in MODELS:
                x = np.asarray(person["errors"][name])
                require(x.shape == (5,2) and np.isfinite(x).all(), "Invalid paired MSE")
                errors[name].append(x)
            save(JOB / "status.json", dict(state="running", people_complete=i+1, people_total=72, pid=os.getpid()))
    from v2_production_worker import paired
    clean, abcd = (np.asarray(errors[name]) for name in MODELS)
    # Original paired() calls its first array v2, second task10. Pass ABCD first for ABCD minus Clean.
    overall = paired(abcd, clean, baseline)["overall"]
    aggregate = dict(people=72, views_per_person=5, scans=["REST1", "REST2"], binding=binding,
                     baseline_MSE=baseline.mean((0,1)).tolist(), mse={k:np.mean(v,axis=(0,1)).tolist() for k,v in errors.items()},
                     clean_E=overall["task10_E"], abcd_E=overall["v2_E"],
                     abcd_minus_clean_pp=overall["delta_pp"], paired_percentile_CI95=overall["CI95"])
    save(JOB / "aggregate.json", aggregate)
    save(JOB / "status.json", dict(state="complete", people_complete=72, views_per_model=360))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke","formal"))
    args = parser.parse_args()
    os.umask(0o077)
    with (JOB / "cpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            runtime()
            execute(args.stage)
        except Exception as exc:
            save(JOB / "status.json", dict(state="failed", stage=args.stage, error=repr(exc)))
            raise
