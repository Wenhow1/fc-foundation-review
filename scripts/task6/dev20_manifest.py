"""Bind the original Clean development roles to the frozen person folds and view index."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile


BASE = Path("/root/autodl-tmp/fc")
DEVELOPMENT_SHA = "4e7d293b74ef560607495973e5e2416a5368bd0621de6ece17936b6f41558e21"
FOLDS_SHA = "3fd2f09efd60bc5955e405b6568a085f1b5de1c68a971537194617e6931965ec"
INDEX_SHA = "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6"
# (development role, label/fold source, dataset, people, reserved sites)
TASKS = {
    "asd": ("asd", "asd", "ABIDE-I", 757, {"UM_1", "YALE"}),
    "adhd": ("adhd", "adhd", "ADHD-200", 416, {"OHSU", "NI", "NYU"}),
    "ucla": ("sz_pooled", "sz_ucla", "SZ_UCLA", 171, set()),
}


def signed_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Metadata digest mismatch for {path.name}")
    return data


def publish(path, value):
    """Publish a private, immutable JSON; identical reruns are safe."""
    data = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing {path.name} differs from the verified input")
    finally:
        tmp.unlink()
    return hashlib.sha256(data).hexdigest()


def development_atlases(base, allowed):
    release = base / "data/task21_scale/v21"
    rows = json.loads(signed_bytes(release / "index.private.json", INDEX_SHA))
    cache_root = (base / "data/coordinate_v2_task17/revision-6ibr87eg").resolve()
    views = {}
    for row in rows:
        key = row["dataset"] + "/" + row["id"]
        if key not in allowed:
            continue
        atlases = row["atlases"]
        if key in views or not atlases or len(atlases) != len(set(atlases)):
            raise ValueError("Malformed development view registration")
        cache = (cache_root / row["cache"]).resolve()
        if not cache.is_relative_to(cache_root) or not cache.is_file():
            raise ValueError("A registered development cache file is unavailable")
        views[key] = atlases
    if views.keys() != allowed:
        raise ValueError("Missing development subjects in the signed view registry")
    return views


def bind_task(base, keys, task, views, freeze):
    _, source, dataset, expected, reserved = TASKS[task]
    eligible = set(keys)
    if len(keys) != len(eligible) or len(eligible) != expected:
        raise ValueError(f"Unexpected population for {task}")
    run = base / "runs/task30"
    spec = freeze[source]
    all_labels = json.loads(signed_bytes(run / "private" / (source + ".json"), spec["roster_sha256"]))
    labels = {}
    for row in all_labels:
        key = row["key"]
        if key not in eligible:
            continue
        if (key in labels or key.split("/", 1)[0] != dataset or row["ds"] != dataset
                or row["site"] in reserved or row["group"] != key
                or row["y"] not in (0, 1) or spec["atlas"] not in views[key]):
            raise ValueError(f"Invalid development metadata for {task}")
        labels[key] = row["y"]
    folds = {}
    for i in range(5):
        name = f"fold{i}.txt"
        path = run / "repo/configs/downstream" / source / name
        for key in signed_bytes(path, spec["files"][name]).decode().splitlines():
            if key not in eligible:
                continue
            if key in folds:
                raise ValueError(f"Repeated development subject across {task} folds")
            folds[key] = i
    if labels.keys() != eligible or folds.keys() != eligible:
        raise ValueError(f"Incomplete development fold or label coverage for {task}")
    rows = [dict(key=k, y=labels[k], fold=folds[k], atlases=views[k]) for k in keys]
    parts = [[r for r in rows if r["fold"] == i] for i in range(5)]
    if any({r["y"] for r in part} != {0, 1} for part in parts):
        raise ValueError(f"Missing class in a development fold for {task}")
    summary = dict(people=len(rows), positives=sum(labels.values()),
                   folds=[len(part) for part in parts], views=sum(len(r["atlases"]) for r in rows),
                   atlas_people=dict(Counter(a for r in rows for a in r["atlases"])),
                   atlas_combinations=dict(Counter("+".join(r["atlases"]) for r in rows)))
    return rows, summary


def build(job, base):
    os.umask(0o077)
    task6 = base / "runs/task6"
    roles = json.loads(signed_bytes(task6 / "split-design/development.json", DEVELOPMENT_SHA))
    if set(roles) != {item[0] for item in TASKS.values()}:
        raise ValueError("Unexpected development role set")
    allowed = {k for keys in roles.values() for k in keys}
    if len(allowed) != sum(item[3] for item in TASKS.values()):
        raise ValueError("Development roles overlap or have incorrect total size")
    views = development_atlases(base, allowed)
    freeze = json.loads(signed_bytes(base / "runs/task30/repo/configs/downstream/freeze.json", FOLDS_SHA))
    tasks, summary = {}, {}
    for task, (role, *_) in TASKS.items():
        tasks[task], summary[task] = bind_task(base, roles[role], task, views, freeze)

    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = dict(version=1, development_sha256=DEVELOPMENT_SHA, tasks=tasks,
                    fold_registry_sha256=FOLDS_SHA, atlas_registry_sha256=INDEX_SHA)
    digest = publish(job / "manifest.json", manifest)
    receipt = dict(version=1, development_sha256=DEVELOPMENT_SHA, manifest_sha256=digest,
                   atlas_registry_sha256=INDEX_SHA, fold_registry_sha256=FOLDS_SHA,
                   fold_policy="original frozen five folds restricted to development people",
                   label_and_fold_sources={k: v[1] for k, v in TASKS.items()}, tasks=summary,
                   people=len(allowed), views=sum(s["views"] for s in summary.values()))
    publish(job / "manifest_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--base", default=BASE, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.job, args.base), sort_keys=True))
