"""Private CPU inference for the original design-Clean/full epoch-20 encoder."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


RUNTIME = Path("/root/autodl-tmp/fc")
ORIGINAL = RUNTIME / "runs/task6"
TRAINING = ORIGINAL / "train/design-region-v1/design-clean/full-b16-w0.1"
E20_SHA = "2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"
CLEAN_SHA = "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331"
VARIANT = os.environ.get("FC_DEV20_VARIANT", "original-full")
VARIANTS = {
    "matched-noSim": ("noSim", "design-clean", 4660, "7aa1ec50f8c4234a8f9b58198685306a60890c4775c016b24f85c19a31bf3ba7"),
    "matched-full": ("full", "design-clean", 4660, "c2bece7c395360c4fec89f72c17763c7c5877ab5a1a705227a1f156f23af6f6f"),
    "abcd-budget4660": ("full", "design-abcd", 4660, None),
    "abcd-full": ("full", "design-abcd", 16020, None),
    "noNodeMask": ("noNodeMask", "design-clean", 4660, None),
    "sameAtlas": ("sameAtlas", "design-clean", 4660, None),
}
ARCHITECTURE_ARMS = ("profile-mask-only", "network-mask-only", "profile-width-768")
VARIANTS.update({name: (name, "design-clean", 4660, None) for name in ARCHITECTURE_ARMS})
ARM,COHORT,STEPS = "full","design-clean",4660
CODE = ORIGINAL
if VARIANT != "original-full":
    ARM,COHORT,STEPS,E20_SHA = VARIANTS[VARIANT]
    if VARIANT.startswith("matched-"):
        CODE = RUNTIME / "runs/task6-repair1202-code"
        TRAINING = RUNTIME / "runs/task6-repair1202/train" / (ARM + "-half-tanh")
    else:
        if VARIANT == "abcd-budget4660":
            CODE = RUNTIME / "runs/task6-abcd-budget1203"
        if VARIANT in ARCHITECTURE_ARMS:
            CODE = RUNTIME / "runs/task6-architecture02"
        TRAINING = CODE / "train/design-region-v1" / COHORT / (ARM + "-b16-w0.1")
        E20_SHA = os.environ["FC_DEV20_CHECKPOINT_SHA"]
DEV_SHA = "4e7d293b74ef560607495973e5e2416a5368bd0621de6ece17936b6f41558e21"
INDEX_SHA = "eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6"
TASKS = {"asd": ("asd", "ABIDE-I", 757), "adhd": ("adhd", "ADHD-200", 416),
         "ucla": ("sz_pooled", "SZ_UCLA", 171)}
MAP_DIR = RUNTIME / "runs/arch25/task5/a0/whole-AAL116-1"
MAP_SHA = {
    "ABIDE-I__AAL116": "e702a926419532d070b4a691b3763451b24fc7eab32462fb1dc6cccf425ee2bd",
    "ABIDE-I__CC200": "2c8ed65e8f9868e58bc7e7c5fa8b2931c3e3a06a45089df0de01604878baea5e",
    "ADHD-200__AAL116sphere": "89ca374f2bb3ea2b2b895d6397f2d3736257cc925f62e1a7bfecae3047595588",
    "ADHD-200__CC200sphere": "bf0c5fdda2f27c2ce87c43f2cccbe8789e058997429a89575c0a8cb34f3c99c1",
    "ADHD-200__Power264": "a92404becad47ce3e69d9f8c2c5b4641cf2f37b5a35bccb201e2eb27b5450f3c",
    "SZ_UCLA__AAL116sphere": "89ca374f2bb3ea2b2b895d6397f2d3736257cc925f62e1a7bfecae3047595588",
    "SZ_UCLA__Power264": "a92404becad47ce3e69d9f8c2c5b4641cf2f37b5a35bccb201e2eb27b5450f3c",
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as fp:
        tmp = Path(fp.name)
        try:
            writer(fp)
            fp.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    data = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda fp: fp.write(data))


def setup_runtime(*, cpu_only=True):
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(FC_DATA_ROOT=str(RUNTIME / "data"),
                      FC_SCALE_RUN=str(RUNTIME / "runs/task21"),
                      FC_CONFIRM_RUN=str(RUNTIME / "runs/task22"),
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    sys.dont_write_bytecode = True
    paths = [CODE, ORIGINAL, ORIGINAL / "deps-2216", RUNTIME / "runs/arch25/code",
             RUNTIME / "runs/nov24_grid/code", RUNTIME / "ops/task29", RUNTIME / "ops/task22",
             RUNTIME / "ops/task21", RUNTIME / "ops/task27/repo/scripts/infra27",
             RUNTIME / "ops/task27/repo/src/fcfoundation", RUNTIME / "repo/scripts", RUNTIME / "repo/src"]
    sys.path[:0] = [str(p) for p in paths]
    os.chdir(RUNTIME / "data/task18_preflight_673aac7")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def approved_rows(job, task):
    group, dataset, expected = TASKS[task]
    manifest = read(job / "manifest.json")
    dev = ORIGINAL / "split-design/development.json"
    require_digest(dev, DEV_SHA)
    if manifest["version"] != 1 or manifest["development_sha256"] != DEV_SHA:
        raise ValueError("Development manifest binding differs")
    keys = set(read(dev)[group])
    people = manifest["tasks"][task]
    if (len(keys) != expected or len(people) != expected or
            {r["key"] for r in people} != keys):
        raise ValueError("Manifest does not match all frozen development identities")
    path = RUNTIME / "data/task21_scale/v21/index.private.json"
    require_digest(path, INDEX_SHA)
    approved = {}
    for row in read(path):
        key = row["dataset"] + "/" + row["id"]
        if key in keys:
            if row["dataset"] != dataset or key in approved or "additional" in row:
                raise ValueError("Duplicate or unexpected development cache source")
            approved[key] = row
    if approved.keys() != keys:
        raise ValueError("Missing development cache sources")
    maps = {}
    for person in people:
        row = approved[person["key"]]
        atlases = set(row["atlases"])
        if not atlases or len(atlases) != len(person["atlases"]) or atlases != set(person["atlases"]):
            raise ValueError("Manifest does not match this person's registered atlases")
        for atlas in atlases:
            name = dataset + "__" + atlas
            maps[name] = MAP_SHA[name]
    for name, value in maps.items():
        require_digest(MAP_DIR / (name + ".npy"), value)
    return [approved[p["key"]] for p in people], maps


def checkpoint():
    import torch
    from formal_bn import FormalBN
    ck_path = TRAINING / "epoch_020.pt"
    require_digest(ck_path, E20_SHA)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    expected = {"cohort": COHORT, "arm": ARM, "weight": 0 if ARM=="noSim" else .1, "batch": 16,
                "seed": 11, "epochs": 20, "available_smoke": False, "split": CLEAN_SHA if COHORT=="design-clean" else "0c30b8e9be0ac868542a5fafdf3bee3804a3a0b46a8eea87191aef5b0ca00a9b"}
    if (any(cfg.get(k) != v for k, v in expected.items()) or ("repair" in cfg) != VARIANT.startswith("matched-") or
            (ck["epoch"], ck["step"]) != (20, STEPS) or len(ck["history"]) != 20 or
            ck["history"][-1]["updates"] != STEPS or
            read(TRAINING / "done.json") != {"epoch": 20, "updates": STEPS, "config": cfg}):
        raise ValueError("Checkpoint is not the original completed design-Clean/full E20")
    if VARIANT == "abcd-budget4660":
        budget = cfg["budget"]
        if (budget["blocks"], budget["people_per_block"], budget["roster_people"],
                budget["people_presentations"]) != (20, 3717, 12809, 74340):
            raise ValueError("Wrong equal-update ABCD checkpoint")
    for name, expected_sha in cfg["source"].items():
        require_digest(CODE / name, expected_sha)
    from v2_model import V2
    if ARM in ARCHITECTURE_ARMS:
        from architecture02_models import make_model
        model = make_model(ARM)
    else:
        model = V2(ARM) if ARM=="noSim" else FormalBN(ARM, "region")
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False), cfg


def feature_path(job, row, atlas):
    key = (row["dataset"] + "/" + row["id"]).encode()
    return job / "features" / (hashlib.sha256(key).hexdigest() + "__" + atlas + ".npy")


def select_rows(rows, args):
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        return rows[:args.limit]
    if args.keys is None:
        return rows
    requested = read(args.keys)
    allowed = {r["dataset"] + "/" + r["id"]: r for r in rows}
    if (not isinstance(requested, list) or not requested or len(set(requested)) != len(requested)
            or not set(requested).issubset(allowed)):
        raise ValueError("--keys requires unique development keys in the selected task")
    return [allowed[k] for k in requested]


def extract(job, task, rows, all_rows, maps):
    import numpy as np
    import torch
    from anticollapse import regions
    from v2_model import inputs, legacy

    meta = job / "feature-status"
    model, cfg = checkpoint()
    binding = {"protocol": "dev20-full-fc-region-encoder-v1", "checkpoint_sha256": E20_SHA,
               "config": cfg, "development_sha256": DEV_SHA, "index_sha256": INDEX_SHA,
               "maps": maps, "entry_sha256": digest(Path(__file__).resolve()),
               "torch_version": str(torch.__version__), "device": "cpu", "threads": 2}
    bind_path = meta / (task + "-binding.json")
    if bind_path.exists():
        if read(bind_path) != binding:
            raise ValueError("Feature cache belongs to a different inference configuration")
    else:
        if any(feature_path(job, r, a).exists() for r in all_rows for a in r["atlases"]):
            raise ValueError("Existing feature arrays lack the extraction binding")
        write_json(bind_path, binding)
    masks = {}
    for name in maps:
        dataset, atlas = name.split("__")
        w, mask = regions(dataset + "/" + atlas)
        if (w.shape[0] != 116 or mask.shape != (116,) or not mask.any() or
                not torch.isfinite(w).all() or not torch.allclose(w.sum(1), mask.float(), atol=1e-5)):
            raise ValueError("Invalid registered regional pooling matrix")
        masks[atlas] = mask.numpy()
        out = job / "coverage" / (name + ".npy")
        if out.exists():
            saved = np.load(out, allow_pickle=False)
            if saved.dtype != np.bool_ or not np.array_equal(saved, masks[atlas]):
                raise ValueError("Cached coverage mask differs from the registered overlap")
        else:
            atomic_write(out, lambda fp: np.save(fp, masks[atlas], allow_pickle=False))

    done = cached = 0
    seen = set()
    start = time.monotonic()
    target = sum(len(r["atlases"]) for r in rows)
    status_path = meta / (task + "-progress.json")
    with torch.inference_mode():
        for i, row in enumerate(rows, 1):
            missing = []
            for atlas in row["atlases"]:
                path = feature_path(job, row, atlas)
                if not path.exists():
                    missing.append(atlas)
                    continue
                x = np.load(path, allow_pickle=False)
                if (x.shape != (116, 1024) or x.dtype != np.float32 or
                        not np.isfinite(x).all() or x[~masks[atlas]].any()):
                    raise ValueError("Malformed cached regional feature array")
                cached += 1
            for atlas, fc, xyz in legacy.e.w.views(dict(row, atlases=missing), legacy.e.DATA, seen) if missing else ():
                cell = row["dataset"] + "/" + atlas
                n = len(fc)
                if (fc.shape != (n, n) or xyz.shape != (n, 3) or not xyz.isfinite().all() or
                        not fc.isfinite().all() or fc.abs().max() > 1.00001 or
                        not torch.allclose(fc, fc.T, atol=1.e-5, rtol=0)):
                    raise ValueError("Invalid registered FC or coordinates")
                view = inputs(cell, fc, xyz, torch.zeros_like(fc, dtype=torch.bool), None, False)
                if view[2].edge_index.shape != (2, n * (n - 1)):
                    raise ValueError("Full off-diagonal FC was not presented to the encoder")
                hidden = model.encode([view])
                if len(hidden) != 1 or hidden[0].shape != (n, 1024):
                    raise ValueError("Unexpected encoder representation")
                if ARM == "noSim":
                    w, supported = regions(cell)
                    pooled, valid = (w @ hidden[0])[None], supported[None]
                else:
                    pooled, valid = model.pooled([view], hidden, [row["dataset"]])
                x = pooled[0].numpy()
                if (x.dtype != np.float32 or x.shape != (116, 1024) or not np.isfinite(x).all()
                        or not np.array_equal(valid[0].numpy(), masks[atlas]) or x[~masks[atlas]].any()):
                    raise ValueError("Invalid pooled encoder representation")
                atomic_write(feature_path(job, row, atlas), lambda fp: np.save(fp, x, allow_pickle=False))
                done += 1
            progress = {"task": task, "people": i, "selected_people": len(rows), "views_written": done,
                        "views_reused": cached, "selected_views": target, "seconds": time.monotonic() - start}
            if i == 1 or i % 10 == 0 or i == len(rows):
                write_json(status_path, progress)
                print(json.dumps(progress), flush=True)
    if done + cached != target:
        raise ValueError("Incomplete registered person/atlas coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int)
    subset.add_argument("--keys", type=Path)
    args = parser.parse_args()
    job = args.job.resolve()
    if args.keys is not None:
        args.keys = args.keys.resolve()
    os.umask(0o077)
    setup_runtime()
    all_rows, maps = approved_rows(job, args.task)
    rows = select_rows(all_rows, args)
    for name in ("feature-status", "features", "coverage"):
        (job / name).mkdir(mode=0o700, exist_ok=True)
    with (job / "feature-status" / (args.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extract(job, args.task, rows, all_rows, maps)


if __name__ == "__main__":
    main()
