"""Freeze the two manifests from source rosters. Preserve the parent validation mask bytes."""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, csv, os
import h5py, numpy as np

os.umask(0o077)
fc = Path("/root/autodl-tmp/fc")
dest = fc / "runs/task6"
priv = dest / "private"
priv.mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def write(name, value):
    data = (
        value
        if isinstance(value, bytes)
        else (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    p = priv / name
    if p.exists():
        assert p.read_bytes() == data
    else:
        t = p.with_suffix(".tmp")
        t.write_bytes(data)
        t.replace(p)
    return sha(data)


source = fc / "data/coordinate_v2_task17/revision-6ibr87eg/index.private.json"
orig = read(source)
external = {}
heads = {}
counts = defaultdict(Counter)
for task, sites, n, t in [
    ("asd", {"UM_1", "YALE"}, 757, 160),
    ("adhd", {"OHSU", "NI"}, 416, 127),
    ("sz_pooled", {"COBRE"}, 171, 127),
]:
    rows = read(fc / "runs/task30/private" / (task + ".json"))
    head = [r for r in rows if r["site"] not in sites]
    test = [r for r in rows if r["site"] in sites]
    assert (len(head), len(test)) == (n, t)
    heads[task] = [r["key"] for r in head]
    pos = [r["key"] for r in test if r["y"] == 1]
    neg = [r["key"] for r in test if r["y"] == 0]
    bal = set(
        pos
        + sorted(
            neg, key=lambda k: hashlib.sha256(("task4|11|" + k).encode()).digest()
        )[: len(pos)]
    )
    external[task] = [
        dict(key=r["key"], site=r["site"], balanced=r["key"] in bal) for r in test
    ]
    counts[task].update(
        head=n, test=t, cases=len(pos), controls=len(neg), balanced=len(bal)
    )
excluded = {r["key"] for rr in external.values() for r in rr}
assert all(not excluded.intersection(v) for v in heads.values())
train = []
val = []
by = defaultdict(Counter)
for r in orig:
    key = r["dataset"] + "/" + r["id"]
    if key in excluded or r["dataset"] == "COBRE":
        continue
    (train if r["split"] == "train" else val).append(key)
    by[r["dataset"]][r["split"]] += 1
assert (len(train), len(val)) == (3717, 191)
with h5py.File(str(fc / "data/ABCD9092.mat")) as f:
    ids = [
        "ABCD/"
        + np.asarray(f[ref][...], dtype="<u2")
        .tobytes()
        .decode("utf-16-le")
        .strip("\x00 \t\n\r")
        for ref in f["SubjectID"][...].ravel()
    ]
assert len(ids) == len(set(ids)) == 9092 and not (set(ids + train) & set(val))
maskdir = fc / "data/task18_preflight_673aac7/private"
index = read(maskdir / "validation_masks_index.json")
blob = (maskdir / "validation_masks.bin").read_bytes()
sub = []
out = bytearray()
seen = set()
for ds, person, atlas, n, start, length in index:
    key = ds + "/" + str(person)
    if key not in val:
        continue
    assert start + length <= len(blob) and length == (n * n + 7) // 8
    sub.append([ds, person, atlas, n, len(out), length])
    out.extend(blob[start : start + length])
    seen.add(key)
assert seen == set(val)
hashes = {
    k: write(k, v)
    for k, v in [
        ("validation.json", val),
        ("mask-index.json", sub),
        ("masks.bin", bytes(out)),
        ("head-development.json", heads),
        ("site-tests.json", external),
    ]
}
for name, people in [("Clean", train), ("Clean+ABCD", train + ids)]:
    assert len(set(people)) == len(people) and not set(people) & excluded
    hashes[name] = write(
        name + ".json",
        dict(
            version="task6-v1",
            people=people,
            validation_sha=hashes["validation.json"],
            mask_sha=hashes["masks.bin"],
            mask_index_sha=hashes["mask-index.json"],
        ),
    )
record = dict(
    version="task6-v1",
    clean=len(train),
    clean_abcd=len(train + ids),
    abcd=len(ids),
    validation=len(val),
    validation_views=len(sub),
    source_index_sha=sha(source.read_bytes()),
    parent_mask_sha=sha(blob),
    hashes=hashes,
    datasets=dict(by),
    development=dict(counts),
)
(dest / "freeze.json").write_text(json.dumps(record, indent=2) + "\n")
