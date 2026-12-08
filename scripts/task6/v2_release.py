"""Approved inputs for the 22:16 split. Read only development-side FCs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROSTERS = {
    "Clean": (4501, "2d8dc3f00aaf05657478a7e5a77fb3bc5e6ae4bfe8d145a0ceb33c42849a0ede"),
    "Clean+ABCD": (13593, "2fc6d87fbcc9335e420a15c3db348e5595824ae159f63aff3c32875a75bf1b88"),
}
DESIGN_ROSTERS = {
    "Clean": (3717, "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331"),
    "Clean+ABCD": (12809, "0c30b8e9be0ac868542a5fafdf3bee3804a3a0b46a8eea87191aef5b0ca00a9b"),
}
GEOMETRY = {"ABCD/Shen268": "YaleNeuroConnect/Shen268", "ABIDE-II/AAL116": "ABIDE-I/AAL116"}


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_roster(root, name, design=False):
    path = root / ("split-design" if design else "split-2216") / (name + ".json")
    n, expected = (DESIGN_ROSTERS if design else ROSTERS)[name]
    if file_sha(path) != expected:
        raise ValueError("Frozen roster SHA mismatch: " + name)
    people = json.loads(path.read_text())["people"]
    if len(people) != n or len(set(people)) != n:
        raise ValueError("Invalid frozen roster: " + name)
    return path, people


class Abcd:
    def __init__(self, base, people):
        import h5py
        self.file = h5py.File(base / "data/ABCD9092.mat", "r")
        self.source = self.file["fMRI"]
        ids = ["ABCD/" + np.asarray(self.file[ref], dtype="<u2").tobytes()
               .decode("utf-16-le").strip("\x00 \t\n\r") for ref in self.file["SubjectID"][...].ravel()]
        if self.source.shape != (9092, 268, 268) or ids != [k for k in people if k.startswith("ABCD/")]:
            raise ValueError("ABCD source IDs or matrix shape differ from freeze")
        self.index = {key: i for i, key in enumerate(ids)}
        path = base / "runs/arch25/slots45/repo/configs/coordinates/A09_Shen268.tsv"
        if file_sha(path) != "2e3b297d9adccf9cee874c96ca0215d4283a7b7270b56b4abea11339aaed77bc":
            raise ValueError("Shen268 coordinate table differs")
        with path.open() as fp:
            rows = list(csv.DictReader(fp, delimiter="\t"))
        if [int(r["label_key"]) for r in rows] != list(range(1, 269)):
            raise ValueError("Shen268 coordinate labels out of order")
        xyz = [[float(row[k]) / 100 for k in ("x_mm", "y_mm", "z_mm")] for row in rows]
        self.xyz = torch.tensor(xyz, dtype=torch.float32)

    def views(self, key):
        r = np.tanh(self.source[self.index[key]]).astype(np.float32)
        if not np.isfinite(r).all():
            raise ValueError("ABCD nonfinite FC after inverse Fisher transform")
        return [("Shen268", torch.from_numpy(r), self.xyz)]


def development_index(root, eligible):
    """Optional approved ABIDE-II release, supplied by the FC production step."""
    directory = root / "abide2-approved"
    receipt = directory / "receipt.json"
    if not receipt.is_file():
        return {}
    proof = json.loads(receipt.read_text())
    path = directory / "index.private.json"
    if file_sha(path) != proof["files"][path.name]:
        raise ValueError("ABIDE-II FC release digest mismatch")
    rows = {}
    for row in json.loads(path.read_text()):
        key = row["key"]
        if key not in eligible:
            continue
        if not row["qc_pass"] or not row["approved"]:
            continue
        if key in rows or row["atlases"] != ["AAL116"]:
            raise ValueError("Inconsistent ABIDE-II development release")
        rows[key] = row
    return rows


def development_views(root, item, seen):
    directory = (root / "abide2-approved").resolve()
    path = (directory / item["cache"]).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Unexpected ABIDE-II input path")
    if path not in seen:
        if file_sha(path) != item["sha256"]:
            raise ValueError("ABIDE-II FC hash mismatch")
        seen.add(path)
    with np.load(path, allow_pickle=False) as z:
        fc, xyz = z["fc_AAL116"], z["xyz_AAL116"]
        if (fc.shape != (116, 116) or xyz.shape != (116, 3) or not z["valid_AAL116"].all()
                or not np.isfinite(fc).all() or not np.isfinite(xyz).all() or np.max(np.abs(fc)) > 1.00001):
            raise ValueError("Invalid approved ABIDE-II FC or coordinates")
        return [("AAL116", torch.from_numpy(fc).float(), torch.from_numpy(xyz).float())]
