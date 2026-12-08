"""First pass of the nonexternal ABIDE-I recipe audit on the available PCP derivative."""

import csv, hashlib, json, os
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

os.umask(0o077)
base = Path("/data2/project-user/neurostorm_2d/fc_foundation")
root = base / "task6"
ab = Path("/data/data_repo/FC_dataset/ABIDE")


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


idx = base / "coordinate_v2_task17/revision-6ibr87eg"
roster = set(load(root / "Clean.json")["people"])
meta = {
    int(r["SUB_ID"]): r["FILE_ID"]
    for r in csv.DictReader(
        (ab / "meta/Phenotypic_V1_0b_preprocessed1.csv").open(encoding="utf-8-sig")
    )
}


def bold(key):
    return ab / "raw/cpac/filt_global/func_preproc" / (key + "_func_preproc.nii.gz")


eligible = [
    r
    for r in load(idx / "index.private.json")
    if r["dataset"] == "ABIDE-I"
    and r["dataset"] + "/" + r["id"] in roster
    and "AAL116" in r["atlases"]
    and bold(meta[int(r["id"])]).is_file()
]
eligible.sort(key=lambda r: hashlib.sha256(("task6|11|" + r["id"]).encode()).digest())
assert len(eligible) >= 20
row_audit = os.environ.get("MATCH_ROWS") == "1"
work = root / ("recipe20_match" if row_audit else "recipe20")
work.mkdir(exist_ok=True)
people = [r["id"] for r in eligible[:20]]
if row_audit:
    assert people == load(root/"recipe20"/"roster.json")
p = work / "roster.json"
if p.exists():
    assert load(p) == people
else:
    p.write_text(json.dumps(people))
ref = base / "task14_cerebellar_control_20261118/templates/aal.nii.gz"
assert sha(ref) == "40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2"
table = list(
    csv.DictReader((base / "sealed1125/code/ABIDE_AAL116.tsv").open(), delimiter="\t")
)
assert [int(r["fc_row"]) for r in table] == list(range(1, 117))
for i, row in enumerate(eligible[:20]):
    dst = work / (str(i) + ".json")
    if dst.exists():
        continue
    cache = idx / row["cache"]
    assert sha(cache) == row["sha256"]
    with np.load(cache) as z:
        target = z["fc_AAL116"].copy()
    im = nib.load(bold(meta[int(row["id"])]))
    shape = im.shape[:3]
    labels = np.asarray(
        resample_from_to(nib.load(ref), (shape, im.affine), order=0).dataobj
    ).ravel()
    xyz = nib.affines.apply_affine(im.affine, np.indices(shape).reshape(3, -1).T)
    tree = cKDTree(xyz)
    groups = [[np.flatnonzero(labels == int(r["label_key"])) for r in table]]
    centers = [[float(r[k]) for k in ("x_mm", "y_mm", "z_mm")] for r in table]
    groups += [tree.query_ball_point(centers, rad) for rad in (5, 10)]
    assert all(all(len(v) for v in group) for group in groups)

    def projector(g):
        rr = np.concatenate([np.full(len(v), j) for j, v in enumerate(g)])
        cc = np.concatenate(g)
        return csr_matrix(
            (
                np.repeat(1 / np.array([len(v) for v in g]), [len(v) for v in g]),
                (rr, cc),
            ),
            shape=(116, len(xyz)),
        )

    if row_audit:
        groups = groups[:1]
    projectors = [projector(g) for g in groups]
    times = [[] for _ in groups]
    for j in range(0, im.shape[3], 32):
        data = np.asarray(im.dataobj[..., j : j + 32], dtype=np.float32).reshape(
            len(xyz), -1
        )
        for out, proj in zip(times, projectors):
            out.append(proj @ data)
    edge = np.triu_indices(116, 1)
    if row_audit:
        from row_match import match
        matrix = np.corrcoef(np.concatenate(times[0], axis=1))
        outcome = match(matrix,target)
        temp = dst.with_suffix(".tmp")
        temp.write_text(json.dumps(outcome,allow_nan=False))
        temp.replace(dst)
        continue
    truth = target[edge]
    result = []
    for kind, ts in zip(("volume", "sphere5mm", "sphere10mm"), times):
        v = np.corrcoef(np.concatenate(ts, axis=1))[edge]
        for scale, x in [
            ("r", v),
            ("FisherZ", np.arctanh(np.clip(v, -0.999999, 0.999999))),
        ]:
            valid = np.isfinite(x) & np.isfinite(truth)
            comparable = (
                valid.sum() > 1 and np.ptp(x[valid]) > 0 and np.ptp(truth[valid]) > 0
            )
            r = float(np.corrcoef(x[valid], truth[valid])[0, 1]) if comparable else None
            mae = float(np.mean(abs(x[valid] - truth[valid]))) if valid.any() else None
            result.append(
                dict(
                    geometry=kind,
                    scale=scale,
                    finite_edges=int(valid.sum()),
                    total_edges=len(v),
                    all_edges_valid=bool(valid.all() and comparable),
                    r=r,
                    mae=mae,
                )
            )
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(slot=i, frames=im.shape[3], metrics=result), allow_nan=False)
    )
    tmp.replace(dst)
    print("finished slot", i + 1, flush=True)
