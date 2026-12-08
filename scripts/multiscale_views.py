"""Build atlas-only crosswalks. Run from repository root with the reference directory as argument."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

COORDS = Path("configs/coordinates")
GROUPS = Path("configs/glasser_cabnp/spatial_blocks.tsv")
XYZ = ["x_mm", "y_mm", "z_mm"]
KEYS = ["fc_row", "label", "label_key", "hemisphere", "tissue", *XYZ]
CAB = (
    "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii"
)
STATUS = [
    "reliable",
    "boundary",
    "no_overlap",
    "outside_domain",
    "row_unverified",
    "author_uncertain",
]


def save(rows, path):
    frame = pd.DataFrame(rows)
    for col in [
        "candidate_id",
        "runner_up_id",
        "assigned_id",
        "nearest_id",
        "n_support",
    ]:
        if col in frame:
            frame[col] = frame[col].astype("Int64")
    frame.to_csv(path, sep="\t", index=False, float_format="%.6f", na_rep="NA")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def xyz_at(affine, ijk):
    return nib.affines.apply_affine(affine, ijk)


class Volume:
    def __init__(self, data, affine):
        self.data = data
        self.affine = affine
        self.inverse = np.linalg.inv(affine)

    @classmethod
    def load(cls, path):
        im = nib.load(path)
        a = np.asarray(im.dataobj).squeeze()
        assert a.ndim == 3 and np.array_equal(a, a.astype(np.int16))
        return cls(a.astype(np.int16), im.affine)

    def sample(self, xyz):
        ijk = np.floor(xyz_at(self.inverse, xyz) + 0.5).astype(int)
        valid = ((ijk >= 0) & (ijk < self.data.shape)).all(axis=1)
        labels = np.zeros(len(ijk), dtype=int)
        labels[valid] = self.data[tuple(ijk[valid].T)]
        return labels

    def points(self):
        ijk = np.argwhere(self.data > 0)
        return xyz_at(self.affine, ijk), self.data[tuple(ijk.T)]


def centers(xyz, ids, weights):
    """Centroids within a hemisphere. Midline/bilateral queries use both sides together."""
    by_side = {}
    for side, mask in [
        ("L", xyz[:, 0] < 0),
        ("R", xyz[:, 0] > 0),
        ("both", np.ones(len(ids), bool)),
    ]:
        labels = np.unique(ids[mask & (ids > 0)])
        means = []
        for key in labels:
            keep = mask & (ids == key)
            means.append(np.average(xyz[keep], axis=0, weights=weights[keep]))
        by_side[side] = labels, np.asarray(means)
    return by_side


def unit_centers(volume):
    xyz, labels = volume.points()
    return centers(xyz, labels, np.ones(len(xyz)))


def nearest(center_map, row):
    ids, coords = center_map.get(row.hemisphere, center_map["both"])
    if not len(ids):
        return None, np.nan
    dist = np.linalg.norm(coords - np.array([row.x_mm, row.y_mm, row.z_mm]), axis=1)
    pos = dist.argmin()
    return int(ids[pos]), dist[pos]


def get_ledgers(geom):
    tables = {}
    for path in sorted(COORDS.glob("A01_*.tsv")):
        a = pd.read_csv(path, sep="\t")
        b = pd.read_csv(COORDS / path.name.replace("A01", "A02"), sep="\t")
        pd.testing.assert_frame_equal(a[KEYS], b[KEYS])
        np.testing.assert_array_equal(
            geom[f"row_A01_{len(a)}"], geom[f"row_A02_{len(a)}"]
        )
        tables[path.stem.replace("A01", "HCP")] = a
    for name in ("AAL116", "CC200", "Glasser360", "Power264"):
        key = f"ABIDE_{name}"
        tables[key] = pd.read_csv(COORDS / f"{key}.tsv", sep="\t")
    for df in tables.values():
        np.testing.assert_array_equal(df.fc_row, np.arange(1, len(df) + 1))
        assert np.isfinite(df[XYZ]).all().all()
    return tables


def references(root, geom, tables):
    nets, controls = {}, {}
    for k in (7, 17):
        for variant, suffix, mask in [
            ("strict", "", "Tight"),
            ("liberal", "-liberal", "Loose"),
        ]:
            scale = f"Yeo{k}_{variant}"
            paths = {
                "cortex": root
                / "Human"
                / f"Yeo-{k}{suffix}_space-MNI152NLin6_res-1x1x1.nii.gz"
            }
            for tissue, name in [
                ("striatum", "Choi2012"),
                ("cerebellum", "Buckner2011"),
            ]:
                paths[tissue] = (
                    root
                    / f"{name}_{k}Networks_MNI152_FreeSurferConformed1mm_{mask}Mask.nii.gz"
                )
            for tissue, path in paths.items():
                vol = Volume.load(path)
                nets[scale, tissue] = vol
                controls[scale, tissue] = unit_centers(vol)
            if variant == "strict":
                original = Volume.load(
                    root / f"Yeo2011_{k}Networks_MNI152_FreeSurferConformed1mm.nii.gz"
                )
                xyz, labels = nets[scale, "cortex"].points()
                np.testing.assert_array_equal(original.sample(xyz), labels)

    mmp = Volume.load(root / "MMP_in_MNI_corr.nii.gz")
    blocks = pd.read_csv(GROUPS, sep="\t")
    cab = nib.load(root / CAB)
    axis = cab.header.get_axis(1)
    for a, b in [
        (axis.vertex, geom["vertex"]),
        (axis.voxel, geom["voxel_ijk"]),
        (axis.name, geom["structure"]),
        (axis.affine, geom["volume_affine"]),
    ]:
        np.testing.assert_array_equal(a, b)
    cab_ids = np.asarray(cab.dataobj)[0].astype(int)
    surface = axis.surface_mask
    deep_data = np.zeros(axis.volume_shape, np.int16)
    ijk = tuple(axis.voxel[~surface].T)
    deep_data[ijk] = cab_ids[~surface]
    cab_deep = Volume(deep_data, axis.affine)
    anatomy = np.zeros(axis.volume_shape, np.int16)
    anatomy[ijk] = geom["row_A01_379"][~surface]
    mmp_xyz, mmp_keys = mmp.points()
    hcp_rows = tables["HCP_Glasser379"]
    by_name = blocks.set_index("ROI")
    surface_rows = geom["row_A01_379"]
    hcp_targets = {}
    for scale, column in [("CAB12", "network"), ("Block96", "K96")]:
        lut = np.zeros(int(mmp_keys.max()) + 1, int)
        lut[blocks.volume_key] = blocks[column]
        assert np.all(lut[mmp_keys] > 0)
        nets[scale, "cortex"] = Volume(lut[mmp.data], mmp.affine)
        controls[scale, "abide_cortex"] = centers(
            mmp_xyz, lut[mmp_keys], np.ones(len(mmp_keys))
        )
        by_row = np.zeros(380, int)
        for r in hcp_rows.itertuples():
            if r.tissue == "cortex":
                by_row[r.fc_row] = by_name.loc[r.label, column]
        values = by_row[surface_rows]
        if scale == "CAB12":
            # CAB-NP's cortical definition is parcel-based. Audit it on shared labeled vertices.
            both = surface & (values > 0) & (cab_ids > 0)
            np.testing.assert_array_equal(values[both], cab_ids[both])
            values = cab_ids
        hcp_targets[scale] = values
        controls[scale, "hcp_cortex"] = centers(
            geom["xyz_mni_mm"][surface],
            values[surface],
            geom["support_measure"][surface],
        )
    for tissue in ["subcortex", "cerebellum", "brainstem"]:
        rows = hcp_rows.loc[hcp_rows.tissue == tissue, "fc_row"]
        mask = np.isin(anatomy, rows)
        vol = Volume(np.where(mask, cab_deep.data, 0), axis.affine)
        nets["CAB12", tissue] = vol
        controls["CAB12", tissue] = unit_centers(vol)
    return nets, controls, hcp_targets, Volume(anatomy, axis.affine)


def atlas_support(atlas, df, root, geom):
    if atlas.startswith("HCP"):
        return geom["xyz_mni_mm"], geom[f"row_A01_{len(df)}"], geom["support_measure"]
    if atlas.endswith("Power264"):
        with np.load(root / "Power264_5mm_MNI2mm.npz") as p:
            xyz = [xyz_at(p["affine"], p[f"roi_{i:03}"]) for i in df.fc_row]
        for coord, center in zip(xyz, df[XYZ].values):
            assert (np.linalg.norm(coord - center, axis=1) <= 5).all()
        return (
            np.vstack(xyz),
            np.repeat(df.fc_row.to_numpy(), list(map(len, xyz))),
            np.ones(sum(map(len, xyz))),
        )
    vol = Volume.load(root / Path(df.support_path.iloc[0]).name)
    xyz, keys = vol.points()
    np.testing.assert_array_equal(np.unique(keys), np.sort(df.label_key))
    rows = df.set_index("label_key").fc_row.loc[keys].to_numpy()
    return xyz, rows, np.ones(len(xyz))


def yeo_domain(row, anatomy):
    if row.tissue in ("cortex", "cerebellum"):
        return row.tissue
    if row.tissue != "subcortex":
        return None
    if row.label.startswith(
        (
            "CAU",
            "PUT",
            "NAc",
            "NAC",
            "vCa",
            "dCa",
            "vmPu",
            "dlPu",
            "ACCUMBENS",
            "Caudate",
            "Putamen",
        )
    ):
        return "striatum"
    if row.label.startswith(("Power264_", "CC200_")):
        # For unnamed deep ROIs require independent majority striatal tissue in full ROI.
        if np.isin(anatomy, [363, 364, 369, 373, 374, 378]).mean() > 0.5:
            return "striatum"
    return None


def vote(labels, weights):
    counts = np.bincount(labels, weights=weights)
    valid = counts[1:].sum()
    if valid == 0:
        return {}, "no_overlap"
    ordered = np.argsort(-counts[1:], kind="stable") + 1
    top = ordered[0]
    second = ordered[1] if len(ordered) > 1 else 0
    other = counts[second] if second else 0
    coverage, purity = valid / weights.sum(), counts[top] / valid
    details = dict(
        candidate_id=top,
        runner_up_id=second if other else None,
        coverage=coverage,
        purity=purity,
        runner_up_share=other / valid,
    )
    return details, "reliable" if coverage >= 0.5 and purity >= 0.7 else "boundary"


def map_atlas(atlas, df, root, geom, refs, power):
    nets, controls, hcp_targets, anatomy = refs
    xyz, row_ids, weights = atlas_support(atlas, df, root, geom)
    hcp = atlas.startswith("HCP")
    # Segment once. Sorted indices retain native CIFTI or volume point order within each ROI.
    order = np.argsort(row_ids, kind="stable")
    starts = np.searchsorted(row_ids[order], np.arange(1, len(df) + 2))
    result = []
    for row in df.itertuples():
        ix = order[starts[row.fc_row - 1] : starts[row.fc_row]]
        coords, w = xyz[ix], weights[ix]
        assert len(ix) == row.vertices + row.voxels
        domain = yeo_domain(row, anatomy.sample(coords))
        flags = atlas.endswith("Power264") and row.fc_row in (5, 10)
        for scale in [
            "Yeo7_strict",
            "Yeo7_liberal",
            "Yeo17_strict",
            "Yeo17_liberal",
            "CAB12",
            "Block96",
        ]:
            tissue = domain if scale.startswith("Yeo") else row.tissue
            record = dict(
                fc_row=row.fc_row,
                label=row.label,
                tissue=row.tissue,
                hemisphere=row.hemisphere,
                scale=scale,
                reference_domain=tissue or "none",
                n_support=len(ix),
                coverage=0.0,
                purity=None,
                candidate_id=None,
                runner_up_id=None,
                runner_up_share=None,
                assigned_id=None,
                nearest_id=None,
                nearest_mm=None,
                row_verified=not flags,
            )
            status = "outside_domain"
            if (scale, tissue) in nets:
                key = tissue
                if tissue == "cortex" and scale in hcp_targets:
                    key = ("hcp_" if hcp else "abide_") + tissue
                if hcp and scale in hcp_targets:
                    labels = hcp_targets[scale][ix]
                else:
                    labels = nets[scale, tissue].sample(coords)
                details, status = vote(labels, w)
                record.update(details)
                record["nearest_id"], record["nearest_mm"] = nearest(
                    controls[scale, key], row
                )
            record["spatial_status"] = status
            if status == "reliable" and not flags:
                record["assigned_id"] = record["candidate_id"]
            record["status"] = "row_unverified" if flags else status
            result.append(record)
        if atlas.endswith("Power264"):
            p = power.loc[row.fc_row]
            author_id = int(p.iloc[31])
            status = "author_uncertain" if author_id == -1 else "reliable"
            result.append(
                dict(
                    fc_row=row.fc_row,
                    label=row.label,
                    tissue=row.tissue,
                    hemisphere=row.hemisphere,
                    scale="Power2011",
                    reference_domain="author",
                    candidate_id=author_id,
                    system=p.iloc[36],
                    row_verified=not flags,
                    spatial_status=status,
                    status="row_unverified" if flags else status,
                    assigned_id=author_id
                    if status == "reliable" and not flags
                    else None,
                )
            )
    return pd.DataFrame(result)


def cross_atlas(tables, out):
    links, summaries, inverse = [], [], []
    for source, src in tables.items():
        for target, dst in tables.items():
            if source == target:
                continue
            d = cdist(src[XYZ], dst[XYZ])
            choice = np.argsort(d, axis=1, kind="stable")[:, :2]
            j, alt = choice.T
            a = np.arange(len(src))
            d1, d2 = d[a, j], d[a, alt]
            counts = np.bincount(j, minlength=len(dst))
            s = src.hemisphere.to_numpy()
            t = dst.hemisphere.to_numpy()[j]
            tissue = src.tissue.to_numpy()
            compatible = (tissue == dst.tissue.to_numpy()[j]) & (tissue != "unresolved")
            opposite = ((s == "L") & (t == "R")) | ((s == "R") & (t == "L"))
            uncertain = (source.endswith("Power264") & np.isin(a + 1, [5, 10])) | (
                target.endswith("Power264") & np.isin(j + 1, [5, 10])
            )
            reliable = (d1 <= 10) & (d2 - d1 >= 2) & compatible & ~opposite & ~uncertain
            mutual = d.argmin(axis=0)[j] == a
            for i in a:
                links.append(
                    dict(
                        source=source,
                        target=target,
                        source_row=i + 1,
                        target_row=j[i] + 1,
                        mm=d1[i],
                        second_row=alt[i] + 1,
                        second_mm=d2[i],
                        margin_mm=d2[i] - d1[i],
                        target_fan_in=counts[j[i]],
                        reciprocal=mutual[i],
                        tissue_match=compatible[i],
                        opposite_side=opposite[i],
                        power_row_unverified=uncertain[i],
                        geometric_reliable=reliable[i],
                    )
                )
            for i in range(len(dst)):
                members = np.flatnonzero(j == i) + 1
                inverse.append(
                    dict(
                        source=source,
                        target=target,
                        target_row=i + 1,
                        n=len(members),
                        source_rows=",".join(map(str, members)) or None,
                    )
                )
            quant = dict(
                zip(
                    ["min_mm", "p25_mm", "median_mm", "p75_mm", "p95_mm", "max_mm"],
                    np.quantile(d1, [0, 0.25, 0.5, 0.75, 0.95, 1]),
                )
            )
            summaries.append(
                dict(
                    source=source,
                    target=target,
                    source_n=len(src),
                    target_n=len(dst),
                    reliable=reliable.sum(),
                    boundary_or_flagged=(~reliable).sum(),
                    tied=np.isclose(d1, d2, rtol=0, atol=1e-9).sum(),
                    reciprocal=mutual.sum(),
                    unused=(counts == 0).sum(),
                    single=(counts == 1).sum(),
                    multiple=(counts > 1).sum(),
                    max_fan_in=counts.max(),
                    **quant,
                )
            )
    save(links, out / "nearest_rows.tsv")
    save(inverse, out / "inverse_rows.tsv")
    save(summaries, out / "pair_summary.tsv")


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    receipt = Path("reports/multiscale_views/reference_sha256.txt")
    for line in receipt.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        if sha(root / filename) != expected:
            raise ValueError(f"Reference file checksum mismatch: {filename}")
    with np.load(root / "geometry.npz", allow_pickle=False) as pack:
        keys = [
            "vertex",
            "structure",
            "voxel_ijk",
            "volume_affine",
            "xyz_mni_mm",
            "support_measure",
        ]
        geom = {k: pack[k] for k in pack if k in keys or k.startswith("row_")}
    tables = get_ledgers(geom)
    refs = references(root, geom, tables)
    power = pd.read_excel(root / "Neuron_consensus_264.xlsx").iloc[1:265].copy()
    power.index = power.iloc[:, 0].astype(int)
    np.testing.assert_array_equal(power.index, tables["ABIDE_Power264"].fc_row)
    assert (
        np.max(
            np.abs(
                power.iloc[:, 6:9].to_numpy(float)
                - tables["ABIDE_Power264"][XYZ].values
            )
        )
        <= 0.5
    )
    summaries = []
    sensitivity = []
    for name, df in tables.items():
        mapped = map_atlas(name, df, root, geom, refs, power)
        mapped.insert(
            2, "label_key", mapped.fc_row.map(df.set_index("fc_row").label_key)
        )
        save(mapped, out / f"{name}.tsv")
        for k in (7, 17):
            strict = mapped[mapped.scale == f"Yeo{k}_strict"].set_index("fc_row")
            liberal = mapped[mapped.scale == f"Yeo{k}_liberal"].set_index("fc_row")
            fixed, broad = strict.assigned_id.notna(), liberal.assigned_id.notna()
            both = fixed & broad
            sensitivity.append(
                dict(
                    atlas=name,
                    networks=k,
                    n=len(df),
                    both_reliable=both.sum(),
                    same_id_among_both=(
                        both & (strict.assigned_id == liberal.assigned_id)
                    ).sum(),
                    strict_only=(fixed & ~broad).sum(),
                    liberal_only=(broad & ~fixed).sum(),
                    neither=(~fixed & ~broad).sum(),
                )
            )
        for scale, part in mapped.groupby("scale", sort=False):
            assert len(part) == part.fc_row.nunique() == len(df)
            counts = part.status.value_counts()
            reliable = part.status == "reliable"
            assert (reliable == part.assigned_id.notna()).all()
            paired = part.nearest_id.notna() & part.candidate_id.notna()
            summaries.append(
                dict(
                    atlas=name,
                    scale=scale,
                    n=len(part),
                    **{k: counts.get(k, 0) for k in STATUS},
                    centroid_comparable=paired.sum(),
                    centroid_agrees=(
                        paired & (part.nearest_id == part.candidate_id)
                    ).sum(),
                )
            )
    save(summaries, out / "coverage.tsv")
    save(sensitivity, out / "mask_sensitivity.tsv")
    cross_atlas(tables, out)
    with ZipFile(root / "Human.zip") as archive:
        manifest = [
            dict(
                member="Human.zip",
                bytes=(root / "Human.zip").stat().st_size,
                sha256=sha(root / "Human.zip"),
            )
        ]
        for info in sorted(archive.infolist(), key=lambda x: x.filename):
            if not info.is_dir():
                manifest.append(
                    dict(
                        member=info.filename,
                        bytes=info.file_size,
                        sha256=hashlib.sha256(archive.read(info)).hexdigest(),
                    )
                )
    save(manifest, out / "human_manifest.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/multiscale_views"))
    args = parser.parse_args()
    main(args.reference_dir, args.out)
