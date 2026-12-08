"""Build a private FC-only export on the school server. No discovery-based copying."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from abide_stage_probes import source_matrix
from audit_abide_raw_pair import cohort
from fcfoundation.training import data_digest
from gps_baseline_v1 import CONTEXT, dev_data, make_mask
from v2_pretrain_preflight import ensure, root

REV = Path("coordinate_v2_task17/revision-6ibr87eg")
T18 = Path("task18_preflight_673aac7")
T10 = Path("gps_stability_20261118")
V1 = Path("gps_baseline_v1_gpu_20261117")
PRIOR = Path("abide_fusion_people5_20261111")
ARCH = Path("abide_raw_glasser_power_436_20261112")
AT = {"AAL116":116, "CC200":200, "Glasser360":360, "Power264":264}

def read(p):
    return json.loads(p.read_text())

def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def dump(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data, allow_nan=False)+"\n")

def copy(src, dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)

def prepare(base, out, holdout_dir):
    data = out/"data"
    rows = ensure()
    cache = dev_data()
    hcp_split = read(base/"stage1_scale_20261111/run/split.private.json")
    deny_hcp = {tuple(x) for x in hcp_split["test"]}
    deny = {}
    for ds, name in [("ABIDE-I","abide_ii_210.tsv"),("ADHD-200","adhd_200_216.tsv")]:
        with (holdout_dir/name).open() as fp:
            deny[ds]={str(int(r["participant_id"])) for r in csv.DictReader(fp,delimiter="\t")}
    assert (len(deny_hcp),len(deny["ABIDE-I"]),len(deny["ADHD-200"])) == (73,210,216)
    for row in rows:
        ds, pid=row["dataset"],row["id"]
        if ds in deny: assert str(int(pid)) not in deny[ds]
        if ds in ("HCP-YA","HCP-Aging"): assert (("A01" if ds=="HCP-YA" else "A02"),pid) not in deny_hcp
        src=(root/row["cache"]).resolve()
        assert src.is_relative_to(root/"people") and digest(src)==row["sha256"]
        copy(src,data/REV/row["cache"])
    for name in ("index.private.json","views.private.tsv","counts.tsv","verification.json","independent_check.json","sphere_smoke.json","txt_verification.tsv"):
        copy(root/name,data/REV/name)
    for src in (root/"txt").glob("*.txt"):
        copy(src,data/REV/"txt"/src.name)
    # Clone individual tensor storage so serializing a slice cannot include its parent bank.
    subset={"split_sha256":cache["split_sha256"]}
    packed=[]
    for key, h in [("validation","validation_data_sha256"),("second","validation_rest2_sha256")]:
        subset[key]=[dict(subject_key=p["subject_key"],views=[
            dict(atlas_id=v["atlas_id"],fc=v["fc"].clone().contiguous()) for v in p["views"]
        ]) for p in cache[key]]
        assert len(subset[key])==72 and data_digest(subset[key])==CONTEXT[h]
        assert {tuple(x["subject_key"]) for x in subset[key]}==set(map(tuple,hcp_split["validation"]))
        assert not any(tuple(p["subject_key"]) in deny_hcp for p in subset[key])
    mh=hashlib.sha256()
    for p in subset["validation"]:
        for v in p["views"]:
            mask=make_mask(p,v,"validation",0).numpy();mh.update(mask.tobytes())
            packed.append(np.packbits(mask.ravel(),bitorder="little"))
    assert mh.hexdigest()==CONTEXT["validation_mask_sha256"]
    hp=data/"stage4_ofat_20261111";hp.mkdir(parents=True,exist_ok=True)
    torch.save(subset,hp/"fc.private.pt")
    (hp/"hcp72_masks.bin").write_bytes(b"".join(b.tobytes() for b in packed))
    for name in ("validation_masks.bin","validation_masks_index.json","v2_baselines.private.json"):
        copy(base/T18/"private"/name,data/T18/"private"/name)
    for rel in [T18/"cpu_receipt.json",T18/"pinned/verification.json",T18/"docs/v2_pretrain_plan.md",T18/"baselines.json",
                T18/"published.json",Path("gps_capacity_sweep_20261117/results.json"),V1/"hcp_result.json",
                V1/"hcp_errors.private.npy",V1/"aggregate/hcp.json",V1/"aggregate/verification.json",
                Path("coordinate_b_20261117/freeze.json"),PRIOR/"freeze.json",ARCH/"protocol.json",ARCH/"result.json"]:
        copy(base/rel, data/rel)
    for s in (11,12,13):
        for task,sub in [(T10,f"jobs/S2_{s}"),(T18,f"runs/s{s}")]:
            names=["epoch_005.pt","epoch_010.pt","epoch_015.pt","epoch_020.pt","last.pt"]
            if task==T18:names+=["best.pt","update_16680.pt","update_33360.pt"]
            for name in names:copy(base/task/sub/name,out/"ckpt"/task/sub/name)
            for name in (["epochs.json","e10.private.npy","e20.private.npy","config.json"] if task==T10 else ["epochs.json"]):
                copy(base/task/sub/name,data/task/sub/name)
    people,roster,_=cohort(base/ARCH)
    ids=[r["id"] for r in people];assert len(set(ids))==436
    assert not {str(int(x)) for x in ids}&deny["ABIDE-I"]
    dump(data/PRIOR/"folds.private.json",people)
    rel=Path("abide_person_inventory_20261111/usable_views.private.csv")
    with (base/rel).open(encoding="utf-8-sig") as fp:
        source={(r['SUB_ID'],r['atlas']):r for r in csv.DictReader(fp)}
    original=read(base/PRIOR/"freeze.json")
    assert digest(base/rel)==original["view_index"]
    entries=[]
    for atlas,n in AT.items():
        run=base/PRIOR/"stage_probe_436"/(atlas+".features.private.npz")
        bank={}; mats=[]
        with np.load(run,allow_pickle=False) as z:
            raw=z["raw"];assert str(z["roster_hash"])==roster
        target=data/PRIOR/"stage_probe_436";target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/run.name,raw=raw,roster_hash=roster)
        # Store the original CC200 z upper triangle to retain source_matrix's exact tanh path.
        path=Path("probe436")/(atlas+".npy")
        upper=np.triu_indices(n,1)
        for i,pid in enumerate(ids):
            row=source[pid,atlas]
            fc=source_matrix(row,n,bank)
            np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)),raw[i])
            mats.append(np.array(bank[row["path"]][int(row["row"])],copy=True) if atlas=="CC200" else fc.copy())
            entries.append(dict(SUB_ID=pid,atlas=atlas,path=str(path),row=i,format=row["format"]))
        (data/path).parent.mkdir(parents=True,exist_ok=True)
        np.save(data/path,np.stack(mats))
    (data/rel).parent.mkdir(parents=True,exist_ok=True)
    with (data/rel).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
    dump(data/PRIOR/"subset_receipt.json",dict(roster_sha256=roster,
         split_sha256=[original["split_sha256"],digest(data/PRIOR/"folds.private.json")],
         view_index=[original["view_index"],digest(data/rel)]))
    # Only the 227 admitted matrices from the signed person list.
    subjects={r["id"] for r in rows if r["dataset"]=="ADNI2"}
    with (base/"corpus_geometry_audit_20261117/corpus/views.private.tsv").open() as f:
        adni=[r for r in csv.DictReader(f,delimiter="\t") if r['dataset']=='ADNI2' and r['atlas']=='AAL116' and r['person_id'] in subjects]
    assert len(subjects)==len(adni)==len({r['person_id'] for r in adni})==227
    folder=data/"next/ADNI2_AAL116sphere"
    binding=[]
    for r in adni:
        src=Path(r['path']);assert src.parent==Path('/data/data_repo/FC_dataset/ADNI2/fmri/AAL-2.5mm/processed_corr_mat')
        copy(src,folder/src.name);binding.append([r["person_id"],src.name])
    dump(folder/"index.private.json",binding)
    copy(Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw/AAL116VoxMNI.txt'),folder/"AAL116VoxMNI.txt")
    files=sorted(p for parent in [data,out/"ckpt"] for p in parent.rglob('*') if p.is_file())
    assert not any(p.is_symlink() or p.suffix in ('.nii','.gz','.1D') for p in files)
    manifest=out/"SHA256SUMS.private"
    manifest.write_text(''.join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files))
    return dict(people=len(rows),views=sum(len(r['atlases']) for r in rows),files=len(files),
                bytes=sum(p.stat().st_size for p in files),sha256_manifest=digest(manifest),hcp72_masks_sha256=mh.hexdigest())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument("output",type=Path);parser.add_argument("holdouts",type=Path)
    args=parser.parse_args();print(json.dumps(prepare(Path("..").resolve(),args.output.resolve(),args.holdouts.resolve())),flush=True)
