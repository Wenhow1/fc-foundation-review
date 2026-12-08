"""A signed, additive v2.1 dataset. Original FCs are read from the immutable v2 parent."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from corpus_v2_reader import load_view
from v2_pretrain_preflight import BASE, H, V, ensure, mask, read, root, sha
from v2_production_baselines import masks
from v2_production_worker import load

ATLAS = "AAL116sphere"
CELL = "ADNI2/" + ATLAS


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def views(row, directory, seen):
    yield from load(row, seen)
    if "additional" in row:
        p = directory / row["additional"]
        if p not in seen:
            assert sha(p) == row["additional_sha256"]
            seen.add(p)
        with np.load(p, allow_pickle=False) as z:
            yield ATLAS, torch.from_numpy(z["fc"]), torch.from_numpy(z["xyz"])


def build(out, coords, holdouts, extra):
    out.mkdir(parents=True, exist_ok=False)
    (out/"add").mkdir()
    rows = ensure()
    source = dict(read(extra/"index.private.json"))
    assert len(source) == 227
    original_masks = masks()
    original_refs = read(Path("private/v2_baselines.private.json"))
    baselines = read(Path("baselines.json"))
    assert len(original_masks) == len(original_refs) == 661 and len(baselines) == 25
    exclusions = {}
    for ds, filename in [("ABIDE-I","abide_ii_210.tsv"),("ADHD-200","adhd_200_216.tsv")]:
        with (holdouts/filename).open() as f:
            exclusions[ds] = {str(int(x["participant_id"])) for x in csv.DictReader(f, delimiter="\t")}
    split = read(BASE/"stage1_scale_20261111/run/split.private.json")
    banned = {tuple(x) for x in split["test"] + split["validation"]}
    assert len(banned)==145 and len(exclusions["ABIDE-I"])==210 and len(exclusions["ADHD-200"])==216
    idx = []
    new_masks = {}
    vectors = {"train":[], "validation":[]}
    xy_ref = np.loadtxt(extra/"AAL116VoxMNI.txt")
    hashes = {s:hashlib.sha256() for s in ["original","combined","new","old_views"]}
    table = coords/"ADHD_AAL116sphere.tsv"
    with table.open() as f:
        assert {r["source_sha256"] for r in csv.DictReader(f,delimiter="\t")} == {sha(extra/"AAL116VoxMNI.txt")}
    adni_tree = hashlib.sha256()
    for name in sorted(source.values()):
        adni_tree.update((sha(extra/name)+"  "+name+"\n").encode())
    assert adni_tree.hexdigest()=="b60593c3489da26d9bba5a6fcd42b0edbf100f810e0fc4e53a20106441693506"
    for i,r in enumerate(rows):
        ds,pid = r["dataset"],r["id"]
        if ds in exclusions: assert str(int(pid)) not in exclusions[ds]
        if ds.startswith("HCP-"): assert ({"HCP-YA":"A01","HCP-Aging":"A02"}[ds],pid) not in banned
        assert sha(root/r["cache"])==r["sha256"]
        hashes["old_views"].update((r["cache"]+" "+r["sha256"]+"\n").encode())
        entry = dict(r)
        if r["split"]=="validation":
            for a in r["atlases"]:
                m = original_masks[ds,pid,a].tobytes()
                hashes["original"].update(m); hashes["combined"].update(m)
        if ds=="ADNI2":
            assert ATLAS not in r["atlases"]
            p = extra/source.pop(pid)
            fc,xyz,valid=load_view(dict(dataset=ds, atlas=ATLAS, path=str(p), locator="", source="approved",format="Pearson r", coordinate_table=table.name),coords)
            assert valid.all() and fc.shape==(116,116)
            np.testing.assert_allclose(xyz*100,xy_ref,atol=1e-5,rtol=0)
            path=Path("add")/f"{i:05}.npz"
            np.savez(out/path,fc=fc,xyz=xyz)
            entry.update(additional=str(path),additional_sha256=sha(out/path))
            vectors[r["split"]].append((pid, fc[np.triu_indices(116,1)]))
            if r["split"]=="validation":
                m=mask(r,ATLAS,torch.from_numpy(fc),0,True).numpy()
                new_masks[pid]=m
                for h in ["combined","new"]: hashes[h].update(m.tobytes())
        idx.append(entry)
    assert not source and len(new_masks)==11
    assert hashes["original"].hexdigest()==read(Path("cpu_receipt.json"))["v2_mask_sha256"]
    dump(out/"index.private.json",idx)
    np.savez(out/"new_masks.private.npz",**new_masks)
    x=np.stack([v for _,v in vectors["train"]]).astype(float)
    assert x.shape==(216,6670)
    mu=x.mean(0);x-=mu
    ev,u=eigh(x@x.T,subset_by_index=[len(x)-64,len(x)-1])
    assert ev[0]>np.finfo(float).eps*len(x)*ev[-1]
    basis=(x.T@u)/np.sqrt(ev)
    np.testing.assert_allclose(basis.T@basis,np.eye(64),atol=1e-7)
    new_refs={}
    for pid,v in vectors["validation"]:
        hidden=new_masks[pid][np.triu_indices(116,1)]
        d=basis[~hidden]
        coef=np.linalg.solve(d.T@d,d.T@(v[~hidden]-mu[~hidden]))
        new_refs["|".join(["ADNI2",pid,ATLAS])]=[float(np.mean((v[hidden]-mu[hidden])**2)),float(np.mean((v[hidden]-mu[hidden]-basis[hidden]@coef)**2))]
    dump(out/"new_baselines.private.json",new_refs)
    den,pca=np.mean(list(new_refs.values()),axis=0)
    baselines[CELL]=dict(train=216,validation=11,mean_MSE=den,PCA_E=100*(1-pca/den))
    dump(out/"baselines.json",baselines)
    receipt=dict(parent_commit="673aac7",admission_commit="7bb7a64",parent_index=H,parent_views=V,
                 rows=4330,train_people=4113,val_people=217,train_views=12789,val_views=672,
                 original_views=13234,total_views=13461,added_train=216,added_validation=11,
                 original_mask_count=661,zero_holdout_intersections=True,original_split_unchanged=True,
                 parent_identity_checks=4330,mask_hashes={k:h.hexdigest() for k,h in hashes.items()},
                 files={p.name:sha(p) for p in [out/"index.private.json",out/"new_masks.private.npz",out/"new_baselines.private.json",out/"baselines.json"]},
                 parent_validation_denominators=sha(Path("private/v2_baselines.private.json")),
                 parent_mask_file=sha(Path("private/validation_masks.bin")),
                 parent_mask_index=sha(Path("private/validation_masks_index.json")),
                 source_coordinates=sha(table),source_fc_collection=adni_tree.hexdigest())
    assert sum(len(r["atlases"])+int("additional" in r) for r in idx if r["split"]=="train")==receipt["train_views"]
    assert all({k:r[k] for k in old}==old for r,old in zip(idx,rows))
    dump(out/"receipt.json",receipt)
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/"SHA256SUMS.private").write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))

if __name__=="__main__":
    import sys
    build(*[Path(s).resolve() for s in sys.argv[1:]])
