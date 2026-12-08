"""Seal whole institutions using published intake counts; check AAL semantics only on development images."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.sparse import csr_matrix


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def correlation(a,b):
    a=a-a.mean(axis=1,keepdims=True)
    b=b-b.mean(axis=1,keepdims=True)
    return (a @ b.T)/(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1))


def compare(atlas,ids,img,ts):
    res=resample_from_to(atlas,(img.shape[:3],img.affine),order=0)
    vox=np.rint(np.asanyarray(res.dataobj)).astype(int).ravel()
    keep=np.flatnonzero(np.isin(vox,ids))
    code=np.searchsorted(ids,vox[keep])
    weights=1/np.bincount(code,minlength=len(ids))[code]
    avg=csr_matrix((weights,(code,keep)),shape=(len(ids),len(vox)))
    volume=img.get_fdata(dtype=np.float32,caching="unchanged")
    signals=avg @ volume.reshape(-1,img.shape[-1])
    assert signals.shape==ts.shape
    r=correlation(ts,signals)
    return {"diagonal_r_min":float(r.diagonal().min()),"diagonal_r_median":float(np.median(r.diagonal())),
            "rows_r_gt_0999":int((r.diagonal()>0.999).sum()),"own_row_is_best":int((r.argmax(1)==np.arange(len(ids))).sum())}


run,work,root=map(Path,sys.argv[1:])
cfg=json.loads((run/"downstream_hcp.json").read_text())
site_file=work/"task1_preflight_20261111/aggregate/abide_sites.tsv"
with site_file.open() as f:
    sites=list(csv.DictReader(f,delimiter="\t"))
groups={r["source_site"]:r["institution_group"] for r in sites}
counts=Counter()
for r in sites:
    counts[r["institution_group"]]+=int(r["full_AAL116_ASD"])+int(r["full_AAL116_control"])
rank=sorted(counts,key=lambda g:hashlib.sha256(f"{cfg['split_seed']}|{g}".encode()).hexdigest())
sealed=[]
for g in rank:
    sealed.append(g)
    if sum(counts[x] for x in sealed)>=0.25*sum(counts.values()):
        break
dev=sorted(set(counts)-set(sealed))
with (root/"meta/Phenotypic_V1_0b_preprocessed1.csv").open(encoding="utf-8-sig") as f:
    phen={r["FILE_ID"]:r for r in csv.DictReader(f) if r["SITE_ID"] in groups}
paths=sorted((root/"fmri/processed_aal116").glob("*_aal116.npy"))
pool=defaultdict(list)
for p in paths:
    key=p.name.removesuffix("_aal116.npy")
    pool[groups[phen[key]["SITE_ID"]]].append(key)
private={g:sorted(pool[g]) for g in rank}
split={"seed":cfg["split_seed"],"sealed":sealed,"development":dev,"counts_complete":dict(counts),
       "sealed_complete":sum(counts[g] for g in sealed),"development_complete":sum(counts[g] for g in dev),
       "all_823_partition_sha256":fingerprint({"sealed":sealed,"roster":private})}
assert len(set(k for ks in private.values() for k in ks))==823 and sum(counts.values())==698
frozen=run/"abide_holdout.private.json"
payload=json.dumps({"rules":split,"roster":private},sort_keys=True)
if frozen.exists():
    assert frozen.read_text()==payload
else:
    frozen.write_text(payload)
atlasdir=run/"atlas-reference/aal/atlas"
xml=ElementTree.parse(atlasdir/"AAL.xml")
lookup={int(lbl.findtext("index")):lbl.findtext("name") for lbl in xml.iter("label")}
ids=np.array(sorted(lookup))
assert len(ids)==116
atlas=nib.load(atlasdir/"AAL.nii")
human=nib.load(work/"atlas_registry_20261110/provided_reference/Human/AAL_space-MNI152NLin6_res-2x2x2.nii.gz")
pcp_path=work.resolve().parent/"experiments/cpac966_coordinate_pe_20261022/atlas/aal_roi_atlas.nii.gz"
pcp=nib.load(pcp_path)
pcp_ids=np.unique(np.asanyarray(pcp.dataobj))
pcp_ids=pcp_ids[pcp_ids>0]
assert np.array_equal(pcp_ids,ids)
results=[]
for g in dev:
    for key in pool[g]:
        src=root/"raw/cpac/filt_global/func_preproc"/(key+"_func_preproc.nii.gz")
        fc=np.load(root/"fmri/processed_aal116"/(key+"_aal116.npy"))
        if not (src.exists() and np.isfinite(fc).all()):
            continue
        ts=np.load(root/"fmri/processed_aal116"/(key+"_TS.npy"))
        img=nib.load(src)
        if img.shape[-1]!=ts.shape[1]:
            continue
        item={"institution":g,"timepoints":ts.shape[1],"FC_vs_TS_max_offdiag_error":float(np.max(np.abs((np.corrcoef(ts)-fc)[np.triu_indices(116,1)])))}
        for label,ref,labels in (("SPM12",atlas,ids),("Human",human,np.arange(1,117)),("PCP",pcp,pcp_ids)):
            item[label]=compare(ref,labels,img,ts)
        results.append(item)
        print(g,item,flush=True)
        break
report={"split":split,"examples_one_per_available_development_institution":results,
        "PCP_map_sha256":hashlib.sha256(pcp_path.read_bytes()).hexdigest(),
        "SPM12_map_sha256":hashlib.sha256((atlasdir/"AAL.nii").read_bytes()).hexdigest(),
        "SPM12_lut_sha256":hashlib.sha256((atlasdir/"AAL.xml").read_bytes()).hexdigest()}

worst_error=0.0
n_complete=0
upper=np.triu_indices(116,1)
for g in dev:
    for key in pool[g]:
        fc=np.load(root/"fmri/processed_aal116"/(key+"_aal116.npy"))
        if np.isfinite(fc).all():
            ts=np.load(root/"fmri/processed_aal116"/(key+"_TS.npy"))
            reconstructed=np.corrcoef(ts)
            assert reconstructed.shape==fc.shape==(116,116) and np.isfinite(reconstructed).all()
            worst_error=max(worst_error,float(np.max(np.abs(reconstructed[upper]-fc[upper]))))
            n_complete+=1
assert n_complete==split["development_complete"]
report["all_development_numeric_check"]={"complete_people_checked":n_complete,
    "worst_off_diagonal_absolute_difference":worst_error,"sealed_FC_reads":0}

(run/"abide_anchor_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
