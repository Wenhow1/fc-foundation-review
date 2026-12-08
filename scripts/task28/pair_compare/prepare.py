"""Prepare read-only references to matched, non-held-out scans on the school server."""
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import nibabel as nib
import numpy as np

TASK=Path('/data2/project-user/neurostorm_2d/fc_foundation/task28_expansion')
ROOT=TASK.parent/'abide2_paired_prep_v1'
SHARED=Path('/data/data_repo/FC_dataset/ABIDE2')
ATLASES={'AAL116':116,'CC200':200}

def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def write(path,value):
    data=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=data:raise RuntimeError('immutable pilot file changed: '+path.name)
        return
    tmp=path.with_suffix('.incoming')
    tmp.write_text(data);tmp.replace(path)
def main():
    os.umask(0o077);ROOT.mkdir(exist_ok=True);roster=[];metrics={a:[] for a in ATLASES}
    deny=TASK/'code/abide_ii_210.tsv'
    assert sha(deny)=='c03abd2492d9bf687a4c2aed33d237a91fa16a2875534b9bf97b0df4e0f5103f'
    sealed={int(x['participant_id'].removeprefix('sub-')) for x in csv.DictReader(deny.open(),delimiter='\t')}
    assert len(sealed)==210
    eligible=[r for r in read(TASK/'private/pilot.json') if r['dataset']=='ABIDE-II']
    assert len(eligible)==5 and len({r['site'] for r in eligible})==5
    for r in eligible:
        person,site=r['person'],r['site'];assert int(person.removeprefix('sub-')) not in sealed
        assert site in ('EMC_1','IU_1','KKI_1','NYU_1','ONRC_2')
        bold,t1,js=[Path(r[k]).resolve(strict=True) for k in ('bold','t1','json')]
        sr=next(p for tree in ('RawData','bides') if (p:=SHARED/tree/('ABIDEII-'+site)/person) in bold.parents)
        assert sr in t1.parents and sr.parent in js.parents and bold.parent.parent==t1.parent.parent
        folder=TASK/'private/ABIDE-II'/person;ev=read(folder/'evidence.json');tr=float(read(js)['RepetitionTime'])
        n=nib.load(str(bold)).shape[-1];assert len(nib.load(str(t1)).shape)==3
        src=dict(bold=str(bold),t1=str(t1),sidecar=str(js),bold_sha256=sha(bold),t1_sha256=sha(t1),json_sha256=sha(js))
        products={}
        for a,size in ATLASES.items():
            f=folder/(a+'.fc.npy');ts=folder/(a+'.timeseries.npy')
            assert sha(f)==ev[a]['fc_sha256'] and sha(ts)==ev[a]['ts_sha256']
            assert int(ev[a]['frames'])==n and tr==ev[a]['tr_seconds']
            y=np.load(ts,allow_pickle=False);fc=np.load(f,allow_pickle=False)
            assert y.shape==(size,n) and fc.shape==(size,size) and np.isfinite(y).all() and np.isfinite(fc).all()
            ij=np.triu_indices(size,1);reb=np.corrcoef(y)
            err=float(abs(reb[ij]-fc[ij]).max());assert err<1e-6
            metrics[a].append(dict(max_edge_error=err,offdiag_mean=float(fc[ij].mean())))
            products[a]=dict(fc=str(f),fc_sha256=sha(f),ledger_sha256=ev[a]['ledger_sha256'],template_sha256=ev[a]['volume_sha256'])
        roster.append(dict(person=person,site=site,source=src,frames=n,tr=tr,reference=products))
    private=ROOT/'pairs.private.json';write(private,roster)
    summary=dict(state='C-PAC reference verified; awaiting matched fMRIPrep evidence',people=len(roster),sites=sorted(r['site'] for r in roster),sealed_overlap=0,
                 frames_range=[min(r['frames'] for r in roster),max(r['frames'] for r in roster)],
                 paired_manifest_sha256=sha(private),
                 cpac={a:dict(people=len(v),largest_replay_edge_error=max(z['max_edge_error'] for z in v)) for a,v in metrics.items()})
    write(ROOT/'baseline.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
