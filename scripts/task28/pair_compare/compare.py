"""School-only scoring of two documented FC pipelines for the frozen same-run panel."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from prepare import ATLASES, ROOT, sha, read


def score_pair(a,b):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1]:
        raise ValueError('FC shape differs')
    ij=np.triu_indices(len(a),1)
    x,y=a[ij].astype('float64'),b[ij].astype('float64')
    for fc in (a,b):
        if not np.isfinite(fc).all() or not np.allclose(fc,fc.T,atol=1e-6) or abs(fc[ij]).max()>1.00001:
            raise ValueError('invalid raw Pearson FC')
    if min(x.std(),y.std())<=0:raise ValueError('constant FC')
    return [float(np.corrcoef(x,y)[0,1]),float(np.mean(abs(y-x))),float(np.sqrt(np.mean((y-x)**2))),float(np.mean(y-x))]


def run(receipt):
    os.umask(0o077)
    frozen=ROOT/'pairs.private.json'
    assert sha(frozen)==read(ROOT/'baseline.json')['paired_manifest_sha256']
    panel=read(frozen)
    bundle=read(receipt)
    rows=bundle['people'];assert len(rows)==len(panel)
    if not all(bundle.get(k) for k in ('fmriprep_version','output_space','denoising_specification','postprocessing_script_sha256')):
        raise ValueError('incomplete processing provenance')
    index={v['person']:v for v in rows};assert set(index)=={v['person'] for v in panel}
    stats={a:[] for a in ATLASES}
    for r in panel:
        v=index[r['person']]
        assert v['bold_sha256']==r['source']['bold_sha256'] and v['t1_sha256']==r['source']['t1_sha256']
        assert v['frames']==r['frames'] and v['tr']==r['tr']
        for atlas in ATLASES:
            ref=r['reference'][atlas];rep=v['fc'][atlas]
            for k in ('template_sha256','ledger_sha256'):assert ref[k]==rep[k]
            original=Path(ref['fc']);other=Path(rep['path']).resolve(strict=True)
            assert other!=original.resolve() and sha(original)==ref['fc_sha256'] and sha(other)==rep['sha256']
            stats[atlas].append(score_pair(np.load(original,allow_pickle=False),np.load(other,allow_pickle=False)))
    result={}
    for atlas,scores in stats.items():
        data=np.array(scores)
        result[atlas]={k:dict(median=float(np.median(col)),minimum=float(col.min()),maximum=float(col.max())) for k,col in zip(('edge_pattern_r','edge_MAE','edge_RMSE','mean_shift_fmriprep_minus_cpac'),data.T)}
    out=dict(people=len(panel),paired_manifest_sha256=sha(frozen),derivative_receipt_sha256=sha(receipt),fmriprep_version=bundle['fmriprep_version'],metrics=result)
    p=ROOT/'paired_result.json';tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('derivative_receipt',type=Path)
    run(parser.parse_args().derivative_receipt)
