"""Index candidate inputs and visible product names. Never read sealed imaging contents."""
import csv
import hashlib
import json
import os
import re
from pathlib import Path

from prepare import TASK, SHARED, read, sha


def main():
    os.umask(0o077)
    output=TASK.parent/'abide2_fmriprep_admission'
    output.mkdir(exist_ok=True)
    deny=TASK/'code/abide_ii_210.tsv'
    assert sha(deny)=='c03abd2492d9bf687a4c2aed33d237a91fa16a2875534b9bf97b0df4e0f5103f'
    sealed={int(r['participant_id'].removeprefix('sub-')) for r in csv.DictReader(deny.open(),delimiter='\t')}
    eligible={int(r['person'][4:]):r for r in read(TASK/'private/inventory.json') if r['dataset']=='ABIDE-II'}
    assert len(eligible)==686 and len(sealed)==210 and not set(eligible)&sealed
    coverage={}
    for sub in ('intermediate/fmri','processed/fmri/processed_ts','processed/fmri/processed_corr_mat'):
        matches={int(m[1]) for p in (SHARED/sub).iterdir() if (m:=re.search(r'sub-(\d+)',p.name))}
        coverage[sub]=dict(people=len(matches),matched_candidates=len(matches & eligible.keys()),matched_sealed_names=len(matches & sealed))
    rows=[]
    for ident,r in sorted(eligible.items()):
        subject=r['person'];roots=[SHARED/tree/('ABIDEII-'+r['site'])/subject for tree in ('RawData','bides')]
        paths=[Path(r[k]).resolve(strict=True) for k in ('bold','t1')]
        assert any(all(root in p.parents for p in paths) for root in roots)
        assert all(os.access(p,os.R_OK) for p in paths)
        rows.append(dict(site=r['site'],person=subject,T1=str(paths[1]),BOLD=str(paths[0]),status='group_inventory_not_yet_reconciled'))
    private=output/'candidates.private.json'
    buf=(json.dumps(rows,ensure_ascii=False,sort_keys=True)+'\n').encode()
    if private.exists():assert private.read_bytes()==buf
    else:private.write_bytes(buf)
    print(json.dumps(dict(candidate_people=len(rows),sealed_overlap=0,input_receipt_sha256=hashlib.sha256(buf).hexdigest(),
                          under_shared_ABIDE2=coverage,source_status='awaiting current lab fMRIPrep inventory',
                          currently_confirmed_for_new_processing=0),indent=2))

if __name__=='__main__':main()
