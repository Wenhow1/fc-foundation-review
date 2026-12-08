"""Recount participants, exact-frame matches and BOLD reference checks before publishing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from wm_subcortical_pair_qc import summary, table, roster


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(repo, private, out):
    _, keys, _ = roster(repo)
    bold, pairs = [table(private/name) for name in ('bold.tsv','pair_qc.tsv')]
    pair_report = json.loads((out/'pair_qc.json').read_text())
    assert pair_report['glasser_series'] == len(keys)
    checks={}
    for atlas, n in [('Glasser360',0), ('AAL116',12), ('Power264',14)]:
        b=[r for r in bold if r['atlas']==atlas]
        assert len(b)==len(keys) and {r['file_id'] for r in b}==set(keys)
        assert all(r['bold_frames']==r['ts_frames'] for r in b)
        x=np.array([float(r['same_r']) for r in b])
        y=np.array([float(r['shift16_r']) for r in b])
        assert np.isfinite(x).all() and np.isfinite(y).all()
        checks[atlas]=dict(n=len(b), same_minus_shift_positive=int(sum(x>y)), matching_lengths=len(b),
                           same_r=summary(x), shift16_r=summary(y))
        if n:
            checks[atlas].update(added_ROI_median_r=summary([float(r['added_row_r_median']) for r in b if r['added_row_r_median']]),
                                 top1_count_per_scan=summary([int(r['added_row_identity_top1']) for r in b]))
    quality=table(out/'signal_by_roi.tsv')
    eligible={}
    for scheme,rec in pair_report['sources'].items():
        subset=[r for r in pairs if r['scheme']==scheme]
        ids = {r['file_id'] for r in subset}
        c=rec['counts']
        assert len(ids)==len(subset)==c['equal_length']==c['paired']
        assert sum(int(r['full_usable']) for r in subset)==c.get('complete_concatenated',0)
        assert sum(int(r['exact_frame_matches']) for r in subset if r['lag'])==rec['frame_matching']['exact']
        assert sum(int(r['frames']) for r in subset if r['lag'])==rec['frame_matching']['total']
        donor=[r for r in quality if r['source']==scheme]
        assert all(int(r['n'])==len(subset) for r in donor)
        assert sum(int(r['n'])-int(r['finite']) for r in donor)==c['added_nonfinite_rows']
        assert sum(int(r['finite'])-int(r['varying']) for r in donor)==c['added_constant_finite_rows']
        eligible[scheme]={r['file_id'] for r in subset if r['lag']=='0' and r['full_usable']=='1'}
    prepared=dict(bold=checks, length_QC_zero_lag_complete_counts={k:len(v) for k,v in eligible.items()},
                  shared_AAL_and_Power_complete_zero_lag=len(eligible['AAL116_shared'] & eligible['Power264_shared']),
                  input_sha256={p.name:sha(p) for p in [private/'bold.tsv', private/'pair_qc.tsv',
                                                       out/'pair_qc.json',out/'signal_by_roi.tsv',out/'strategy.json']})
    (out/'verification.json').write_text(json.dumps(prepared,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','private','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    verify(a.repo,a.private,a.out)
