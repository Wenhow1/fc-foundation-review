"""Apply the calibrated rule only to the signed, disjoint decision sample."""
import sys
from pathlib import Path
import csv
import json
import numpy as np
from pooled import BASE,DATA,assess,pairs,choose,signed_index,sha,quantiles


def write(path,values):
    with path.open('w') as f:
        w=csv.DictWriter(f,values[0],delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(values)


def main(root,extend=False):
    cal=json.loads((root/'calibration.json').read_text())
    assert all(cal[k]['passed'] for k in ('positive','shuffled'))
    selected=json.loads((root/'frozen.json').read_text())
    old=json.loads((BASE/'task15_provenance_20261118/rule_b/frozen.json').read_text())
    roster=signed_index()
    records=[];summary=[]
    for ds,atlas,n in [('SZ_UCLA','AAL116',116),('SZ_UCLA','Power264',264),('MS-A12','AAL116',116)]:
        ids={r['id'] for r in roster if r['dataset']==ds and ('Power264' in r['atlases'] or ds=='MS-A12') and 'AAL116' in r['atlases']}
        assert selected[ds]==choose(ids-set(old[ds]),12) and not set(selected[ds])&set(old[ds])
        sample=selected[ds]
        if extend and (ds,atlas)==('SZ_UCLA','AAL116'):
            extra=json.loads((root/'extension/frozen.json').read_text())[ds]
            assert extra==choose(ids-set(old[ds])-set(sample),12)
            sample=sample+extra
        matrix=[];errors=[]
        for p in sample:
            with np.load((root if p in selected[ds] else root/'extension')/(p+'.reference.npz')) as ref:
                if ds=='SZ_UCLA':
                    folder='processed_ts' if n==264 else 'processed_ts_aal116'
                    orig=np.load(DATA/'SZ_UCLA'/folder/f'Power_{p}_{p}_TS.npy')
                    errors.append(float(np.max(np.abs(orig-ref['exact_'+atlas]))))
                else:
                    ts=BASE/'task15_provenance_20261118/ms'/(p+'_1.csv')
                    orig=np.loadtxt(ts,delimiter=',')
                matrix.append(pairs(orig,ref[atlas]))
        assert not errors or max(errors)>1e-4, 'Exact replay takes precedence'
        key,leave,stable,r=assess(matrix)
        # Verify each objective on its r scale via independent direct Fisher averaging.
        idx=np.flatnonzero(stable)
        score=np.tanh(np.nanmean(np.arctanh(np.clip(np.asarray(matrix)[:,idx,key[idx]],-1+1e-12,1-1e-12)),axis=0))
        np.testing.assert_allclose(score,r[idx],atol=1e-12)
        passed=bool(stable.mean()>=.95)
        changed=idx[key[idx]!=idx]
        for i in range(n):
            records.append(dict(dataset=ds,atlas=atlas,fc_row=i+1,full_ref_row=int(key[i]+1),
                    leave_one_out_ref_rows='|'.join(map(str,leave[:,i]+1)),stable=int(stable[i]),
                    pooled_paired_r=r[i]))
        summary.append(dict(dataset=ds,atlas=atlas,people_scored=len(sample),rows=n,stable=int(stable.sum()),fraction=stable.mean(),
                       stable_identity=int(len(idx)-len(changed)),stable_nonidentity=(changed+1).tolist(),
                       unstable=(np.flatnonzero(~stable)+1).tolist(),full_identity=int(sum(key==np.arange(n))),
                       pooled_r=quantiles(r[np.isfinite(r)]),stable_r=quantiles(score),exact_errors=errors,
                       passed=passed,candidates=len(ids),release=len(ids) if passed else 0))
    write(root/'assignments.tsv',records)
    (root/'targets.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main(Path(sys.argv[1]),'--extend-sz-aal' in sys.argv[2:])
