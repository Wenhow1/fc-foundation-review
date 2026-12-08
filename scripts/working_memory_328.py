"""Apply the audited changes and compare paired ROI weights against the 339-unit release."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import pearsonr, spearmanr

from working_memory_column import ROOT, ale, project, read_groups, sha
from working_memory_power import run as project_power, table, save


def compare_atlas(old, out, filename, key, label):
    a, b = table(old/filename), table(out/filename)
    ids = np.array([r[key] for r in a])
    np.testing.assert_array_equal(ids, [r[key] for r in b])
    assert len(set(ids)) == len(ids)
    x, y = [np.array([float(r['W']) for r in rows]) for rows in (a,b)]
    np.testing.assert_allclose([x.sum(), y.sum()], 1)
    orders = [np.argsort(-v,kind='stable') for v in (x,y)]
    old_ids, new_ids = [ids[o[:20]].tolist() for o in orders]
    near_old, near_new = x<=.01*x.max(), y<=.01*y.max()
    ranks = [np.argsort(o)+1 for o in orders]
    save(out/(label+'_change.tsv'), [dict(ROI=k,old_W=x[i],new_W=y[i],old_rank=ranks[0][i],
        new_rank=ranks[1][i],old_near=int(near_old[i]),new_near=int(near_new[i])) for i,k in enumerate(ids)])
    return dict(pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
                old_top20=old_ids,new_top20=new_ids,intersection=len(set(old_ids)&set(new_ids)),
                old_near=int(near_old.sum()),new_near=int(near_new.sum()),
                entered_near=int(sum(~near_old & near_new)),left_near=int(sum(near_old & ~near_new)),
                old_zeros=int(sum(x==0)),new_zeros=int(sum(y==0)))


def run(work):
    base = ROOT/'reports/working_memory'
    audit = base/'overlap_review'
    out = base/'v328'
    out.mkdir(exist_ok=True)
    local = work/'output_v328'
    raw = work/'inputs/working_memory_subject_groups_MNI.txt'
    prior = json.loads((base/'ale_counts.json').read_text())
    assert sha(raw)==prior['raw_sha256'] and sha(base/'group_ledger.tsv')==prior['ledger_sha256']
    assert sha(work/'output/working_memory_ALE_z.nii.gz')==json.loads((base/'sleuth_summary.json').read_text())['input_sha256']
    groups = read_groups(raw)
    ledger = table(base/'group_ledger.tsv')
    omit = {int(r['block']) for r in table(audit/'screen_357.tsv') if r['proposal_only']=='set_aside'}
    assert omit=={49,112,113,298,299,300,301,302,336,337,338}
    mu = [r for r in table(audit/'mu_peak_by_peak.tsv') if r['proposed_action']=='retain']
    keep = [int(r['line_in_block']) for r in mu]
    assert keep==list(range(1,7))
    for row in mu:
        assert row['block']=='114' and row['analysis_N']=='33'
        assert tuple(float(row['MNI_'+axis]) for axis in 'xyz')==groups[113][2][int(row['line_in_block'])-1]
    retained = defaultdict(set)
    for row in ledger:
        block = int(row['block'])
        row['keep_lines_1based']=''
        if block in omit:
            row.update(decision='exclude',reason='v328: parent/subgroup review; see overlap_review')
        if row['decision']=='include':
            coords=groups[block-1][2]
            if block==114:
                row['keep_lines_1based']=','.join(map(str,keep))
                row['reason']='Mu 2005 Jan Table 1, normal sleep, SWMT > control, N=33'
                assert int(row['n_ale'])==33
                coords=[coords[i-1] for i in keep]
            retained[row['group']].update(coords)
    assert len(retained)==328 and sum(map(len,retained.values()))==8024
    save(out/'group_ledger.tsv',ledger)
    ale(raw,out/'group_ledger.tsv',local)
    counts=json.loads((local/'ale_counts.json').read_text())
    assert (counts['modeled_group_units'],counts['included_unique_within_group_foci'])==(328,8024)
    (out/'ale_counts.json').write_text(json.dumps(counts,indent=2)+'\n')
    image=local/'working_memory_ALE_z.nii.gz'
    prev=nib.load(work/'output/working_memory_ALE_z.nii.gz')
    new=nib.load(image)
    assert prev.shape==new.shape
    np.testing.assert_array_equal(prev.affine,new.affine)
    project(image,work/'inputs/MMP_in_MNI_corr.nii.gz',out,'sleuth')
    project_power(image,out)
    summary={atlas:compare_atlas(base,out,file,key,atlas) for atlas,file,key in [
        ('Glasser360','sleuth_W.tsv','ROI'),('Power264','power264_sleuth_W.tsv','Power_row')]}
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    run(parser.parse_args().work.resolve())
