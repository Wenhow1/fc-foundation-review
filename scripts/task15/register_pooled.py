"""Register stable source rows and update only task 15's admission table."""
import json
from pathlib import Path
from align import table
from judge_pooled import write

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/task15_provenance'


def register():
    result=json.loads((REPORT/'pooled_b/targets.json').read_text())
    assignments=table(REPORT/'pooled_b/assignments.tsv')
    decisions={(d['dataset'],d['atlas']):d for d in result}
    admission=table(REPORT/'admission.tsv')
    for record in admission:
        ds,atlas=record['dataset'],record['source_atlas']
        if (ds,atlas) not in decisions:
            continue
        d=decisions[ds,atlas]
        record.update(rule='B',status='admit' if d['passed'] else 'pending',
                      released_people=d['release'],released_views=d['release'],v2_atlas='',coordinate_table='')
        if not d['passed']:
            continue
        ref=ROOT/'configs/coordinates'/f'ABIDE_{atlas}.tsv'
        refrows=table(ref)
        v2_atlas=f'{ds}_{atlas}' if d['stable_nonidentity'] else atlas
        dest=ref
        if d['unstable'] or d['stable_nonidentity']:
            dest=ROOT/'configs/coordinates'/f'{ds}_{atlas}_ruleB.tsv'
            coords=[]
            for r in assignments:
                if (r['dataset'],r['atlas'])!=(ds,atlas):continue
                valid=int(r['stable'])
                j=int(r['full_ref_row'])
                m=refrows[j-1] if valid else None
                coords.append(dict(fc_row=r['fc_row'],label=m['label'] if valid else 'unresolved_row_'+r['fc_row'],
                              coordinate_valid=valid,reference_row=j if valid else '',label_key=m['label_key'] if valid else '',
                              **{f'{axis}_mm':m[f'{axis}_mm'] if valid else 'nan' for axis in 'xyz'}))
            assert len(coords)==len(refrows) and sum(r['coordinate_valid'] for r in coords)==d['stable']
            write(dest,coords)
        record.update(v2_atlas=v2_atlas,coordinate_table=str(dest.relative_to(ROOT)))
    write(REPORT/'admission.tsv',admission)


if __name__=='__main__':register()
