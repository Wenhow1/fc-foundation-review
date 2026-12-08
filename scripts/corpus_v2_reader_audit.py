"""Reconcile admission reasons, per-unit samples, and stored edge distributions."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from corpus_v2_reader import PersonDataset,admit,tsv,sha,SIZES

def run():
    dest=Path('aggregate');dest.mkdir(exist_ok=True)
    ds=PersonDataset('cache')
    summary=json.loads(Path('cache/summary.json').read_text())
    smoke=json.loads(Path('cache/smoke.json').read_text())
    original=Path('../corpus_geometry_audit_20261117/corpus/views.private.tsv')
    rec=json.loads(Path('reports/corpus_v2_batch1/receipt.json').read_text())
    assert sha(original)==rec['sha256']['corpus/views.private.tsv']
    rules=list(summary['attrition'])
    stage_by_person=defaultdict(list);detail=Counter()
    for row in tsv(original):
        key=(row['dataset'],row['person_id'])
        reason,seconds,evidence=admit(row);stage_by_person[key].append((row['atlas'],reason))
        if reason=='TR_unresolved_or_extreme':
            options=row['TR_s'].split('|') if row['TR_s'] else []
            issue='missing' if not options else ('out_of_range' if any(float(v)<.4 or float(v)>4 for v in options) else 'ambiguous_visits')
            detail[row['dataset'],issue]+=1
    cache_keys={(r['dataset'],r['id'],a) for r in ds.index for a in r['atlases']}
    eligible={(d,i,a) for (d,i),views in stage_by_person.items() for a,reason in views if reason=='keep'}
    assert cache_keys==eligible and len(eligible)==summary['views']
    counts=Counter();cut=Counter()
    for (d,i),views in stage_by_person.items():
        for a,reason in views:counts[d,reason]+=1
        if all(reason!='keep' for _,reason in views):
            reason=max((r for _,r in views),key=rules.index)
            cut[d,reason]+=1
    with (dest/'filter_counts.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['dataset','first_reason','views_dropped','people_losing_last_view'])
        for d in sorted({k[0] for k in counts}):
            for rule in rules:w.writerow([d,rule,counts[d,rule],cut[d,rule]])
    for k in rules:
        assert sum(n for (d,r),n in cut.items() if r==k)==summary['attrition'][k]['people_removed']
    for key,h in summary['histograms'].items():
        a=key.split('/')[1];n=SIZES[a]
        assert h['n']*n*(n-1)//2==h['edges']==sum(h['r'])==sum(h['abs_r'])
        assert smoke['tested_combinations'][key]['tested']==2
    assert sum(summary['view_count_distribution'].values())==len(ds)
    assert sum(int(k)*v for k,v in summary['view_count_distribution'].items())==len(cache_keys)
    verify={'people':len(ds),'views':len(cache_keys),'source_hash':sha(original),'cache_index_sha256':sha(Path('cache/index.private.json')),
            'TR_reasons_views':{d+'/'+r:n for (d,r),n in detail.items()},'person_sets_equal':True,
            'edge_counts_verified':True,'samples_per_nonempty_combination':2}
    for file,value in [('summary',summary),('smoke',smoke),('verification',verify)]:
        (dest/(file+'.json')).write_text(json.dumps(value,indent=2)+'\n')

if __name__=='__main__':run()
