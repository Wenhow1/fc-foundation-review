"""Compare with the original samples and reproduce each five-way decision."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys


def verify(previous, current):
    def records(root):
        return {(r['dataset'],r['atlas'],r['slot']):r for r in
                json.loads((root/'people.private.json').read_text())}
    old,new=records(previous),records(current)
    assert len(old)==len(new)==30 and old.keys()==new.keys()
    for key,r in new.items():
        assert all(r[k]==old[key][k] for k in ('image_sha256','ts_sha256','rows','voxel_mm'))
    error=max(abs(s-t) for key,r in new.items() for s,t in zip(old[key]['scores'],r['scores'][:3]))
    assert error < 1e-12
    trends=[]
    for g in json.loads((current/'summary.json').read_text()):
        scores=[r['scores'] for key,r in new.items() if key[:2]==(g['dataset'],g['atlas'])]
        best=Counter()
        passing=Counter()
        leads=[]
        for v in scores:
            ranked=sorted(range(len(v)),key=v.__getitem__,reverse=True)
            i,j=ranked[:2]
            lead=v[i]-v[j]
            if lead>0:best[i]+=1
            if lead>=.02:passing[i]+=1
            leads.append(lead)
        radii=g['radii_mm']
        assert [best[i] for i in range(5)]==g['unique_wins']
        verdict=next((r for i,r in enumerate(radii) if passing[i]==len(scores)),None)
        assert verdict==g['verdict_mm']
        differences=[[v[j+1]-v[j] for v in scores] for j in (2,3)]
        trends.append(dict(dataset=g['dataset'],atlas=g['atlas'],people=len(scores),
                           wins_by_at_least_002=[passing[i] for i in range(5)],
                           within_person_best_margin_min_median_max=[min(leads),median(leads),max(leads)],
                           n_increasing_10_to_12_5_and_12_5_to_15=[sum(d>0 for d in delta) for delta in differences],
                           median_paired_change=[median(delta) for delta in differences]))
    return dict(original_scores_checked=3*len(old),max_error=error,groups=trends)


if __name__=='__main__':
    print(json.dumps(verify(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
