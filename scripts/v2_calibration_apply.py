from pathlib import Path
import json, hashlib,sys
from collections import Counter
import numpy as np
from v2_calibration_controls import geo,table,write,metrics,OUT
def grade(z):
    v=lambda k:float(z[k]);cov=v('rank_n')/v('rows')
    if cov>=.99 and v('median_r')>=.80 and v('rank_median')<=1 and v('top5_fraction')>=.97 and v('far_or_unknown_frac')<=.25:return 'support'
    if cov>=.99 and v('median_r')>=.75 and v('rank_median')<=3 and v('top5_fraction')>=.60 and v('far_or_unknown_frac')<=.60:return 'compatible_hold'
    return 'weak_hold'
def main():
    root=Path('frozen');rows=table(root/'all_rows.tsv');cases=table(root/'summary.tsv')
    out=[];allrows=[];freq=[]
    for c in cases:
        if c['decision']!='hold':continue
        ds,a=c['dataset'],c['atlas'];rs=[r for r in rows if (r['dataset'],r['atlas'])==(ds,a)]
        _,xyz=geo('ABIDE',a);z=metrics(rs,xyz)
        assert len(rs)==int(c['total_rows']) and abs(z['median_r']-float(c['median_same_r']))<1e-10 and z['hits']==int(c['top1_hits'])
        out.append(dict(dataset=ds,atlas=a,n=c['query_people'],grade=grade(z),**z))
        allrows.extend(rs)
        fr=Counter(r['own_rank'] or 'unranked' for r in rs)
        freq.extend(dict(dataset=ds,atlas=a,rank=k,number=v) for k,v in sorted(fr.items(),key=lambda t:int(t[0]) if t[0]!='unranked' else 9999))
    assert len(out)==13
    write(OUT/'reclassification.tsv',out);write(OUT/'rank_frequency.tsv',freq)
    write(OUT/'mismatch_distance.tsv',[r for r in allrows if r['hit']=='False'])
    pos=table(OUT/'positive.tsv');neg=table(OUT/'permutations.tsv')
    results={}
    for x in pos:results[x['control']]=grade(x)
    for f in ['0.05','0.2']:
        a=[r for r in neg if r['fraction']==f];results[f]=dict(Counter(grade(z) for z in a))
    (OUT/'rule_check.json').write_text(json.dumps({'rules_commit':'e890701','controls':results,'held_decisions':dict(Counter(z['grade'] for z in out)),
       'inputs_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}},indent=2)+'\n')
if __name__=='__main__':main()
