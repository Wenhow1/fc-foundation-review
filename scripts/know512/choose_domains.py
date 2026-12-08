"""Material-only selection. No FC, labels, predictions or downstream metrics are read."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
src=ROOT/'reports/knowledge_w_v1'
dest=ROOT/'reports/knowledge_e2'
def table(p):
    with p.open() as f:return {r['domain']:r for r in csv.DictReader(f,delimiter='\t')}

def main():
    rows=table(ROOT/'reports/task39/domains.tsv')
    evidence=table(src/'domain_agreement.tsv')
    names=sorted(rows)
    assert set(names)==set(evidence) and len(names)==59
    correlations=[]
    for atlas in ('HCP_Glasser379','ABIDE_AAL116'):
        with np.load(src/'W_full'/(atlas+'.npz'),allow_pickle=False) as z:
            lookup=z['domains'].tolist()
            arr=z['positive_l1'][[lookup.index(n if n in lookup else evidence[n]['legacy_key']) for n in names]].astype(float)
        norm=arr-arr.mean(axis=1,keepdims=True)
        denom=np.linalg.norm(norm,axis=1,keepdims=True)
        unit=norm/np.where(denom>0,denom,1)
        similarity=np.einsum("ij,kj->ik",unit,unit)
        assert np.isfinite(similarity).all()
        correlations.append(similarity)
    kept=[]; reasons={}
    ranked=sorted(names,key=lambda n:(-float(rows[n]['voxel_pearson']),-int(evidence[n]['modeled_groups']),n))
    for n in ranked:
        r=rows[n];e=evidence[n]
        fail=[]
        if r['source']!='Sleuth_v1' or int(e['modeled_groups'])<20:fail.append('未满足默认 Sleuth 来源及至少20组')
        if e['mapping_grade'] not in ('同','近'):fail.append('两源词义非同义或近义')
        if float(r['voxel_pearson'])<.30:fail.append('两源体素相关低于0.30')
        if not fail:
            for other in kept:
                pair=[v[names.index(n),names.index(other)] for v in correlations]
                if n.startswith(other+'.') or other.startswith(n+'.'):
                    fail.append('与已保留的 '+other+' 为祖先/后代')
                elif min(pair)>=.8:
                    fail.append('与 '+other+' 在两图谱重复 ('+', '.join(f'{x:.3f}' for x in pair)+')')
                if fail:break
        reasons[n]='；'.join(fail) or '证据达标，按预定排序与已保留项无冗余冲突'
        if not fail:kept.append(n)
    idx=sorted(np.random.default_rng(39).choice(59,len(kept),replace=False).tolist())
    arms=dict(KFull=names,KSelect=sorted(kept),KRandom=[names[i] for i in idx])
    (dest/'arms.json').write_text(json.dumps(arms,indent=2)+'\n')
    with (dest/'domains.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['domain','source','modeled_groups','mapping','voxel_r','selected','random','reason'])
        for n in names:
            w.writerow([n,rows[n]['source'],evidence[n]['modeled_groups'],evidence[n]['mapping_grade'],rows[n]['voxel_pearson'],int(n in kept),int(n in arms['KRandom']),reasons[n]])
    print(len(kept),sorted(kept))
if __name__=='__main__':main()
