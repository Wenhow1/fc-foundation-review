"""Match eight unchanged shared AAL series to same-person official PCP filt_global series."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/data2/project-user/neurostorm_2d/fc_foundation')
REF = ROOT/'wm_maps_subcortical_20261117/private/ref'
AB = Path('/data/data_repo/FC_dataset/ABIDE')
OUT = Path('aal_audit')
OUT.mkdir(exist_ok=True)
rows = np.arange(70,78)


def readtab(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def standardized(x):
    c = x-x.mean(1,keepdims=True)
    norm = np.linalg.norm(c,axis=1)
    ok = np.isfinite(c).all(1) & (norm>1e-10)
    return np.divide(c,norm[:,None],where=ok[:,None],out=np.full_like(c,np.nan))


def match(r):
    good = np.isfinite(r).any(1)
    i,j=linear_sum_assignment(-np.where(np.isfinite(r[good]),r[good],-2))
    result=np.full(len(r),-1)
    result[np.flatnonzero(good)[i]]=j
    return result


labels=readtab(Path('configs/coordinates/ABIDE_AAL116.tsv'))
deny={int(r['participant_id']) for r in readtab(Path('configs/holdouts/abide_ii_210.tsv'))}
refs=sorted(REF.glob('*_filt_global.1D'))
assert len(refs)==19
whole=[]
for f in refs:
    person=f.name.removesuffix('_filt_global.1D')
    assert int(person.rsplit('_',1)[1]) not in deny
    with f.open() as stream:
        header=[int(k.strip('#')) for k in stream.readline().split()]
    assert header==[int(r['label_key']) for r in labels]
    x=np.load(AB/'fmri/processed_aal116'/(person+'_TS.npy')).astype(float)
    y=np.loadtxt(f).T
    assert x.shape==y.shape and len(x)==116
    whole.append(standardized(x)@standardized(y).T)
whole=np.stack(whole)
whole_map=match(np.nanmedian(whole,axis=0))
r=whole[:,rows,:]
assert np.isfinite(r).sum(0).min()>0
np.save('correlations_19.private.npy',r)
med=np.nanmedian(r,axis=0)
full=match(med); within=rows[match(med[:,rows])]
person_wide=np.array([match(a) for a in r])
person_block=np.array([np.where((m:=match(a[:,rows]))<0,-1,rows[m]) for a in r])
with (OUT/'median_8x116.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['shared_row']+list(range(1,117)))
    for i,v in zip(rows,med):w.writerow([i+1,*v])
with (OUT/'row_check.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow('shared_row nominal_label reference_8 reference_116 median_r_identity median_r_best8 best8_minus_next_in_row valid_people people_vote_for_best8 people_vote_for_best116 leave_one_out_stable8_of19 reference_whole116 people_vote_whole116'.split())
    for j,i in enumerate(rows):
        dest=within[j]
        loo=sum(rows[match(np.nanmedian(np.delete(r,p,0),axis=0)[:,rows])][j]==dest for p in range(len(r)))
        next_r=max(med[j,k] for k in rows if k!=dest)
        w.writerow([i+1,labels[i]['label'],dest+1,full[j]+1,med[j,i],med[j,dest],med[j,dest]-next_r,int(np.isfinite(r[:,j,dest]).sum()),int((person_block[:,j]==dest).sum()),int((person_wide[:,j]==full[j]).sum()),int(loo),int(whole_map[i]+1),sum(match(m)[i]==whole_map[i] for m in whole)])
print((OUT/'row_check.tsv').read_text())
