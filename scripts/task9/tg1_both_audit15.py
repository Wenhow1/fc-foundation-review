"""Audit the prospective TG1-both input path on existing CPU caches."""
import json
from pathlib import Path

import numpy as np
import torch

from tg1_mask_review15 import oracle_sample
from train_tg1_task15 import ApprovedTargets,TARGETS
from tg1_target import token
from v2_model import inputs
from v2_release import GEOMETRY
from v2_train import seed

D=Path(__file__).resolve().parent


def build_input(cell,tangent,xyz,hidden,generator,drop):
    """Project only visible tangent features. Keep the original coordinate and atlas mapping."""
    atlas,profile,graph=inputs(cell,tangent,xyz,hidden,generator,drop)
    # The Pearson path writes a constant one on the diagonal. In TG1-both,
    # the diagonal is a learned target, so pass through only its visible values.
    profile.diagonal().copy_(torch.where(hidden.diagonal(),0.,tangent.diagonal()))
    graph.atlas_dataset=cell.split('/')[0]
    return atlas,profile,graph


def check(data,key,atlas,validation):
    a,fc,xyz=next(v for v in data.views(key) if v[0]==atlas)
    _,ij,_=data.example(key,(a,fc,xyz),1,0,'full',validation=validation)
    n=len(fc)
    values=torch.from_numpy(np.load(TARGETS/(token(key,atlas)+'.npy')))
    i,j=torch.triu_indices(n,n)
    tangent=torch.zeros_like(fc)
    tangent[i,j]=tangent[j,i]=values
    hidden=torch.zeros((n,n),dtype=torch.bool)
    hidden[ij[0],ij[1]]=hidden[ij[1],ij[0]]=True
    assert hidden.diagonal().any() and (hidden & ~torch.eye(n,dtype=torch.bool)).any()
    cell=key.split('/')[0]+'/'+atlas
    cell=GEOMETRY.get(cell,cell)
    rng_seed=seed(11,key,atlas,1,0)+1

    def observe(matrix):
        _,profile,graph=build_input(cell,matrix,xyz,hidden,torch.Generator().manual_seed(rng_seed),not validation)
        return (profile,graph.x,graph.edge_index,graph.edge_attr,graph.pool)

    reference=observe(tangent)
    assert (reference[0][hidden]==0).all()
    for shift in (-2.,3.):
        different=tangent.clone();different[hidden]+=shift
        tested=observe(different)
        assert all(torch.equal(a,b) for a,b in zip(reference,tested))
        assert all(torch.isfinite(t).all() for t in tested)
    visible=tangent.clone();visible[~hidden]+=1
    assert any(not torch.equal(a,b) for a,b in zip(reference,observe(visible)))
    return dict(masked_edges=ij.shape[1],masked_diagonal=int(hidden.diagonal().sum()),
                max_hidden_effect=0,visible_control=True)


def main():
    data=ApprovedTargets();data.use_double_holdout('Clean',design=True)
    old=json.loads((D/'task15-tg1/audit.json').read_text())
    atlases=[r['atlas'] for r in old['atlases']]
    staged={p.stem for p in TARGETS.glob('*.npy')}
    reports=[]
    for atlas in atlases:
        people=[k for k in data.train if token(k,atlas) in staged]
        rng=np.random.default_rng(11)
        sample=rng.permutation(len(people))[:200]
        y=np.stack([np.load(TARGETS/(token(people[i],atlas)+'.npy')) for i in sample])
        row=oracle_sample(atlas,y,y,rng,len(people),len(atlases))
        validation=next(k for k in data.validation if token(k,atlas) in staged)
        row['train']=check(data,people[sample[0]],atlas,False)
        row['validation']=check(data,validation,atlas,True)
        print(atlas,round(row['linear_oracle_ratio'],5),row['shuffle_ok'],row['oracle_ok'],flush=True)
        reports.append(row)
    result=dict(checked_atlases=len(reports),target_shuffle=all(r['shuffle_ok'] for r in reports),
                linear_oracle=all(r['oracle_ok'] for r in reports),masked_zero=True,
                within_tangent_space=True,atlases=reports)
    tmp=D/'task15-tg1/both-audit.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(D/'task15-tg1/both-audit.json')


if __name__=='__main__':
    main()
