"""CPU leakage check with a permutation null matched to the fitted ridge oracle."""
import json
from pathlib import Path

import numpy as np
import torch

import tg1_target as target

D=Path(__file__).resolve().parent
AUDIT=D/'tg1-higham-audit'
OUT=D/'task15-tg1'
N_NULL=4096


def read(path):
    return json.loads(path.read_text())


def ratio_for_permutation(perm, hth, yy, h, vy, variance):
    # Expand ||Y_v-H P Y_t||² using only the train/validation cross-products.
    variance_change=(np.sum(hth * yy[np.ix_(perm,perm)])-2*np.sum(h * vy[:,perm]))/h.shape[0]
    return 1+variance_change/variance


def oracle_sample(atlas, pearson, scaled, rng, n_people, n_atlases):
    cut=len(scaled)*2//3
    hidden=rng.random(pearson.shape[1])<.5
    x=pearson[:,~hidden];y=scaled[:,hidden].astype('float64')
    xt=x[:cut]-x[:cut].mean(0);xv=x[cut:]-x[:cut].mean(0)
    center=y[:cut].mean(0);yt=y[:cut]-center;yv=y[cut:]-center
    scale=np.mean(np.square(xt).sum(1))
    gram=xt@xt.T/scale;cross=xv@xt.T/scale
    h=np.linalg.solve(gram+np.eye(cut),cross.T).T
    v=np.square(yv).mean()
    p=rng.permutation(cut)
    hth=h.T@h;yy=yt@yt.T/yt.shape[1];vy=yv@yt.T/yt.shape[1]
    observed=ratio_for_permutation(p,hth,yy,h,vy,v)
    assert abs(observed-np.square(h@yt[p]-yv).mean()/v)<1e-8
    null_rng=np.random.default_rng(15001)
    null=np.array([ratio_for_permutation(null_rng.permutation(cut),hth,yy,h,vy,v) for _ in range(N_NULL)])
    # Bound the family-wise false alarm across independently audited atlases.
    tail=.05/(2*n_atlases)
    interval=np.quantile(null,[tail,1-tail])
    expected=1+(np.trace(hth)-h.sum(1)@h.sum(1)/cut)*np.trace(yy)/((cut-1)*len(h)*v)
    oracle_ratio=float(np.square(h@yt-yv).mean()/v)
    return dict(atlas=atlas, people=n_people, audit_fit_n=cut, audit_validation_n=len(yv),
                observed_shuffle_ratio=float(observed), matched_null_mean=float(null.mean()),
                matched_null_expectation=float(expected), matched_interval=interval.tolist(),
                linear_oracle_ratio=oracle_ratio, shuffle_ok=bool(interval[0]<=observed<=interval[1]),
                oracle_ok=oracle_ratio>.5)


def check_real_inputs(data,key,atlas,validation):
    a,fc,xyz=next(v for v in data.views(key) if v[0]==atlas)
    inputs,ij,y=data.example(key,(a,fc,xyz),1,0,'full',validation=validation)
    off=ij[:,ij[0]!=ij[1]]
    both=torch.cat((off,off.flip(0)),dim=1)
    assert both.numel() and torch.all(inputs[1][tuple(both)]==0)
    torch.testing.assert_close(inputs[1].diagonal(),torch.ones(len(fc)),rtol=0,atol=0)
    for replacement in (-.4,.8):
        altered=fc.clone()
        altered[tuple(both)]=replacement
        other,jj,yy=data.example(key,(a,altered,xyz),1,0,'full',validation=validation)
        assert other[0]==inputs[0] and torch.equal(ij,jj) and torch.equal(y,yy)
        assert torch.equal(inputs[1],other[1])
        for field in ('x','edge_attr','edge_index','pool'):
            assert torch.equal(getattr(inputs[2],field),getattr(other[2],field)),field
    return off.shape[1]


def main():
    assert read(D/'tg0-lw/admission.json')['TG0_pass']
    exclusions=read(AUDIT/'matrices.private.json')
    removed={x['key'] for x in exclusions if x['excluded']}
    assert len(removed)==36 and all(x['split']=='train' and not x['other_atlases'] for x in exclusions)
    target.P=AUDIT/'targets'
    data=target.CleanTargets();data.use_double_holdout('Clean',design=True)
    assert len(data.train)==3717 and len(data.validation)==191 and removed<=set(data.train)
    assert not set(data.train)&set(data.validation)
    old={row['atlas']:row for row in read(target.P/'oracle-results.json')}
    staged={p.stem for p in target.P.glob('*.npy')}
    groups={a:[k for k in data.train if k not in removed and target.token(k,a) in staged] for a in old}
    atlas_reports=[]
    checked=[]
    for atlas in old:
        keys=groups[atlas]
        # Read only the registered deterministic sample, in the original audit order.
        sample=np.random.default_rng(11).permutation(len(keys))[:200]
        values=[]
        for i in sample:
            k=keys[i]
            fc=next(x.numpy().astype(float) for a,x,_ in data.views(k) if a==atlas)
            np.fill_diagonal(fc,1)
            values.append((fc[np.triu_indices(len(fc))],np.load(target.P/(target.token(k,atlas)+'.npy'))))
        # Reuse the audit's original person order and mask RNG without loading
        # unused matrices. These indexed views span only the sampled rows.
        rng=np.random.default_rng(11)
        assert np.array_equal(sample,rng.permutation(len(keys))[:200])
        p,y=map(np.stack,zip(*values))
        row=oracle_sample(atlas,p,y,rng,len(keys),len(old))
        record=old[atlas]
        row['old_interval']=record['null_sampling_interval']
        row['old_ok']=record['shuffle_consistent']
        assert np.isclose(row['observed_shuffle_ratio'],record['shuffle_ratio'],rtol=2e-6),(
            atlas,len(keys),row['observed_shuffle_ratio'],record['shuffle_ratio'])
        row['train_mask_edges']=check_real_inputs(data,keys[sample[0]],atlas,False)
        validation=next((k for k in data.validation if atlas in data.rows[k]['atlases']),None)
        if validation is not None:
            row['validation_mask_edges']=check_real_inputs(data,validation,atlas,True)
        atlas_reports.append(row)
        print(atlas,round(row['observed_shuffle_ratio'],5),row['shuffle_ok'],round(row['linear_oracle_ratio'],5),flush=True)
    for task in ('adhd','ucla','asd'):
        base=read(D/'eval/B11'/(task+'.private.json'))
        tg=read(D/'tg0-lw'/(task+'.private.json'))
        assert all(base[k]==tg[k] for k in ('keys','fold','y'))
        overlap=len(removed.intersection(base['keys']))
        checked.append(dict(task=task,n_before=len(base['keys']),n_after=len(base['keys'])-overlap,excluded_overlap=overlap))
    result=dict(atlases=atlas_reports, training_before=len(data.train),training_after=len(data.train)-len(removed),
                validation_n=len(data.validation), cohorts=checked, null_permutations=N_NULL, family_alpha=.05,
                old_shuffle_failures=sum(not r['old_ok'] for r in atlas_reports),
                target_shuffle=all(r['shuffle_ok'] for r in atlas_reports),
                linear_oracle=all(r['oracle_ok'] for r in atlas_reports),masked_zero=True)
    OUT.mkdir(exist_ok=True)
    tmp=OUT/'audit.tmp'
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    tmp.replace(OUT/'audit.json')


if __name__=='__main__':
    main()
