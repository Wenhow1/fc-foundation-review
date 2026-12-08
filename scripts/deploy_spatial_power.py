"""Apply each previously locked spatial map to the natural missing-view deployment cohort."""
import argparse
import json
from pathlib import Path
import numpy as np
import run_abide_raw_pair as fitting
from retry_power_permutation import stable_base, stable_platt
from deployment_power_on import (dataset, features, losses, one_fold, read, route, row_space,
                                 sha, StratifiedKFold)
from score_power_spatial_null import provider


def run(out,action,shard,workers):
    base=out.parent
    rows,sources,protocol=dataset(out)
    cfg=read(out/'protocol.json')
    old=base/'seed_deployment_20261112'
    true=base/'deployment_power_on_20261112'
    spatial=base/'power_spatial_null_20261112'
    trajectory=base/'glasser_matched_epoch10_20261112'
    assert sha(trajectory/'hcp/epoch_010.pt')==cfg['checkpoint_sha256']
    assert sha(old/'deployment_encoded.json')==cfg['prior_result_sha256']
    assert sha(true/'power_deployment.json')==cfg['previous_true_sha256']
    assert sha(spatial/'spatial_maps.json')==cfg['maps_sha256']
    fitting.base_logits=stable_base
    fitting.platt=stable_platt
    inv=read(base/'abide_fusion_people5_20261111/abide_people5.json')
    atlases=inv['atlas_priority']
    folds=np.array([r['fold'] for r in rows])
    y=np.array([r['y'] for r in rows])
    counts=np.array([len(r['views']) for r in rows])
    has=np.array(['Power264' in r['views'] for r in rows])
    partial=(counts>=2)&(counts<=4)
    holders=has&partial
    assert holders.sum()==182 and (partial&~has).sum()==388
    with np.load(old/'deployment_encoded.private.npz') as f:
        oldsingle,oldfusion=f['single'],f['fusion']
    inner=np.full((5,len(y)),-1)
    for k in range(5):
        tr=np.flatnonzero(folds!=k)
        for j,(_,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(tr,y[tr])):
            inner[k,tr[v]]=j

    def fit_view(atlas,groups=None):
        j=atlases.index(atlas)
        ids=np.array([i for i,r in enumerate(rows) if atlas in r['views']])
        x=features(base,[rows[i] for i in ids],sources,trajectory,10,atlas,inv['nodes'][j],False,power_groups=groups)
        scores=np.full(len(y),np.nan)
        ranks=np.empty(5)
        for k in range(5):
            tr,te=np.flatnonzero(folds[ids]!=k),np.flatnonzero(folds[ids]==k)
            fi=inner[k,ids[tr]]
            inner_pairs=[(np.flatnonzero(fi!=j),np.flatnonzero(fi==j)) for j in range(5)]
            z,_,info=one_fold(x,y[ids[tr]],tr,te,inner_pairs,protocol['C_grid'])
            scores[ids[te]]=z
            oof=np.empty(len(tr))
            for it,iv in inner_pairs:
                a,b=row_space(x,tr[it],tr[iv])
                oof[iv]=stable_base(a,y[ids[tr[it]]],b,info['C'])
            complete=counts[ids[tr]]==5
            ranks[k]=np.mean((np.logaddexp(0,oof)-y[ids[tr]]*oof)[complete])
        return scores,ranks

    cache=out/'baseline.private.npz'
    if action=='baseline':
        logits=np.full((len(y),len(atlases)),np.nan)
        ranks=np.empty((5,len(atlases)))
        for j,atlas in enumerate(atlases):
            logits[:,j],ranks[:,j]=fit_view(atlas)
        single,fusion,_=route(logits,ranks,folds,counts)
        np.testing.assert_array_equal(single,oldsingle)
        np.testing.assert_array_equal(fusion,oldfusion)
        np.testing.assert_array_equal(ranks,read(old/'deployment_encoded.json')['inner_loss_rankings'])
        np.savez(cache,logits=logits,ranks=ranks)
        return
    bundle=read(spatial/'spatial_maps.json')
    seeds=[0]+sorted(map(int,bundle['maps']))
    assert len(seeds)==200
    if action=='report':
        records=[]
        for seed in seeds:
            record=read(out/f'map_{seed}.json')
            with np.load(out/f'map_{seed}.private.npz') as f:
                p=f['fusion']
                np.testing.assert_array_equal(p[~has],oldfusion[~has])
                np.testing.assert_array_equal(f['single'][~has],oldsingle[~has])
                loss=np.where(y,-np.log(p),-np.log1p(-p))
                delta=losses(y,oldfusion)-loss
                np.testing.assert_allclose(delta[holders].mean(),record['gain182'],atol=1e-14,rtol=0)
            records.append(record)
        assert len(set(r['map_sha256'] for r in records))==200
        scores=np.array([r['gain182'] for r in records[1:]])
        target=records[0]['gain182']
        assert target==read(true/'power_deployment.json')['groups']['has_Power']['old_minus_new_fusion']['gain']
        ge=int((scores>=target).sum())
        result={'true_gain':target,'rank':ge+1,'random_ge':ge,'ties':int((scores==target).sum()),'p':(1+ge)/200,
                'mean_random_gain':float(scores.mean()),'random_above_off':int((scores>0).sum()),
                'random_quantiles':np.quantile(scores,[0,.025,.5,.975,1]).tolist(),'n_maps':len(records),
                'no_power_388_all_equal':True,'replays':[0,seeds[1],seeds[-1]],'protocol_sha256':sha(out/'protocol.json'),
                'script_sha256':sha(Path(__file__)),'maps':records}
        assert (out/'replay.log').read_text().splitlines()[-1]=='replay complete'
        (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return
    with np.load(cache) as f:
        logits,ranks=f['logits'],f['ranks']
    import csv
    mapping=base/'power_network_map_20261112/mapping.tsv'
    assert sha(mapping)==cfg['power_map_sha256']
    with mapping.open() as f:labels=np.array([int(r['network']) for r in csv.DictReader(f,delimiter='\t')])
    make_groups=provider(spatial)
    j=atlases.index('Power264')
    for seed in ([0,seeds[1],seeds[-1]] if action=='replay' else seeds[shard::workers]):
        groups,digest=make_groups(labels,seed)
        logits[:,j],ranks[:,j]=fit_view('Power264',groups)
        single,fusion,_=route(logits,ranks,folds,counts)
        np.testing.assert_array_equal(single[~has],oldsingle[~has])
        np.testing.assert_array_equal(fusion[~has],oldfusion[~has])
        np.testing.assert_array_equal(single[counts==1],fusion[counts==1])
        if seed==0:
            with np.load(true/'power_deployment.private.npz') as f:
                np.testing.assert_array_equal(fusion,f['fusion'])
                np.testing.assert_array_equal(single,f['single'])
        delta=losses(y,oldfusion)-losses(y,fusion)
        rec={'seed':seed,'map_sha256':digest,'gain182':float(delta[holders].mean()),
             'fusion_loss182':float(losses(y,fusion)[holders].mean()),'gain570':float(delta[partial].mean())}
        target=out/f'map_{seed}.json'
        pred=out/f'map_{seed}.private.npz'
        if action=='replay':
            assert rec==read(target)
            with np.load(pred) as f:
                np.testing.assert_array_equal(single,f['single'])
                np.testing.assert_array_equal(fusion,f['fusion'])
        else:
            np.savez(pred,single=single,fusion=fusion)
            target.write_text(json.dumps(rec,allow_nan=False))
        print(seed,flush=True)
    if action=='replay':print('replay complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('action',choices=['baseline','fit','replay','report'])
    p.add_argument('shard',type=int,default=0,nargs='?');p.add_argument('workers',type=int,default=1,nargs='?')
    a=p.parse_args();run(a.out.resolve(),a.action,a.shard,a.workers)
