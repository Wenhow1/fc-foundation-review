"""Paired frozen deployment comparison, changing only the Power network input."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from run_seed_deployment import (base_logits, dataset, features, losses, one_fold,
                                 read, row_space, sha, store_run)


def route(logits, ranks, folds, counts):
    available=np.isfinite(logits)
    assert np.array_equal(available.sum(1),counts)
    ordered=np.argsort(ranks,axis=1,kind='stable')[folds]
    chosen=ordered[np.arange(len(folds)),np.argmax(np.take_along_axis(available,ordered,axis=1),axis=1)]
    return expit(logits[np.arange(len(folds)),chosen]),expit(np.nansum(logits,axis=1)/counts),chosen


def paired(delta,mask,folds,y,protocol):
    rng=np.random.default_rng(protocol['bootstrap_seed'])
    draws=np.zeros(protocol['bootstrap_draws'])
    for k in range(5):
        for label in (0,1):
            v=delta[mask&(folds==k)&(y==label)]
            if v.size:
                draws+=rng.choice(v,(len(draws),len(v)),replace=True).sum(1)/mask.sum()
    return {'n':int(mask.sum()),'gain':float(delta[mask].mean()),
            'interval':np.quantile(draws,[.025,.975]).tolist(),
            'loss_lower':int((delta[mask]>0).sum()),'loss_higher':int((delta[mask]<0).sum())}


def run(out,verify):
    base=out.parent
    rows,sources,protocol=dataset(out)
    cfg=read(out/'protocol.json')
    old=base/'seed_deployment_20261112'
    assert sha(old/'deployment_encoded.json')==cfg['prior_result_sha256']
    reference=read(old/'deployment_encoded.json')
    trajectory=base/'glasser_matched_epoch10_20261112'
    assert sha(trajectory/'hcp/epoch_010.pt')==cfg['checkpoint_sha256']
    table=base/'power_network_map_20261112/mapping.tsv'
    assert sha(table)==cfg['power_map_sha256']
    groups=torch.zeros(264,12)
    with table.open() as f:
        for i,r in enumerate(csv.DictReader(f,delimiter='\t')):
            assert int(r['row'])==i+1
            if int(r['network']):groups[i,int(r['network'])-1]=1
    assert groups.sum().item()==79
    inventory=read(base/'abide_fusion_people5_20261111/abide_people5.json')
    atlases=inventory['atlas_priority']
    folds=np.array([r['fold'] for r in rows]);y=np.array([r['y'] for r in rows])
    counts=np.array([len(r['views']) for r in rows])
    has=np.array(['Power264' in r['views'] for r in rows])
    partial=(counts>=2)&(counts<=4)
    assert partial.sum()==570 and (counts==1).sum()==30
    inner_fold=np.full((5,len(rows)),-1)
    for k in range(5):
        train=np.flatnonzero(folds!=k)
        for j,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(train,y[train])):
            inner_fold[k,train[val]]=j
    logits=np.full((len(rows),5),np.nan)
    ranks=np.empty((5,5))
    for j in [*range(5),atlases.index('Power264')]:
        atlas=atlases[j]
        # Only the final pass changes the Power feature extractor.
        mapped=np.isfinite(logits[:,j]).any()
        ids=np.array([i for i,r in enumerate(rows) if atlas in r['views']])
        x=features(base,[rows[i] for i in ids],sources,trajectory,10,atlas,inventory['nodes'][j],False,
                   power_groups=groups if mapped else None)
        for k in range(5):
            tr,te=np.flatnonzero(folds[ids]!=k),np.flatnonzero(folds[ids]==k)
            fi=inner_fold[k,ids[tr]]
            inner=[(np.flatnonzero(fi!=v),np.flatnonzero(fi==v)) for v in range(5)]
            z,_,info=one_fold(x,y[ids[tr]],tr,te,inner,protocol['C_grid'])
            logits[ids[te],j]=z
            oof=np.empty(len(tr))
            for it,iv in inner:
                a,b=row_space(x,tr[it],tr[iv])
                oof[iv]=base_logits(a,y[ids[tr[it]]],b,info['C'])
            complete=counts[ids[tr]]==5
            ranks[k,j]=np.mean((np.logaddexp(0,oof)-y[ids[tr]]*oof)[complete])
        if j==4 and not mapped:
            old_single,old_fusion,old_choice=route(logits,ranks,folds,counts)
            np.testing.assert_array_equal(ranks,reference['inner_loss_rankings'])
            with np.load(old/'deployment_encoded.private.npz') as saved:
                np.testing.assert_array_equal(old_single,saved['single'])
                np.testing.assert_array_equal(old_fusion,saved['fusion'])
        print('fit',atlas,'mapped',mapped,flush=True)
    single,fusion,choice=route(logits,ranks,folds,counts)
    np.testing.assert_array_equal(single[~has],old_single[~has])
    np.testing.assert_array_equal(fusion[~has],old_fusion[~has])
    np.testing.assert_array_equal(single[counts==1],fusion[counts==1])
    result={'protocol_sha256':sha(out/'protocol.json'),'code_sha256':sha(Path(__file__)),
            'no_power_bitwise_equal':True,'singleton_bitwise_equal':True,
            'n_no_power_all':int((~has).sum()),'n_singleton':int((counts==1).sum()),'groups':{}}
    for name,mask in [('570',partial),('has_Power',partial&has),('no_Power',partial&~has)]:
        a,b,c,d=[losses(y,p) for p in (old_single,old_fusion,single,fusion)]
        result['groups'][name]={'n':int(mask.sum()),'means':dict(zip(('old_single','old_fusion','new_single','new_fusion'),
            [float(v[mask].mean()) for v in (a,b,c,d)])), 'old_minus_new_fusion':paired(b-d,mask,folds,y,protocol),
            'new_single_minus_fusion':paired(c-d,mask,folds,y,protocol),
            'changed_single_choice':int(((choice!=old_choice)&mask).sum())}
    store_run(out,'power_deployment',result,{'single':single,'fusion':fusion,'choice':choice},verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path);parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();run(args.out.resolve(),args.verify)
