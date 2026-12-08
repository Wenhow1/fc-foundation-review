"""Fixed-fold Glasser seed replication and naturally missing ABIDE views."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch
from run_abide_encoded_pair import (NetworkGPS, augmented_graph, csv_rows, membership,
    outcome, paired_interval, read, seed_all, sha, source_matrix)
from run_abide_raw_pair import one_fold, row_space, base_logits
from verify_abide_raw_pair import concordance
from frozen_glasser_random import model_hash


def dataset(out):
    base = out.parent
    prior = base/'abide_fusion_people5_20261111'
    plan = read(out/'protocol.json')
    split = prior/'folds.private.json'
    assert sha(split)==plan['split']
    rows = read(split)
    assert len({r['id'] for r in rows})==len(rows)==1036
    index = base/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index)==read(prior/'freeze.json')['view_index']
    sources = {(r['atlas'],r['SUB_ID']):r for r in csv_rows(index)}
    raw = base/'abide_raw_glasser_power_436_20261112'
    assert sha(raw/'protocol.json')==read(raw/'result.json')['protocol_sha256']
    return rows,sources,read(raw/'protocol.json')


def features(base, rows, sources, trajectory, epoch, atlas, n, raw, power_groups=None):
    mapping = trajectory/'configs/glasser_cabnp/cortical_rows.tsv'
    cfg = read(trajectory/'configs/glasser_epoch10.json')
    assert sha(mapping)==cfg['mapping']
    if not raw:
        seed_all(cfg['seed'])
        ck=torch.load(trajectory/'hcp'/f'epoch_{epoch:03d}.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==epoch
        model=NetworkGPS(**read(base/'stage1_scale_20261111/run/context.json')['config']['model'])
        model.load_state_dict(ck['model'])
        model.eval().requires_grad_(False)
        if epoch==0:
            anchor=read(base/'glasser_frozen_random_436_20261111'/f"seed_{cfg['seed']}.json")
            assert model_hash(model)==anchor['before_after_model_hash']
        else:
            assert sum(h['optimizer_steps'] for h in ck['history'])==16680
    groups=membership(mapping,'ABIDE_row_1based',n) if atlas=='Glasser360' else None
    if power_groups is not None:
        assert atlas=='Power264' and not raw
        groups=power_groups
    upper=np.triu_indices(n,1)
    mask=torch.zeros(n,n,dtype=torch.bool)
    x=np.empty((len(rows),len(upper[0]) if raw else n*32),dtype=np.float32)
    banks={}
    with torch.inference_mode():
        for i,r in enumerate(rows):
            fc=source_matrix(sources[atlas,r['id']],n,banks)
            if raw:
                x[i]=np.arctanh(np.clip(fc[upper],-.999999,.999999))
            else:
                graph=augmented_graph(torch.from_numpy(fc),mask,groups)
                x[i]=model.encode(Batch.from_data_list([graph])).numpy().reshape(-1)
    assert np.isfinite(x).all()
    return x


def losses(y,p):
    return np.where(y==1,-np.log(p),-np.log1p(-p))


def store_run(out,name,result,arrays,verify):
    path=out/(name+'.json')
    cache=out/(name+'.private.npz')
    if verify:
        assert read(path)==result
        with np.load(cache) as saved:
            for key,v in arrays.items():
                np.testing.assert_array_equal(saved[key],v)
        (out/(name+'.verified.json')).write_text(json.dumps({'sha256':sha(path),'fresh_replay':True}))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        np.savez(cache,**arrays)


def main(out,mode,verify):
    base=out.parent
    rows,sources,protocol=dataset(out)
    seed_mode=mode.isdigit()
    seed=int(mode) if seed_mode else 11
    trajectory=base/('glasser_matched_epoch10_20261112' if seed==11 else f'glasser_rep_seed{seed}_20261112')
    inventory=read(base/'abide_fusion_people5_20261111/abide_people5.json')
    atlases=inventory['atlas_priority']
    nodes=dict(zip(atlases,inventory['nodes']))
    if seed_mode:
        rows=[r for r in rows if len(r['views'])==5]
        assert len(rows)==436
    y=np.array([r['y'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    counts=np.array([len(r['views']) for r in rows])
    # Exact historical inner folds for replication; shared person-level folds for deployment.
    inner_fold=np.full((5,len(rows)),-1)
    for k in range(5):
        tr=np.flatnonzero(folds!=k)
        for j,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(tr,y[tr])):
            inner_fold[k,tr[val]]=j
    encoded_scores={}
    metrics={}
    logits=np.full((len(rows),5),np.nan)
    ranking=np.full((5,5),np.nan)
    for atlas,epoch in ([('Glasser360',0),('Glasser360',10)] if seed_mode else [(a,10) for a in atlases]):
        ids=np.array([i for i,r in enumerate(rows) if atlas in r['views']])
        x=features(base,[rows[i] for i in ids],sources,trajectory,epoch,atlas,nodes[atlas],mode=='raw')
        scores=np.empty(len(ids))
        original=np.empty(len(ids))
        for k in range(5):
            tr,te=np.flatnonzero(folds[ids]!=k),np.flatnonzero(folds[ids]==k)
            fi=inner_fold[k,ids[tr]]
            inner=[(np.flatnonzero(fi!=j),np.flatnonzero(fi==j)) for j in range(5)]
            z,fixed,info=one_fold(x,y[ids[tr]],tr,te,inner,protocol['C_grid'])
            scores[te]=expit(z)
            original[te]=fixed
            if not seed_mode:
                j_atlas=atlases.index(atlas)
                logits[ids[te],j_atlas]=z
                oof=np.empty(len(tr))
                for it,iv in inner:
                    xx,zz=row_space(x,tr[it],tr[iv])
                    oof[iv]=base_logits(xx,y[ids[tr[it]]],zz,info['C'])
                sel=counts[ids[tr]]==5
                ranking[k,j_atlas]=np.mean((np.logaddexp(0,oof)-y[ids[tr]]*oof)[sel])
        if seed_mode:
            encoded_scores[str(epoch)]=scores
            metrics[str(epoch)]={'nested':outcome(scores,y,folds),'fixed_C1':outcome(original,y,folds),
                                  'checkpoint_sha256':sha(trajectory/'hcp'/f'epoch_{epoch:03d}.pt')}
        print('fitted',mode,atlas,epoch,flush=True)
    if seed_mode:
        a,b=encoded_scores['10'],encoded_scores['0']
        meta=csv_rows(Path('/data/data_repo/FC_dataset/ABIDE/meta/Phenotypic_V1_0b_preprocessed1.csv'))
        byid={int(v['SUB_ID']):v['SITE_ID'] for v in meta}
        site=np.array([byid[int(r['id'])] for r in rows])
        within=[]
        for k in range(5):
            summed=0.
            pairs=0
            for group in np.unique(site):
                loc=(folds==k)&(site==group)
                pos,neg=np.flatnonzero(loc&(y==1)),np.flatnonzero(loc&(y==0))
                diff=concordance(a,pos,neg)-concordance(b,pos,neg)
                summed+=diff.sum()
                pairs+=diff.size
            within.append(summed/pairs)
        result={'metrics':metrics,'delta':metrics['10']['nested']['AUROC']-metrics['0']['nested']['AUROC'],
                'ci':paired_interval(y,folds,a[None],b[None],protocol),'within_site_fold_delta':within}
        if seed==11:
            ref=read(base/'abide_power_stage_channels_20261112/results.json')['metrics']
            for e in ('0','10'):
                assert metrics[e]['nested']==ref['Glasser_on_'+e]
        store_run(out,'seed'+mode,result,encoded_scores,verify)
    else:
        usable=np.isfinite(logits)
        assert np.array_equal(usable.sum(1),counts)
        ordered=np.argsort(ranking,axis=1,kind='stable')[folds]
        chosen=ordered[np.arange(len(rows)),np.argmax(np.take_along_axis(usable,ordered,axis=1),axis=1)]
        single=expit(logits[np.arange(len(rows)),chosen])
        fused=expit(np.nansum(logits,axis=1)/counts)
        np.testing.assert_array_equal(single[counts==1],fused[counts==1])
        partial=(counts>=2)&(counts<=4)
        assert partial.sum()==570 and (counts==1).sum()==30
        diff=losses(y,single)-losses(y,fused)
        rng=np.random.default_rng(protocol['bootstrap_seed'])
        boot=np.zeros(protocol['bootstrap_draws'])
        for k in range(5):
            for label in (0,1):
                v=diff[partial&(folds==k)&(y==label)]
                boot+=rng.choice(v,(len(boot),len(v)),replace=True).sum(1)/partial.sum()
        def summary(mask):
            return {'n':int(mask.sum()),'single_loss':float(losses(y[mask],single[mask]).mean()),
                    'fusion_loss':float(losses(y[mask],fused[mask]).mean()),'gain':float(diff[mask].mean())}
        masks=['+'.join(sorted(r['views'])) for r in rows]
        result={'partial':summary(partial),'ci':np.quantile(boot,[.025,.975]).tolist(),
                'singleton_exact':True,'groups':{str(i):summary(counts==i) for i in range(1,6)},
                'combinations':{m:summary(np.array(masks)==m) for m in sorted(set(masks))},
                'inner_loss_rankings':ranking.tolist(),'atlas_order':atlases}
        store_run(out,'deployment_'+mode,result,{'single':single,'fusion':fused},verify)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('mode',choices=['11','23','37','raw','encoded'])
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    main(args.directory.resolve(),args.mode,args.verify)
