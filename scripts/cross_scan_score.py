"""Locked epoch-ten reconstruction and reference-only frozen probe endpoints."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from cross_scan_anchor import read,sha
from hcp_linear_probe import nuisance,fit_fold,metric
from fcfoundation.model import edge_mask
from fcfoundation.network_features import NetworkGPS,augmented_graph,membership
from fcfoundation.training import atomic_json,data_digest,masks_for,seed_for


def probes(base,cache,models):
    run=base/'downstream_anchor_20261111'
    prior=read(run/'receipt.json')
    for f in ('people.private.json','folds.private.json','downstream_hcp.json'):
        assert sha(run/f)==prior[f]
    people=read(run/'people.private.json')
    folds=read(run/'folds.private.json')
    cfg=read(run/'downstream_hcp.json')
    lookup={tuple(r['subject_key']):(part,r) for part in ('train','validation') for r in cache[part]}
    assert len(people)==len(lookup)==1740 and set(lookup)=={tuple(r[:2]) for r in people}
    features={(arm,m):[] for arm in models for m in ('full','half')}
    mask_hash=hashlib.sha256()
    with torch.inference_mode():
        for row in people:
            key=tuple(row[:2])
            part,r=lookup[key]
            fc,=[v['fc'] for v in r['views'] if v['atlas_id']==cfg['atlas']]
            half=edge_mask(fc,.5,seed_for(11,key,cfg['atlas'],part,int(part=='train')))
            mask_hash.update(half.numpy().tobytes())
            for m,mask in [('full',torch.zeros_like(half)),('half',half)]:
                graph=Batch.from_data_list([augmented_graph(fc.masked_fill(mask,0),mask,None)])
                for arm,model in models.items():
                    features[arm,m].append(model.encode(graph).mean(0).numpy())
    assert mask_hash.hexdigest()==prior['masks']
    results={}
    for name in ('A02_age','A02_sex','A01_cognition','A01_cognition_339'):
        cohort,task=name.split('_')[:2]
        ix=folds[name]['ix']
        rows=[people[i] for i in ix]
        cov=nuisance(rows,cohort,task)
        y=np.array([{'age':r[3],'sex':r[2]=='F','cognition':r[4]}[task] for r in rows],dtype=float)
        summary={'n':len(ix)}
        for (arm,m),values in features.items():
            x=np.asarray(values,dtype=float)[ix]
            scores=[]
            for rep in folds[name]['fold']:
                labels=np.asarray(rep)
                for f in range(cfg['folds']):
                    tr,te=np.flatnonzero(labels!=f),np.flatnonzero(labels==f)
                    obs,est=fit_fold(x,y,cov,tr,te,task,cfg,False)
                    scores.append(metric(obs,est,task))
            summary[arm+'_'+m]={k:float(np.mean([s[k] for s in scores])) for k in scores[0]}
        results[name]=summary
    return {'scores':results,'fold_sha256':prior['folds.private.json'],'mask_sha256':prior['masks']}


def score(base,out):
    freeze=read(out/'freeze.json')
    anchor=read(out/'anchor_receipt.json')
    assert anchor['errors_sha256']==sha(out/'anchors.private.npz')
    with np.load(out/'anchors.private.npz') as z:
        errors=dict(z)
    cache=torch.load(base/'stage4_ofat_20261111/fc.private.pt',weights_only=False,mmap=True)
    first,second=cache['validation'],cache['second']
    assert data_digest(first)==freeze['input_sha256']['validation_rest1'] and data_digest(second)==freeze['input_sha256']['validation_rest2']
    former=base/'glasser_matched_epoch10_20261112'
    cfg=read(former/'hcp/context.json')['config']
    groups=membership(former/'configs/glasser_cabnp/cortical_rows.tsv','HCP_row_1based',379)
    masks=masks_for(first,cfg,'validation')
    assert hashlib.sha256(b''.join(m.numpy().tobytes() for row in masks for m in row)).hexdigest()==freeze['mask_sha256']
    traces=[]
    hashes={}
    models={}
    for arm in ('cross','same'):
        path=out/arm/'epoch_010.pt'
        state=torch.load(path,weights_only=False)
        assert state['epoch']==10 and state['context']['freeze']==sha(out/'freeze.json')
        assert len(state['history'])==10 and all(r['steps']==1593 for r in state['history'])
        traces.append([(r['order_sha256'],r['masks_sha256']) for r in state['history']])
        hashes[arm]=sha(path)
        model=NetworkGPS(**cfg['model'])
        model.load_state_dict(state['model'])
        models[arm]=model.eval().requires_grad_(False)
        errors[arm]=np.empty((72,5,2))
    assert traces[0]==traces[1]
    with torch.inference_mode():
        for i,(a,b) in enumerate(zip(first,second)):
            for j,(v,w,m) in enumerate(zip(a['views'],b['views'],masks[i])):
                fc=v['fc']
                graph=augmented_graph(fc.masked_fill(m,0),m,groups if len(fc)==379 else None)
                use=torch.triu(m,diagonal=1)
                for arm,model in models.items():
                    pred=model([graph])[0][use].double()
                    errors[arm][i,j]=[float((target[use].double()-pred).square().mean()) for target in (fc,w['fc'])]
    for z in errors.values():
        assert np.isfinite(z).all()
    np.savez(out/'paired_mse.private.npz',**errors)
    indices=np.random.default_rng(freeze['bootstrap_seed']).integers(0,72,(10000,72))
    denom=errors['mean'].mean(axis=1)[indices].mean(axis=1)[:,1]
    deltas={}
    for arm in ('pca','s11_e10','same'):
        d=(errors[arm]-errors['cross']).mean(axis=1)[:,1]
        ci=np.percentile(100*d[indices].mean(axis=1)/denom,[2.5,97.5])
        deltas[arm]=[100*d.mean()/errors['mean'][:,:,1].mean(),*ci]
    overall={}
    atlas={}
    for arm,z in errors.items():
        mse=z.mean(axis=(0,1))
        overall[arm]={'mse':mse.tolist(),'E_pct':(100*(1-mse/errors['mean'].mean(axis=(0,1)))).tolist()}
        for j,v in enumerate(first[0]['views']):
            mse=z[:,j].mean(axis=0)
            atlas.setdefault(v['atlas_id'],{})[arm]={'mse':mse.tolist(),'E_pct':(100*(1-mse/errors['mean'][:,j].mean(axis=0))).tolist()}
    status='passed' if all(d[1]>0 for d in deltas.values()) else ('not_met' if any(d[0]<=0 for d in deltas.values()) else 'inconclusive')
    results={'order':['REST1','REST2'],'overall':overall,'per_atlas':atlas,'rest2_diff_pp_point_lo_hi':deltas,'decision':status,
             'epoch10_sha256':hashes,'private_mse_sha256':sha(out/'paired_mse.private.npz'),'matched_training_streams':True}
    atomic_json(out/'reconstruction.json',results)
    atomic_json(out/'probes.json',probes(base,cache,models))


if __name__=='__main__':
    torch.set_num_threads(1)
    score(*map(Path,sys.argv[1:]))
