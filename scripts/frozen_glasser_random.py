"""Frozen active-channel random encoders, with paired archived HCP and linear baselines."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from abide_stage_probes import fingerprint, source_matrix
from classify_abide_people5 import fit, fold_metrics, paired_interval, summarize
from encode_abide_people5 import csv_rows
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import seed_all


def read(path):
    return json.loads(path.read_text())


def model_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def cohort(root, protocol):
    run=root/'abide_fusion_people5_20261111'
    split=run/'folds.private.json'
    assert fingerprint(split)==protocol['split_sha256']
    people=[r for r in read(split) if len(r['views'])==5]
    ids=[r['id'] for r in people]
    y=np.array([r['y'] for r in people])
    folds=np.array([r['fold'] for r in people])
    assert len(set(ids))==len(ids)==436 and y.sum()==206
    sig=hashlib.sha256(json.dumps(list(zip(ids,folds.tolist()))).encode()).hexdigest()
    parents={'true':root/'glasser_network_input_20261111','random':root/'glasser_shuffled_groups_20261111'}
    for p in parents.values():
        result=read(p/'result.json')
        assert result['fold_subject_hash']==sig and result['ABIDE_order']=='canonical'
        for key in ('threshold','bootstrap_draws','bootstrap_seed'):
            assert result['config'][key]==protocol[key]
        assert result['config']['C']==protocol['classifier_C']
    return run, parents, ids, y, folds, sig


def one_seed(out, protocol, seed, verify):
    root=out.parent
    run, parents, ids,y,folds,sig=cohort(root,protocol)
    seed_all(seed)
    arch=read(root/'stage1_scale_20261111/run/protocol.json')['config']['model']
    model=NetworkGPS(**arch).eval().requires_grad_(False)
    assert model.input.in_features==17 and not model.input.weight[:,5:].any()
    bound=1/np.sqrt(model.input.in_features)
    with torch.no_grad():
        model.input.weight[:,5:].uniform_(-bound,bound)
    assert (model.input.weight[:,5:].norm(dim=0)>0).all() and not any(p.requires_grad for p in model.parameters())
    digest=model_hash(model)
    index=root/'abide_person_inventory_20261111/usable_views.private.csv'
    assert fingerprint(index)==read(run/'freeze.json')['view_index']
    sources={r['SUB_ID']:r for r in csv_rows(index) if r['atlas']=='Glasser360'}
    membership_table={}
    hashes={}
    for name,p in parents.items():
        t=p/'configs/glasser_cabnp/cortical_rows.tsv'
        hashes[name]=fingerprint(t)
        assert hashes[name]==read(p/'result.json')['memberships_hash']
        membership_table[name]=membership(t,'ABIDE_row_1based',360)
    assert hashes['true']!=hashes['random']
    features={k:np.empty((436,360,32),np.float32) for k in parents}
    effects={}
    banks={}
    mask=torch.zeros(360,360,dtype=torch.bool)
    with torch.inference_mode():
        for i,subject in enumerate(ids):
            fc=torch.from_numpy(source_matrix(sources[subject],360,banks))
            for k,groups in membership_table.items():
                batch=Batch.from_data_list([augmented_graph(fc,mask,groups)])
                h=model.encode(batch)
                features[k][i]=h.numpy()
                if i==0:
                    sensitivity=[]
                    for j in range(5,17):
                        saved=batch.x[:,j].clone()
                        batch.x[:,j]=0
                        sensitivity.append(float((h-model.encode(batch)).abs().max()))
                        batch.x[:,j]=saved
                    assert min(sensitivity)>1e-7
                    effects[k]=sensitivity
    assert model_hash(model)==digest
    predictions={}
    feature_hashes={}
    for k,x in features.items():
        assert np.isfinite(x).all()
        feature_hashes[k]=hashlib.sha256(x.tobytes()).hexdigest()
        predictions[k]=fit(x.reshape(1,436,-1).astype(float),y,folds,protocol['classifier_C'])[0]
    record={'seed':seed,'fold_subject_hash':sig,'before_after_model_hash':digest,
            'membership_hashes':hashes,'feature_hashes':feature_hashes,'input_column_sensitivity':effects}
    score_file=out/f'seed_{seed}.json'
    archive=out/f'seed_{seed}.private.npz'
    if verify:
        assert read(score_file)==record
        with np.load(archive) as a:
            for k,v in predictions.items():np.testing.assert_array_equal(a[k],v)
    else:
        score_file.write_text(json.dumps(record,indent=2))
        np.savez(archive,**predictions)
    print(seed,'verified' if verify else 'fit',flush=True)


def report(out, cfg):
    run,parents,ids,y,folds,sig=cohort(out.parent,cfg)
    status=(out/'run.log').read_text().splitlines()
    assert all(f'{s} verified' in status for s in cfg['seeds'])
    seeds=[read(out/f'seed_{s}.json') for s in cfg['seeds']]
    assert all(s['fold_subject_hash']==sig for s in seeds)
    assert len({s['before_after_model_hash'] for s in seeds})==len(seeds)
    answers={}
    direct=out.parent/'glasser_direct_436_20261111'
    assert read(direct/'result.json')['fold_subject_hash']==sig
    for name,folder in parents.items():
        with np.load(folder/'abide.oof.private.npz') as a:
            trained=a['ordered_CABNP']
        with np.load(direct/'predictions.private.npz') as a:
            linear=a[name+'_direct']
        random_list=[]
        for seed in cfg['seeds']:
            with np.load(out/f'seed_{seed}.private.npz') as a:
                random_list.append(a[name])
        rand=np.stack(random_list)
        score={k:fold_metrics(p,y,folds,cfg['threshold']) for k,p in
               [('trained',trained),('random',rand),('linear',linear)]}
        actual=summarize(score['trained'].mean(axis=(0,1)))
        assert actual==read(folder/'result.json')['score']['ordered_CABNP']['mean']
        assert summarize(score['linear'].mean(axis=(0,1)))==read(direct/'result.json')['scores'][name+'_direct']['mean']
        delta=score['trained']-score['random']
        answers[name]={'pretrained':actual,'random_mean':summarize(score['random'].mean(axis=(0,1))),
                       'direct':summarize(score['linear'].mean(axis=(0,1))),
                       'random_by_seed':[summarize(v.mean(0)) for v in score['random']],
                       'paired_difference_by_seed':[summarize(v.mean(0)) for v in delta],
                       'paired_difference_by_fold':[summarize(v) for v in delta.mean(0)],
                       'paired_difference':summarize(delta.mean(axis=(0,1))),
                       'paired_AUROC_interval':paired_interval(y,folds,np.repeat(trained,len(seeds),axis=0),rand,cfg),
                       'fold_metrics':{k:v.tolist() for k,v in score.items()}}
    return {'subjects':len(ids),'ASD':int(y.sum()),'config':cfg,'seed_checks':seeds,'groups':answers,
            'encoder_source_sha256':fingerprint(Path(__file__)),'linear_probe_source_sha256':fingerprint(run/'classify_abide_people5.py')}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    out=args.out.resolve()
    cfg=read(out/'glasser_frozen_random.json')
    if args.seed is None:
        print(json.dumps(report(out,cfg),indent=2,allow_nan=False))
    else:
        assert args.seed in cfg['seeds']
        one_seed(out,cfg,args.seed,args.verify)
