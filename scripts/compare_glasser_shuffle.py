"""Pair archived ABIDE OOF predictions and verify matched budgets and permutation provenance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from classify_abide_people5 import fold_metrics, paired_interval, summarize


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def map_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def compare(real, shuffled):
    root=real.parent
    assert shuffled.parent==root
    table=Path('configs/glasser_cabnp/cortical_rows.tsv')
    protocol=read_json(shuffled/'configs/glasser_cabnp/experiment.json')
    a,b=map_rows(real/table),map_rows(shuffled/table)
    for x,z in zip(a,b,strict=True):
        assert all(x[k]==z[k] for k in ('ROI','ABIDE_row_1based','HCP_row_1based','volume_key'))
    g=np.array([int(x['network_1based']) for x in a])
    q=np.array([int(x['network_1based']) for x in b])
    np.testing.assert_array_equal(np.random.Generator(np.random.PCG64(protocol['random_seed'])).permutation(g),q)
    np.testing.assert_array_equal(np.bincount(g,minlength=13),np.bincount(q,minlength=13))
    assert sha(real/table)==protocol['real_mapping_sha256'] and sha(shuffled/table)==protocol['shuffled_mapping_sha256']
    context=[read_json(d/'hcp/context.json') for d in (real,shuffled)]
    for k in ('config','train_data_sha256','validation_data_sha256'):
        assert context[0][k]==context[1][k]
    assert context[0]['provenance']['source_hashes']==context[1]['provenance']['source_hashes']
    results=[read_json(d/'result.json') for d in (real,shuffled)]
    for k in ('fold_subject_hash','prior_weight_hash','hcp_validation_mask','hcp_epoch','hcp_steps'):
        assert results[0][k]==results[1][k]
    foldfile=root/'abide_fusion_people5_20261111/folds.private.json'
    assert sha(foldfile)==protocol['split_sha256']
    roster=[r for r in read_json(foldfile) if len(r['views'])==5]
    folds=np.array([r['fold'] for r in roster])
    y=np.array([r['y'] for r in roster])
    ids=[r['id'] for r in roster]
    assert len(set(ids))==436 and y.sum()==206
    assert hashlib.sha256(json.dumps(list(zip(ids,folds.tolist()))).encode()).hexdigest()==results[0]['fold_subject_hash']
    for script in ['scripts/train_glasser_network_input.py','scripts/probe_glasser_network_input.py','src/fcfoundation/network_features.py','src/fcfoundation/model.py','src/fcfoundation/training.py']:
        assert sha(real/script)==sha(shuffled/script)
    assert real.joinpath('probe.log').exists() or real.joinpath('primary.log').exists()
    assert 'verified' in (shuffled/'probe.log').read_text().splitlines()
    with np.load(real/'abide.oof.private.npz') as first, np.load(shuffled/'abide.oof.private.npz') as second:
        pred={'true':first['ordered_CABNP'],'random':second['ordered_CABNP'],
              'original':first['ordered_original'],'raw':first['raw'],
              'true_mean':first['mean_CABNP'],'random_mean':second['mean_CABNP']}
        for base in ('raw','ordered_original','mean_original'):
            np.testing.assert_array_equal(first[base],second[base])
    scores={k:fold_metrics(p,y,folds,protocol['threshold']) for k,p in pred.items()}
    for record,arm in zip(results,['true','random']):
        assert summarize(scores[arm].mean(axis=(0,1)))==record['score']['ordered_CABNP']['mean']
    paired={}
    for left,right in [('true','random'),('random','original'),('true','original'),('true_mean','random_mean')]:
        delta=scores[left]-scores[right]
        paired[left+'_minus_'+right]={'mean':summarize(delta.mean(axis=(0,1))),
            'by_fold':delta.mean(0).tolist(),
            'AUROC_interval':paired_interval(y,folds,pred[left],pred[right],protocol)}
    auc={k:v[0,:,0].mean() for k,v in scores.items()}
    return {'seed':protocol['random_seed'],'n':len(y),'ASD':int(y.sum()),'group_sizes':protocol['group_sizes'],
        'unchanged_assignments':int((q==g).sum()),'primary':'ordered', 'shuffled_maps':1,
        'fold_subject_hash':results[0]['fold_subject_hash'],'hcp_updates':results[0]['hcp_steps'],
        'true_random_checkpoint_hashes':[r['training_hash'] for r in results],
        'true_random_mapping_hashes':[sha(real/table),sha(shuffled/table)],
        'hcp_validation_MSE':[r['hcp_validation_MSE'][1] for r in results],
        'scores':{k:{'mean':summarize(v.mean(axis=(0,1))),'by_fold':v[0].tolist()} for k,v in scores.items()},
        'paired':paired, 'random_gain_as_fraction_of_true_gain':float((auc['random']-auc['original'])/(auc['true']-auc['original'])),
        'interval_scope':'paired stratified resampling of people within the five frozen held-out folds; conditional on this single fixed permutation and fitted models'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('real',type=Path)
    p.add_argument('shuffled',type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.real.resolve(),a.shuffled.resolve()),indent=2,allow_nan=False))
