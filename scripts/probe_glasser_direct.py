"""Paired Glasser probes on ROI x network means, without an encoder forward pass."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from abide_stage_probes import fingerprint, source_matrix
from classify_abide_people5 import fit, fold_metrics, paired_interval, summarize
from encode_abide_people5 import csv_rows
from fcfoundation.network_features import augmented_graph, membership


def read(path):
    return json.loads(path.read_text())


def evaluate(root, out, verify):
    parents = {'true': root/'glasser_network_input_20261111', 'random': root/'glasser_shuffled_groups_20261111'}
    results = {k: read(p/'result.json') for k,p in parents.items()}
    cfg = results['true']['config']
    random_cfg = results['random']['config']
    assert random_cfg['random_seed'] == 314159
    for field in ('C','threshold','bootstrap_draws','bootstrap_seed','split_sha256'):
        assert cfg[field] == random_cfg[field]
    run = root/'abide_fusion_people5_20261111'
    split = run/'folds.private.json'
    assert fingerprint(split) == cfg['split_sha256']
    rows = [row for row in read(split) if len(row['views']) == 5]
    ids = [row['id'] for row in rows]
    y = np.array([row['y'] for row in rows])
    fold = np.array([row['fold'] for row in rows])
    sig = hashlib.sha256(json.dumps(list(zip(ids, fold.tolist()))).encode()).hexdigest()
    assert len(set(ids)) == len(rows) == 436 and y.sum() == 206
    assert all(r['fold_subject_hash'] == sig and r['ABIDE_order']=='canonical' for r in results.values())
    index = root/'abide_person_inventory_20261111/usable_views.private.csv'
    assert fingerprint(index) == read(run/'freeze.json')['view_index']
    sources = {row['SUB_ID']:row for row in csv_rows(index) if row['atlas']=='Glasser360'}
    group = {}
    predictions = {}
    for label, parent in parents.items():
        file = parent/'configs/glasser_cabnp/cortical_rows.tsv'
        assert fingerprint(file) == results[label]['memberships_hash']
        group[label] = membership(file,'ABIDE_row_1based',360)
        with np.load(parent/'abide.oof.private.npz') as saved:
            predictions[label+'_encoded'] = saved['ordered_CABNP']
            if 'raw_FC' in predictions:
                np.testing.assert_array_equal(predictions['raw_FC'], saved['raw'])
            else:
                predictions['raw_FC'] = saved['raw']
    torch.set_num_threads(1)
    feature = {k:np.empty((len(rows),360,12),np.float32) for k in group}
    banks = {}
    upper = np.triu_indices(360,1)
    with np.load(run/'stage_probe_436/Glasser360.features.private.npz') as old:
        assert str(old['roster_hash']) == sig
        raw_reference = old['raw']
    for i,person in enumerate(ids):
        fc = source_matrix(sources[person],360,banks)
        np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)),raw_reference[i])
        t = torch.from_numpy(fc)
        for name, g in group.items():
            # Reuse precisely the 12 input channels used in the trained arm. No model is constructed.
            x = augmented_graph(t, torch.zeros_like(t,dtype=torch.bool), g).x[:,5:]
            feature[name][i] = x.numpy()
            if i==0:
                offdiag=fc.astype(float)
                np.fill_diagonal(offdiag,0)
                membership_array=g.numpy()
                expected=(offdiag@membership_array)/(membership_array.sum(0)-membership_array)
                np.testing.assert_allclose(x.numpy(),expected,atol=1e-6,rtol=1e-5)
    for name,x in feature.items():
        assert np.isfinite(x).all()
        predictions[name+'_direct'] = fit(x.reshape(1,len(rows),4320).astype(float),y,fold,cfg['C'])
    scores={k:fold_metrics(p,y,fold,cfg['threshold']) for k,p in predictions.items()}
    for name in group:
        assert summarize(scores[name+'_encoded'].mean(axis=(0,1)))==results[name]['score']['ordered_CABNP']['mean']
    paired={}
    for left,right in [('true_encoded','true_direct'),('random_encoded','random_direct'),
                       ('true_direct','random_direct'),('true_direct','raw_FC'),('random_direct','raw_FC')]:
        differences=scores[left]-scores[right]
        paired[left+' minus '+right]={'mean':summarize(differences.mean(axis=(0,1))),
            'by_fold':differences[0].tolist(),
            'AUROC_interval':paired_interval(y,fold,predictions[left],predictions[right],cfg)}
    record={'n':len(rows),'ASD':int(y.sum()),'controls':int((1-y).sum()),'width':4320,
        'fold_subject_hash':sig,'group_hashes':{k:v['memberships_hash'] for k,v in results.items()},
        'random_seed':random_cfg['random_seed'],'feature_sha256':{k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in feature.items()},
        'classifier_C':cfg['C'],'threshold':cfg['threshold'],'paired_bootstrap_draws':cfg['bootstrap_draws'],
        'scores':{k:{'mean':summarize(v.mean(axis=(0,1))),'by_fold':v[0].tolist()} for k,v in scores.items()},
        'paired':paired,'source_sha256':fingerprint(Path(__file__))}
    if verify:
        assert record==read(out/'result.json')
        with np.load(out/'predictions.private.npz') as saved:
            for k,v in predictions.items():np.testing.assert_array_equal(saved[k],v)
    else:
        (out/'result.json').write_text(json.dumps(record,indent=2,allow_nan=False))
        np.savez(out/'predictions.private.npz',**predictions)
    print('verified' if verify else 'fit',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    evaluate(args.root.resolve(),args.out.resolve(),args.verify)
