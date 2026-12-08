"""Locate representation loss on the fixed complete-view ABIDE cohort, one atlas at a time."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from cache_stage3 import load_heads
from classify_abide_people5 import fit, fold_metrics, load_features, paired_interval, summarize
from encode_abide_people5 import csv_rows
from fcfoundation.data import validate_fc
from fcfoundation.model import SharedGPS, build_graph
from fcfoundation.training import seed_all


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_matrix(row, n, banks):
    from fcfoundation.paths import source_file
    path = str(source_file(row['path']))
    if row['row']:
        if path not in banks:
            banks[path] = np.load(path, mmap_mode='r', allow_pickle=False)
        arr = banks[path][int(row['row'])]
    else:
        arr = np.load(path, allow_pickle=False)
    if row['atlas'] == 'CC200':
        assert 'Fisher z' in row['format'] and arr.shape == (n*(n-1)//2,)
        upper = np.triu_indices(n,1)
        fc = np.eye(n,dtype=np.float32)
        fc[upper] = fc[(upper[1],upper[0])] = np.tanh(arr)
    else:
        assert row['format'] == 'Pearson r'
        fc = np.array(arr,dtype=np.float32,copy=True)
    validate_fc(fc,n)
    return fc


def run_atlas(run, out, atlas, verify):
    cfg = json.loads((out/'abide_436_stages.json').read_text())
    basecfg = json.loads((run/'abide_people5.json').read_text())
    freeze = json.loads((run/'freeze.json').read_text())
    split_path = run/'folds.private.json'
    assert fingerprint(split_path) == cfg['split_sha256'] == freeze['split_sha256']
    rows = json.loads(split_path.read_text())
    present,vectors,_,_ = load_features(run,rows,basecfg,cfg['split_sha256'])
    keep = present.all(1)
    people = [r for r,valid in zip(rows,keep) if valid]
    assert len(people) == len({r['id'] for r in people}) == cfg['n']
    atlas_index = cfg['atlas_order'].index(atlas)
    assert cfg['atlas_order'] == basecfg['atlas_priority']
    n = basecfg['nodes'][atlas_index]
    y = np.array([r['y'] for r in people])
    folds = np.array([r['fold'] for r in people])
    assert y.sum()==206
    ordered_ids = [r['id'] for r in people]
    roster_hash = hashlib.sha256(json.dumps(list(zip(ordered_ids,folds.tolist()))).encode()).hexdigest()
    feature_path = out/f'{atlas}.features.private.npz'
    projected = vectors[:,keep,atlas_index]
    index = run.parent/'abide_person_inventory_20261111/usable_views.private.csv'
    assert fingerprint(index) == freeze['view_index']
    source = {r['SUB_ID']:r for r in csv_rows(index) if r['atlas']==atlas}
    if verify:
        with np.load(feature_path) as cache:
            assert str(cache['roster_hash']) == roster_hash
            raw,mean = cache['raw'],cache['mean']
    else:
        seed_all(11)
        stages = json.loads((run/'stage3_fusion.json').read_text())
        base = run.parent/'stage1_scale_20261111/run'
        weight = base/'last.pt'
        assert fingerprint(weight) == freeze['weights']
        model = SharedGPS(**json.loads((base/'protocol.json').read_text())['config']['model'])
        model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=False)['model'])
        model.eval().requires_grad_(False)
        heads = load_heads(run.parent/'stage2_pooling_20261111',stages)
        upper = np.triu_indices(n,1)
        raw = np.empty((len(people),len(upper[0])),np.float32)
        mean = np.empty((len(people),32),np.float32)
        banks = {}
        with torch.inference_mode():
            for i,key in enumerate(ordered_ids):
                fc = source_matrix(source[key],n,banks)
                raw[i] = np.arctanh(np.clip(fc[upper],-0.999999,0.999999))
                t = torch.from_numpy(fc)
                graph = Batch.from_data_list([build_graph(t,torch.zeros_like(t,dtype=torch.bool))])
                nodes = model.encode(graph)
                mean[i] = nodes.mean(0).numpy()
                computed = np.stack([heads[s]([nodes.unsqueeze(0)])[0,0].numpy() for s in cfg['readout_seeds']])
                np.testing.assert_allclose(computed,projected[:,i],rtol=1e-6,atol=1e-7)
        np.savez(feature_path, raw=raw, mean=mean, roster_hash=roster_hash)
    assert np.isfinite(raw).all() and np.isfinite(mean).all()
    inputs = {'raw':raw.astype(float)[None], 'node_mean':mean.astype(float)[None], 'attention_projection':projected}
    pred = {name:fit(x,y,folds,cfg['C']) for name,x in inputs.items()}
    with np.load(run/'probes.private.npz') as previous:
        np.testing.assert_allclose(pred['attention_projection'],previous['all_five_'+atlas],rtol=0,atol=1e-7)
    metrics = {arm:fold_metrics(v,y,folds,cfg['threshold']) for arm,v in pred.items()}
    pairs = {}
    for left,right in [('node_mean','raw'),('attention_projection','node_mean'),('attention_projection','raw')]:
        l,r = np.broadcast_arrays(pred[left],pred[right])
        delta = metrics[left]-metrics[right]
        pairs[left+' minus '+right] = {'mean':summarize(delta.mean(axis=(0,1))),
            'by_fold':delta.mean(0).tolist(), 'AUROC_interval':paired_interval(y,folds,l,r,cfg)}
    report = {'atlas':atlas,'people':len(people),'ASD':int(y.sum()),'subject_fold_fingerprint':roster_hash,
        'source_versions':dict(Counter(source[i]['source'] for i in ordered_ids)), 'input_widths':[raw.shape[1],32,32],
        'scores':{k:{'mean':summarize(v.mean(axis=(0,1))),'by_fold':v.mean(0).tolist(),
                     'by_readout':v.mean(1).tolist()} for k,v in metrics.items()}, 'differences':pairs}
    dest=out/f'{atlas}.json'
    prediction_path=out/f'{atlas}.oof.private.npz'
    if verify:
        assert json.loads(dest.read_text())==report
        with np.load(prediction_path) as prior:
            for k,v in pred.items():
                np.testing.assert_array_equal(v,prior[k])
    else:
        np.savez(prediction_path,**pred)
        dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(atlas,'verified' if verify else 'fit',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('atlas')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run_atlas(args.run.resolve(), args.out.resolve(), args.atlas, args.verify)
