"""Compare ROI-major frozen node vectors with matched raw FC and node-mean probes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from abide_stage_probes import fingerprint, source_matrix
from classify_abide_people5 import fit, fold_metrics, paired_interval, summarize
from encode_abide_people5 import csv_rows
from fcfoundation.model import SharedGPS, build_graph
from fcfoundation.training import seed_all


def probe(run, out, atlas, verify):
    prior = run/'stage_probe_436'
    cfg = json.loads((prior/'abide_436_stages.json').read_text())
    freeze = json.loads((run/'freeze.json').read_text())
    roster = run/'folds.private.json'
    assert fingerprint(roster)==cfg['split_sha256']==freeze['split_sha256']
    people = [p for p in json.loads(roster.read_text()) if set(p['views'])==set(cfg['atlas_order'])]
    ids = [p['id'] for p in people]
    y = np.array([p['y'] for p in people])
    folds = np.array([p['fold'] for p in people])
    assert len(set(ids))==len(people)==436 and y.sum()==206
    n = {'Glasser360':360,'CC200':200}[atlas]
    cache_path = out/f'{atlas}.nodes.private.npy'
    with np.load(prior/f'{atlas}.features.private.npz') as prev:
        means = prev['mean']
        import hashlib
        sig = hashlib.sha256(json.dumps(list(zip(ids,folds.tolist()))).encode()).hexdigest()
        assert str(prev['roster_hash'])==sig
    if verify:
        ordered = np.load(cache_path,allow_pickle=False)
    else:
        seed_all(11)
        base = run.parent/'stage1_scale_20261111/run'
        assert fingerprint(base/'last.pt')==freeze['weights']
        index=run.parent/'abide_person_inventory_20261111/usable_views.private.csv'
        assert fingerprint(index)==freeze['view_index']
        sources={r['SUB_ID']:r for r in csv_rows(index) if r['atlas']==atlas}
        model=SharedGPS(**json.loads((base/'protocol.json').read_text())['config']['model'])
        model.load_state_dict(torch.load(base/'last.pt',map_location='cpu',weights_only=False)['model'])
        model.eval().requires_grad_(False)
        ordered=np.empty((len(ids),n,32),np.float32)
        banks={}
        with torch.inference_mode():
            for i,subject in enumerate(ids):
                t=torch.from_numpy(source_matrix(sources[subject],n,banks))
                g=Batch.from_data_list([build_graph(t,torch.zeros_like(t,dtype=torch.bool))])
                h=model.encode(g)
                np.testing.assert_array_equal(h.mean(0).numpy(),means[i])
                ordered[i]=h.numpy()
        np.save(cache_path,ordered)
    assert ordered.shape==(436,n,32) and np.isfinite(ordered).all()
    ordered_pred=fit(ordered.reshape(1,len(ids),n*32).astype(float),y,folds,cfg['C'])
    with np.load(prior/f'{atlas}.oof.private.npz') as archive:
        pred={'raw':archive['raw'],'node_mean':archive['node_mean'],'ordered':ordered_pred}
    scores={k:fold_metrics(v,y,folds,cfg['threshold']) for k,v in pred.items()}
    ref=json.loads((prior/f'{atlas}.json').read_text())
    for k in ('raw','node_mean'):
        assert summarize(scores[k].mean(axis=(0,1)))==ref['scores'][k]['mean']
    delta={}
    for baseline in ('raw','node_mean'):
        diff=scores['ordered']-scores[baseline]
        delta[baseline]={'mean':summarize(diff.mean(axis=(0,1))),'by_fold':diff.mean(0).tolist(),
                         'AUROC_interval':paired_interval(y,folds,pred['ordered'],pred[baseline],cfg)}
    raw,mean,flat=[scores[k][:,:,0].mean() for k in ('raw','node_mean','ordered')]
    result={'atlas':atlas,'n':len(ids),'ASD':int(y.sum()),'width':n*32,'subject_fold_sha256':sig,
            'parent_split_sha256':freeze['split_sha256'],'weights_sha256':freeze['weights'],
            'cache_sha256':fingerprint(cache_path),'source_sha256':fingerprint(Path(__file__)),
            'C':cfg['C'],'scores':{k:{'mean':summarize(v.mean(axis=(0,1))),'folds':v.mean(0).tolist()} for k,v in scores.items()},
            'ordered_minus':delta,'fraction_AUROC_gap_recovered':(flat-mean)/(raw-mean)}
    path=out/f'{atlas}.json'
    if verify:
        assert result==json.loads(path.read_text())
        np.testing.assert_array_equal(ordered_pred,np.load(out/f'{atlas}.oof.private.npy'))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False))
        np.save(out/f'{atlas}.oof.private.npy',ordered_pred)
    print(atlas,'verified' if verify else 'fit',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('atlas',choices=['Glasser360','CC200'])
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    probe(a.run.resolve(),a.out.resolve(),a.atlas,a.verify)
