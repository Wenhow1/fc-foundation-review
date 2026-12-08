"""Epoch-10 HCP endpoint with paired frozen PCA and shared person-level resamples."""
from pathlib import Path

import numpy as np
import torch

from gps_baseline_v1 import (ARMS, BASE, ROOT, atomic_json, coordinates, dev_data,
                             make_mask, model_for, predict, prepare_graph, read, sha)

NAMES = ('mean', 'PCA', *ARMS)
PAIRS = [('A2','A3'), ('A2','A1')] + [(a,'A0') for a in ARMS[1:]] + [(a,'PCA') for a in ARMS]


def load_model(arm, epoch):
    ck = torch.load(Path(arm)/f'epoch_{epoch:03}.pt', map_location='cpu', weights_only=False)
    assert (ck['arm'], ck['epoch'], ck['freeze']) == (arm,epoch,sha(ROOT/'freeze.json'))
    model = model_for(arm)
    model.load_state_dict(ck['model'])
    return model.eval().requires_grad_(False), ck.get('history')


def paired_table(errors, draws):
    mse = errors.mean(axis=0)
    e = 100*(1-mse/mse[:1])
    sample = errors[draws].mean(axis=1)
    boot = 100*(1-sample/sample[:,:1])
    comparisons = {}
    for left,right in PAIRS:
        a,b = NAMES.index(left),NAMES.index(right)
        quantiles = np.quantile(boot[:,a]-boot[:,b], [.025,.975], axis=0)
        comparisons[left+'-'+right] = np.stack([e[a]-e[b], *quantiles],axis=-1).tolist()
    return {'E_percent':dict(zip(NAMES,e.tolist())), 'paired_pp':comparisons}


@torch.inference_mode()
def run():
    cache = dev_data()
    val, second = cache['validation'],cache['second']
    with np.load(BASE/'line_a_20261116/anchors.private.npz') as f:
        errors = np.empty((72,5,len(NAMES),2))
        errors[:,:,0,:],errors[:,:,1,:] = f['mean'],f['pca']
    tables = coordinates(ROOT)
    models = {}
    history = None
    for arm in ARMS:
        model, trace = load_model(arm,10)
        assert len(trace)==10 and all(row['updates']==1668 for row in trace)
        if history is not None:
            assert trace == history
        models[arm],history = model,trace
    sizes = [len(v['fc']) for v in val[0]['views']]
    atlas_ids = [v['atlas_id'] for v in val[0]['views']]
    variances = np.empty((72,5,20))
    for i,(r1,r2) in enumerate(zip(val,second)):
        assert r1['subject_key']==r2['subject_key']
        for j,(view,v2) in enumerate(zip(r1['views'],r2['views'])):
            fc = view['fc']
            assert view['atlas_id']==atlas_ids[j]==v2['atlas_id'] and len(fc)==sizes[j]
            mask = make_mask(r1,view,'validation',0)
            ij = mask.triu(1).nonzero().T
            for k,arm in enumerate(ARMS,2):
                g = prepare_graph(fc,mask,tables[r1['subject_key'][0],len(fc)],arm)
                y = predict(models[arm],g,ij).double()
                for t,target in enumerate((fc,v2['fc'])):
                    errors[i,j,k,t]=(y-target[tuple(ij)].double()).square().mean().item()
                if arm=='A4':
                    variances[i,j]=g.pe.double().var(0,unbiased=False).numpy()
    assert np.isfinite(errors).all() and np.isfinite(variances).all()
    path = ROOT/'hcp_errors.private.npy'
    np.save(path,errors)
    draws = np.random.default_rng(11).integers(0,72,(10000,72))
    overall = paired_table(errors.mean(1),draws)
    np.testing.assert_array_equal(np.round(overall['E_percent']['PCA'],2),[61.86,21.76])
    true_gate = overall['paired_pp']['A2-A3'][1][1] > 0
    gap = overall['paired_pp']['A2-A1'][1][0]
    chosen = 'A0' if not true_gate else ('A2' if abs(gap)<.5 or gap>0 else 'A1')
    atomic_json(ROOT/'hcp_result.json',{
        'endpoint_order':['REST1','REST2'], 'interval_order':['estimate','lower95','upper95'],
        'n':72, 'overall':overall,'atlas':{str(n):paired_table(errors[:,j],draws) for j,n in enumerate(sizes)},
        'rwse_node_variance':{'overall':variances.mean((0,1)).tolist(),
                             **{str(n):variances[:,j].mean(0).tolist() for j,n in enumerate(sizes)}},
        'gate_pass':bool(true_gate),'selected':chosen,'common_epoch_trace':history,
        'errors_sha256':sha(path),'checkpoint_sha256':{a:sha(Path(a)/'epoch_010.pt') for a in ARMS}})


if __name__=='__main__':
    run()
