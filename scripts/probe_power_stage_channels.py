"""Compare encoding stages and inference-time channel ablation on locked ABIDE folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch

from run_abide_encoded_pair import (
    NetworkGPS, augmented_graph, cohort, csv_rows, membership, one_fold, outcome,
    paired_interval, read, seed_all, sha, source_matrix,
)


def run(directory, verify):
    root = directory.parent
    cfg = read(directory/'protocol.json')
    raw = root/'abide_raw_glasser_power_436_20261112'
    previous = root/'abide_encoded_pair_436_20261112'
    trajectory = root/'glasser_matched_epoch10_20261112'
    people, roster, prior = cohort(directory)
    assert roster == cfg['roster_sha256']
    assert sha(raw/'result.json') == cfg['raw_result_sha256']
    assert sha(previous/'result.json') == cfg['prior_encoded_result']
    assert sha(raw/'protocol.json') == cfg['raw_protocol_sha256']
    assert sha(Path(one_fold.__code__.co_filename)) == cfg['raw_fit_script_sha256']
    protocol = read(raw/'protocol.json')
    y = np.array([r['y'] for r in people])
    folds = np.array([r['fold'] for r in people])
    index = root/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index) == read(prior/'freeze.json')['view_index']
    sources = {(r['atlas'],r['SUB_ID']):r for r in csv_rows(index)}
    table = trajectory/'configs/glasser_cabnp/cortical_rows.tsv'
    assert sha(table) == cfg['mapping_sha256']
    groups = membership(table,'ABIDE_row_1based',360)
    scores = {}
    with np.load(raw/'predictions.private.npz') as saved:
        np.testing.assert_array_equal(saved['fold'],folds)
        np.testing.assert_array_equal(saved['y'],y)
        assert str(saved['roster_hash']) == roster
        scores['Power_raw'] = saved['Power']
        scores['Glasser_raw'] = saved['Glasser']
    seed_all(cfg['seed'])
    selections = {}
    for epoch in (0,10):
        checkpoint = trajectory/'hcp'/f'epoch_{epoch:03d}.pt'
        assert sha(checkpoint) == cfg['checkpoints'][str(epoch)]
        model = NetworkGPS(**read(trajectory/'hcp/context.json')['config']['model'])
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        model.eval().requires_grad_(False)
        for name,atlas,n,assignment in [('Power','Power264',264,None),('Glasser_off','Glasser360',360,None),('Glasser_on','Glasser360',360,groups)]:
            x = np.empty((len(y),n*32),dtype=np.float32)
            mask = torch.zeros(n,n,dtype=torch.bool)
            banks = {}
            with torch.inference_mode():
                for i,row in enumerate(people):
                    fc = torch.from_numpy(source_matrix(sources[atlas,row['id']],n,banks))
                    graph = augmented_graph(fc,mask,assignment)
                    if assignment is None:
                        assert torch.count_nonzero(graph.x[:,5:]) == 0
                    x[i] = model.encode(Batch.from_data_list([graph])).numpy().reshape(-1)
            if name == 'Glasser_on':
                np.testing.assert_array_equal(x,np.load(trajectory/f'probe_{epoch:03d}/ABIDE.features.private.npy',mmap_mode='r'))
            key = f'{name}_{epoch}'
            scores[key] = np.empty(len(y))
            selections[key] = []
            for k in range(5):
                tr,te = np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
                inner = list(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(tr,y[tr]))
                z,_,info = one_fold(x,y[tr],tr,te,inner,protocol['C_grid'])
                scores[key][te] = expit(z)
                selections[key].append(info['C'])
            if epoch == 10 and name in ('Glasser_on','Power'):
                with np.load(previous/'predictions.private.npz') as saved:
                    np.testing.assert_array_equal(scores[key],saved['Power' if name=='Power' else 'Glasser'])
            print('checked',key,flush=True)
    metrics = {name:outcome(p,y,folds) for name,p in scores.items()}
    comparisons = {}
    for a,b in [('Power_0','Power_raw'),('Power_10','Power_0'),('Power_10','Power_raw'),
                ('Glasser_on_0','Glasser_off_0'),('Glasser_on_10','Glasser_off_10'),
                ('Glasser_off_10','Power_10'),('Glasser_on_10','Power_10')]:
        comparisons[f'{a} minus {b}'] = {'delta':metrics[a]['AUROC']-metrics[b]['AUROC'],
            'conditional_CI':paired_interval(y,folds,scores[a][None],scores[b][None],protocol)}
    result={'metrics':metrics,'comparisons':comparisons,'C_by_fold':selections,'roster_sha256':roster,
            'protocol_sha256':sha(directory/'protocol.json'),'code_sha256':sha(Path(__file__))}
    if verify:
        assert result == read(directory/'results.json')
        with np.load(directory/'oof.private.npz') as saved:
            for key,p in scores.items():
                np.testing.assert_array_equal(p,saved[key])
        (directory/'verification.json').write_text(json.dumps({'fresh_replay':True,'results_sha256':sha(directory/'results.json')}))
    else:
        np.savez(directory/'oof.private.npz',**scores)
        (directory/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.directory.resolve(),args.verify)
