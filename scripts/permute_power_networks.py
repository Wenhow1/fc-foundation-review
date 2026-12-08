"""Size-preserving label permutations on the audited 79 Power network members."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch
from run_abide_encoded_pair import (NetworkGPS, augmented_graph, cohort, csv_rows, model_hash,
                                    one_fold, outcome, read, seed_all, sha, source_matrix)


def assignment(labels, seed):
    shuffled = labels.copy()
    assigned = labels > 0
    if seed:
        shuffled[assigned] = np.random.default_rng(seed).permutation(labels[assigned])
    np.testing.assert_array_equal(shuffled > 0, assigned)
    np.testing.assert_array_equal(np.bincount(shuffled), np.bincount(labels))
    assert assigned.sum() == 79
    group = torch.zeros(264, 12)
    indices = np.flatnonzero(assigned)
    group[indices, shuffled[indices]-1] = 1
    return group, hashlib.sha256(shuffled.astype('<i4').tobytes()).hexdigest()


def main(out, shard, workers, replay):
    cfg = read(out/'protocol.json')
    rows, roster, prior = cohort(out)
    assert roster == cfg['roster_sha256']
    trajectory = out.parent/'glasser_matched_epoch10_20261112'
    old = out.parent/'power_network_map_20261112'
    assert sha(old/'mapping.tsv') == cfg['mapping_sha256_power']
    with (old/'mapping.tsv').open() as h:
        table = list(csv.DictReader(h, delimiter='\t'))
    assert [int(r['row']) for r in table] == list(range(1,265))
    labels = np.array([int(r['network']) for r in table])
    cp = trajectory/'hcp/epoch_010.pt'
    assert sha(cp) == cfg['checkpoint_sha256']
    seed_all(11)
    model = NetworkGPS(**read(trajectory/'hcp/context.json')['config']['model'])
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
    model.eval().requires_grad_(False)
    index = out.parent/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index) == read(prior/'freeze.json')['view_index']
    source = {r['SUB_ID']:r for r in csv_rows(index) if r['atlas']=='Power264'}
    banks = {}
    matrices = [torch.from_numpy(source_matrix(source[r['id']],264,banks)) for r in rows]
    y = np.array([r['y'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    raw = out.parent/'abide_raw_glasser_power_436_20261112/protocol.json'
    assert sha(raw)==cfg['raw_protocol_sha256'] and sha(Path(one_fold.__code__.co_filename))==cfg['raw_fit_script_sha256']
    grid = read(raw)['C_grid']
    seeds = list(range(cfg['first_permutation_seed'],cfg['first_permutation_seed']+cfg['n_permutations']))
    jobs = [0]+seeds
    if replay:
        jobs = [0,seeds[0],seeds[-1]]
    mask = torch.zeros(264,264,dtype=torch.bool)
    for seed in jobs[shard::workers]:
        group, digest = assignment(labels,seed)
        x = np.empty((len(y),264*32),np.float32)
        with torch.inference_mode():
            for i,fc in enumerate(matrices):
                graph = augmented_graph(fc,mask,group)
                x[i] = model.encode(Batch.from_data_list([graph])).numpy().reshape(-1)
        p = np.empty(len(y))
        selected = []
        for k in range(5):
            tr,te = np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
            inner=list(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(tr,y[tr]))
            z,_,info=one_fold(x,y[tr],tr,te,inner,grid)
            p[te]=expit(z)
            selected.append(info['C'])
        assert model_hash(model)==cfg['model_state_sha256']
        if not seed:
            with np.load(old/'scores.private.npz') as saved:
                np.testing.assert_array_equal(p,saved['Power_on'])
        record={'seed':seed,'map_sha256':digest,'scores':outcome(p,y,folds),'C':selected}
        target=out/f'map_{seed}.json'
        preds=out/f'map_{seed}.private.npy'
        if replay:
            assert read(target)==record
            np.testing.assert_array_equal(np.load(preds),p)
        else:
            np.save(preds,p)
            target.write_text(json.dumps(record,allow_nan=False))
        print(seed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path);parser.add_argument('shard',type=int);parser.add_argument('workers',type=int)
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    main(args.out.resolve(),args.shard,args.workers,args.replay)
