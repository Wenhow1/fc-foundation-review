"""Frozen HCP epoch-10, same ABIDE raw-FC subjects, classifier and late-fusion rule."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch

from abide_stage_probes import source_matrix
from audit_abide_raw_pair import ATLASES, SIZES, cohort, read, sha
from classify_abide_people5 import fold_metrics, paired_interval, summarize
from encode_abide_people5 import csv_rows
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import seed_all
from frozen_glasser_random import model_hash
from run_abide_raw_pair import combine, one_fold
from verify_abide_raw_pair import concordance


def encode(rows, roster, prior, trajectory, cfg):
    table = trajectory / 'configs/glasser_cabnp/cortical_rows.tsv'
    checkpoint = trajectory / 'hcp/epoch_010.pt'
    assert sha(table) == cfg['mapping_sha256']
    assert sha(checkpoint) == cfg['checkpoint_sha256']
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert ck['epoch'] == 10 and sum(h['optimizer_steps'] for h in ck['history']) == 16680
    seed_all(cfg['seed'])
    model = NetworkGPS(**read(trajectory / 'hcp/context.json')['config']['model'])
    model.load_state_dict(ck['model'])
    model.eval().requires_grad_(False)
    assert model_hash(model) == cfg['model_state_sha256']
    index = prior.parent / 'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index) == read(prior/'freeze.json')['view_index']
    sources = {(r['atlas'],r['SUB_ID']):r for r in csv_rows(index)}
    arrays, digests = {}, {}
    for atlas, n in zip(ATLASES, SIZES):
        groups = membership(table, 'ABIDE_row_1based', n) if atlas=='Glasser360' else None
        mask = torch.zeros(n,n,dtype=torch.bool)
        out = np.empty((len(rows), n*32),dtype=np.float32)
        upper = np.triu_indices(n,1)
        with np.load(prior/'stage_probe_436'/(atlas+'.features.private.npz')) as existing:
            assert str(existing['roster_hash']) == roster
            raw_cache = existing['raw']
        banks = {}
        with torch.inference_mode():
            for i, row in enumerate(rows):
                src = sources[atlas,row['id']]
                fc = source_matrix(src,n,banks)
                np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)), raw_cache[i])
                graph = augmented_graph(torch.from_numpy(fc), mask, groups)
                if groups is None:
                    assert torch.count_nonzero(graph.x[:,5:]) == 0
                nodes = model.encode(Batch.from_data_list([graph]))
                assert nodes.shape == (n,32)
                out[i] = nodes.numpy().reshape(-1)
        assert np.isfinite(out).all()
        if atlas == 'Glasser360':
            np.testing.assert_array_equal(out,np.load(trajectory/'probe_010/ABIDE.features.private.npy',mmap_mode='r'))
        arrays[atlas] = out
        digests[atlas] = hashlib.sha256(out.tobytes()).hexdigest()
        print('Frozen encoding checked:',atlas,out.shape,flush=True)
    assert model_hash(model) == cfg['model_state_sha256']
    return arrays,digests


def outcome(scores, y, folds):
    by_fold = fold_metrics(scores[None],y,folds,.5)[0]
    return {**summarize(by_fold.mean(axis=0)), 'person_mean_log_loss':float(log_loss(y,scores)),
            'AUROC_per_fold':by_fold[:,0].tolist(), 'balanced_accuracy_per_fold':by_fold[:,1].tolist()}


def paired_contrasts(raw, encoded, y, folds, protocol):
    """Use identical bootstrap multiplicities for all four score vectors."""
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    draws = protocol['bootstrap_draws']
    boot = np.zeros((2,draws))
    deltas = np.empty((2,5))
    for k in range(5):
        cases = np.flatnonzero((folds==k)&(y==1))
        controls = np.flatnonzero((folds==k)&(y==0))
        w0,w1 = [rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=draws)
                 for ids in (controls,cases)]
        for j, family in enumerate((raw,encoded)):
            change = (concordance(family['Glasser_plus_Power'],cases,controls)
                      - concordance(family['Glasser'],cases,controls))
            deltas[j,k] = change.mean()
            boot[j] += ((w1 @ change)*w0).sum(1)/(5*change.size)
    return deltas,boot


def run(directory, verify):
    cfg = read(directory/'protocol.json')
    raw_run = directory.parent / 'abide_raw_glasser_power_436_20261112'
    trajectory = directory.parent / 'glasser_matched_epoch10_20261112'
    for filename,field in [('result.json','raw_result_sha256'),('protocol.json','raw_protocol_sha256'),
                           ('audit.json','source_audit_sha256'),('run_abide_raw_pair.py','raw_fit_script_sha256')]:
        assert sha(raw_run/filename) == cfg[field]
    # Check the actual imported implementation, in addition to the archived copy.
    assert sha(Path(one_fold.__code__.co_filename)) == cfg['raw_fit_script_sha256']
    raw_protocol = read(raw_run/'protocol.json')
    raw_result = read(raw_run/'result.json')
    people, roster, prior = cohort(directory)
    assert roster == raw_result['roster_sha256'] == cfg['roster_sha256']
    y = np.array([r['y'] for r in people])
    folds = np.array([r['fold'] for r in people])
    with np.load(raw_run/'predictions.private.npz') as data:
        np.testing.assert_array_equal(data['y'],y)
        np.testing.assert_array_equal(data['fold'],folds)
        assert str(data['roster_hash']) == roster
        raw_scores = {name:data[name] for name in raw_result['metrics']}
    for name,raw in raw_scores.items():
        assert outcome(raw,y,folds) == raw_result['metrics'][name]
    arrays, digests = encode(people,roster,prior,trajectory,cfg)
    logits = np.full((2,len(y)),np.nan)
    glasser_fixed = np.zeros(len(y))
    details = []
    for k in range(5):
        train,test = np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
        inner = list(StratifiedKFold(5,shuffle=True,random_state=20261112+k).split(train,y[train]))
        info = {'outer_fold':k,'train':len(train),'test':len(test)}
        for j,atlas in enumerate(ATLASES):
            calibrated,fixed,settings = one_fold(arrays[atlas],y[train],train,test,inner,raw_protocol['C_grid'])
            logits[j,test] = calibrated
            info[atlas] = settings
            if j==0:
                glasser_fixed[test] = fixed
        details.append(info)
    assert np.isfinite(logits).all()
    old = np.load(trajectory/'probe_010/ABIDE.oof.private.npy')[0]
    np.testing.assert_allclose(outcome(glasser_fixed,y,folds)['AUROC_per_fold'],
                               outcome(old,y,folds)['AUROC_per_fold'],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(combine(logits[0]),logits[0])
    np.testing.assert_array_equal(combine(logits[0],logits[0]),logits[0])
    probs = {'Glasser':expit(logits[0]), 'Power':expit(logits[1]),
             'Glasser_plus_Power':expit(combine(*logits))}
    metrics = {name:outcome(p,y,folds) for name,p in probs.items()}
    ds,boot = paired_contrasts(raw_scores,probs,y,folds,raw_protocol)
    np.testing.assert_allclose(ds[0],raw_result['fusion_minus_Glasser']['AUROC_per_fold'],atol=1e-12)
    np.testing.assert_allclose(np.quantile(boot[0],[.025,.975]),raw_result['fusion_minus_Glasser']['AUROC_interval'],atol=1e-12)
    ci = paired_interval(y,folds,probs['Glasser_plus_Power'][None],probs['Glasser'][None],raw_protocol)
    np.testing.assert_allclose(ci,np.quantile(boot[1],[.025,.975]),atol=1e-12)
    single, fused = metrics['Glasser'], metrics['Glasser_plus_Power']
    np.testing.assert_allclose(ds[1],np.subtract(fused['AUROC_per_fold'],single['AUROC_per_fold']),atol=1e-12)
    correct_g,correct_gp = (probs['Glasser']>=.5)==y,(probs['Glasser_plus_Power']>=.5)==y
    result = {'protocol_sha256':sha(directory/'protocol.json'), 'script_sha256':sha(Path(__file__)),
              'checkpoint_sha256':cfg['checkpoint_sha256'],'model_state_before_and_after':cfg['model_state_sha256'],
              'source_split_sha256':cfg['split_sha256'],'roster_sha256':roster,'n':len(y),'ASD':int(y.sum()),
              'feature_sha256':digests, 'folds':details,'metrics':metrics,
              'history_C1_Glasser_AUROC':outcome(glasser_fixed,y,folds)['AUROC'],
              'primary':{'delta_AUROC':float(ds[1].mean()), 'paired_95CI':ci, 'fold_deltas':ds[1].tolist(),
                         'delta_balanced_accuracy':fused['balanced_accuracy']-single['balanced_accuracy'],
                         'delta_log_loss':fused['person_mean_log_loss']-single['person_mean_log_loss']},
              'paired_threshold_flips':{'rescued':int(sum(correct_gp & ~correct_g)), 'lost':int(sum(correct_g & ~correct_gp))},
              'raw_reference':raw_result['metrics'],
              'encoded_minus_raw_fusion_gain':{'estimate':float((ds[1]-ds[0]).mean()),
                                              'paired_95CI':np.quantile(boot[1]-boot[0],[.025,.975]).tolist()}}
    target = directory/'result.json'
    oof = directory/'predictions.private.npz'
    if verify:
        assert read(target) == result
        with np.load(oof) as saved:
            for name,p in probs.items():
                np.testing.assert_array_equal(p,saved[name])
        receipt = {'result_sha256':sha(target),'fresh_process_feature_replay_and_refit':True,
                   'all_subject_probabilities_bitwise_identical':True,'two_AUROC_interval_implementations_agree':True}
        (directory/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    else:
        np.savez(oof,**probs,y=y,fold=folds,roster_hash=roster)
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Verified' if verify else 'Fit complete',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run(args.directory.resolve(),args.verify)
