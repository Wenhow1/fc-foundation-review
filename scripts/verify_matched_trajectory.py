"""Replay fixed-mask HCP validation and paired ABIDE baselines for one training run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from classify_abide_people5 import fold_metrics, paired_interval, summarize
from fcfoundation.model import reconstruction_loss
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import masks_for, seed_all
from frozen_glasser_random import model_hash


def read(path):
    return json.loads(path.read_text())


def validation_graphs(run, config, summary):
    data_path = run.parent / 'stage4_ofat_20261111/fc.private.pt'
    validation = torch.load(data_path, mmap=True, weights_only=False, map_location='cpu')['validation']
    assert len(validation) == summary['validation_people'] == 72
    masks = masks_for(validation, config, 'validation')
    mask_bytes = (mask.numpy().tobytes() for person_masks in masks for mask in person_masks)
    assert hashlib.sha256(b''.join(mask_bytes)).hexdigest() == summary['validation_mask_sha256']
    mapping = run / 'configs/glasser_cabnp/cortical_rows.tsv'
    groups = membership(mapping, 'HCP_row_1based', 379)

    graphs = []
    for person, person_masks in zip(validation, masks, strict=True):
        views = []
        for view, mask in zip(person['views'], person_masks, strict=True):
            fc = view['fc']
            graph = augmented_graph(fc, mask, groups if len(fc) == 379 else None)
            views.append((graph, fc, mask))
        graphs.append(views)
    return graphs


def load_abide_references(run, protocol):
    cohort_file = run.parent / 'abide_fusion_people5_20261111/folds.private.json'
    assert hashlib.sha256(cohort_file.read_bytes()).hexdigest() == protocol['abide_split']
    people = [row for row in read(cohort_file) if len(row['views']) == 5]
    ids = [row['id'] for row in people]
    labels = np.array([row['y'] for row in people])
    folds = np.array([row['fold'] for row in people])
    assert len(set(ids)) == len(labels) == 436 and labels.sum() == 206

    directory = run.parent / 'glasser_direct_436_20261111'
    record = read(directory / 'result.json')
    pairing = json.dumps(list(zip(ids, folds.tolist(), strict=True))).encode()
    assert hashlib.sha256(pairing).hexdigest() == record['fold_subject_hash']
    names = {'direct_network_means': 'true_direct', 'raw_FC': 'raw_FC'}
    with np.load(directory / 'predictions.private.npz') as saved:
        references = {name: saved[key] for name, key in names.items()}
    for name, key in names.items():
        scores = fold_metrics(references[name], labels, folds, record['threshold'])
        assert summarize(scores.mean(axis=(0, 1))) == record['scores'][key]['mean']
    return labels, folds, references


@torch.inference_mode()
def validation_mse(model, graphs):
    per_person = []
    for views in graphs:
        per_view = [reconstruction_loss(model([graph])[0], fc, mask).item()
                    for graph, fc, mask in views]
        per_person.append(np.mean(per_view))
    return float(np.mean(per_person))


def verify(run):
    protocol = read(run / 'configs/glasser_epoch10.json')
    seed_all(protocol['seed'])
    hcp = run / 'hcp'
    config = read(hcp / 'context.json')['config']
    summary = read(hcp / 'progress.json')
    assert summary['phase'] == 'complete' and summary['completed_epochs'] == 10
    graphs = validation_graphs(run, config, summary)
    labels, folds, references = load_abide_references(run, protocol)
    bootstrap = {'bootstrap_draws': 2000, 'bootstrap_seed': 7711}
    epochs = {}
    for epoch in protocol['read_epochs']:
        path = hcp / f'epoch_{epoch:03d}.pt'
        probe_dir = run / f'probe_{epoch:03d}'
        verified = read(probe_dir / 'verified.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == verified['checkpoint_sha256']
        checkpoint = torch.load(path, weights_only=False, map_location='cpu')
        model = NetworkGPS(**config['model'])
        model.load_state_dict(checkpoint['model'])
        model.eval().requires_grad_(False)
        mse = validation_mse(model, graphs)
        expected = (checkpoint['history'][-1] if epoch else summary['initial'])['validation']['mse']
        np.testing.assert_allclose(mse, expected, rtol=0, atol=1e-12)

        predictions = np.load(probe_dir / 'ABIDE.oof.private.npy')
        scores = fold_metrics(predictions, labels, folds, 0.5)
        assert summarize(scores.mean(axis=(0, 1))) == verified['ABIDE']['mean']
        comparisons = {}
        for name, reference in references.items():
            difference = scores - fold_metrics(reference, labels, folds, 0.5)
            comparisons[name] = {
                'mean': summarize(difference.mean(axis=(0, 1))),
                'AUROC_interval': paired_interval(labels, folds, predictions, reference, bootstrap),
            }
        epochs[str(epoch)] = {
            'validation_MSE': mse,
            'model_hash': model_hash(model),
            'updates': verified['model_updates'],
            'ABIDE_minus_reference': comparisons,
        }
    prior = read(run.parent / 'glasser_frozen_random_436_20261111/seed_11.json')
    assert epochs['0']['model_hash'] == prior['before_after_model_hash']
    return {
        'epochs': epochs,
        'mask_hash': summary['validation_mask_sha256'],
        'hcp_validation_n': len(graphs),
        'test_people_read_for_probing': 0,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run_path = parser.parse_args().out.resolve()
    print(json.dumps(verify(run_path), indent=2, allow_nan=False))
