"""Frozen, source-only Glasser-to-Power classification on shared K96 support."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from run_abide_encoded_pair import cohort, csv_rows, one_fold, outcome, paired_interval, read, sha
from run_seed_deployment import features


def assign(base, out):
    table = base/'glasser_spatial_readout_436_20261112/blocks.tsv'
    volume = base/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    coords = base/'abide_raw_glasser_power_436_20261112/power_2011.csv'
    assert sha(table) == '22dcff3ea3032c219338b99f30788ea1350ed76f99b449d2e5ea4954a27e7604'
    assert sha(volume) == '407918a9777d3104f838a6d2b18d860e9bc268592c3edc96186e1f256b324aba'
    assert sha(coords) == 'a052a4231d727348a44f8ba55e6663cb8beedc4f5b0415b3563beb82f16f9564'
    with table.open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    np.testing.assert_array_equal([int(r['ABIDE_row']) for r in rows], np.arange(1,361))
    g = np.array([int(r['K96']) for r in rows])
    key_to_block = {int(r['volume_key']): int(r['K96']) for r in rows}
    assert len(key_to_block) == 360 and set(g) == set(range(1,97))
    pos = np.loadtxt(coords, delimiter=',', skiprows=1)
    np.testing.assert_array_equal(pos[:,0], np.arange(1,265))
    img = nib.load(volume)
    voxels = np.floor(nib.affines.apply_affine(np.linalg.inv(img.affine), pos[:,1:]) + .5).astype(int)
    data = np.asarray(img.dataobj)
    keys = np.zeros(264, dtype=int)
    inside = ((voxels >= 0) & (voxels < data.shape)).all(axis=1)
    keys[inside] = data[tuple(voxels[inside].T)]
    p = np.array([key_to_block.get(key, 0) for key in keys])
    with (out/'power_block_assignment.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['Power_row','MNI_x','MNI_y','MNI_z','Glasser_volume_key','K96_or_0'])
        for point, key, block in zip(pos, keys, p):
            writer.writerow([*point.astype(int), key, block])
    gc = np.bincount(g, minlength=97)
    pc = np.bincount(p, minlength=97)
    with (out/'block_coverage.tsv').open('w') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['K96','Glasser_ROIs','Power_ROIs'])
        writer.writerows((k,gc[k],pc[k]) for k in range(1,97))
    common = np.flatnonzero((gc > 0) & (pc > 0))
    return g, p, common


def pooled(nodes, groups, common):
    vals = np.stack([nodes[:,groups == k].mean(axis=1, dtype=np.float64) for k in common], axis=1)
    assert np.isfinite(vals).all()
    return vals.reshape(len(nodes), len(common)*32)


def run(out, verify):
    base = out.parent
    g, p, common = assign(base, out)
    pair = base/'abide_encoded_pair_436_20261112'
    cfg = read(pair/'protocol.json')
    rows, roster, prior = cohort(pair)
    assert roster == cfg['roster_sha256'] == 'db2c44bee9b1eb6da7d31187f8ad546937d12891853e7230dc6202a2cb46f287'
    y = np.array([r['y'] for r in rows])
    folds = np.array([r['fold'] for r in rows])
    raw = base/'abide_raw_glasser_power_436_20261112/protocol.json'
    assert sha(raw) == cfg['raw_protocol_sha256'] and sha(Path(one_fold.__code__.co_filename)) == cfg['raw_fit_script_sha256']
    fit_cfg = read(raw)
    traj = base/'glasser_matched_epoch10_20261112'
    assert sha(traj/'hcp/epoch_010.pt') == cfg['checkpoint_sha256']
    h_gl = np.load(traj/'probe_010/ABIDE.features.private.npy', mmap_mode='r')
    assert hashlib.sha256(h_gl.tobytes()).hexdigest() == read(pair/'result.json')['feature_sha256']['Glasser360']
    xg = pooled(h_gl.reshape(436,360,32), g, common)
    source_index = base/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(source_index) == read(prior/'freeze.json')['view_index']
    sources = {(r['atlas'],r['SUB_ID']):r for r in csv_rows(source_index)}
    table = base/'power_network_map_20261112/mapping.tsv'
    assert sha(table) == 'd60ba43ae11f765e7ea1dd7ca9f9f26e598e89d30bfa9e728a80aeb6f0442134'
    with table.open() as handle:
        members = list(csv.DictReader(handle, delimiter='\t'))
    np.testing.assert_array_equal([int(r['row']) for r in members], np.arange(1,265))
    ids = np.array([int(r['network']) for r in members])
    groups = torch.zeros(264,12)
    idx = np.flatnonzero(ids)
    assert len(idx) == 79
    groups[idx,ids[idx]-1] = 1
    h_pw = features(base,rows,sources,traj,10,'Power264',264,False,power_groups=groups)
    xp = pooled(h_pw.reshape(436,264,32), p, common)
    joined = np.concatenate([xg,xp], axis=0)
    n = len(y)
    scores = {name:np.full(n,np.nan) for name in ('G_G','P_P','G_P')}
    settings = []
    for f in range(5):
        tr, te = np.flatnonzero(folds!=f), np.flatnonzero(folds==f)
        inner = list(StratifiedKFold(5, shuffle=True, random_state=20261112+f).split(tr,y[tr]))
        # Source-only training rows; both held-out atlas views evaluated by the same fitted model.
        zg, _, gfit = one_fold(joined,y[tr],tr,np.r_[te,te+n],inner,fit_cfg['C_grid'])
        zp, _, pfit = one_fold(xp,y[tr],tr,te,inner,fit_cfg['C_grid'])
        scores['G_G'][te], scores['G_P'][te] = np.split(expit(zg),2)
        scores['P_P'][te] = expit(zp)
        settings.append({'fold': f, 'Glasser': gfit, 'Power': pfit})
    metrics = {name:outcome(v,y,folds) for name,v in scores.items()}
    delta = metrics['G_P']['AUROC'] - metrics['P_P']['AUROC']
    ci = paired_interval(y,folds,scores['G_P'][None],scores['P_P'][None],fit_cfg)
    result = {'design_commit':'a81449893851dbc4be3f85510597afbebdd17edd','common':common.tolist(),
              'empty':96-len(common),'power_unassigned':int((p==0).sum()),'glasser_retained':int(np.isin(g,common).sum()),
              'n':n,'roster_sha256':roster,'metrics':metrics,'delta':delta,'paired_95CI':ci,'fold_settings':settings,
              'coverage_sha256':sha(out/'block_coverage.tsv'),'assignment_sha256':sha(out/'power_block_assignment.tsv'),
              'power_nodes_sha256':hashlib.sha256(h_pw.tobytes()).hexdigest(),'script_sha256':sha(Path(__file__))}
    if verify:
        assert result == read(out/'results.json')
        with np.load(out/'predictions.private.npz') as old:
            for name, v in scores.items():
                np.testing.assert_array_equal(old[name],v)
        print('Verified all predictions, assignment and paired interval.')
    else:
        (out/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        np.savez(out/'predictions.private.npz', **scores)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    run(args.directory.resolve(),args.verify)
