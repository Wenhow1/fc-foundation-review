"""Construct and inspect a single literature-derived ROI column."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT/'configs/working_memory/sources.json').read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(image, atlas, output, source):
    table = ROOT/'configs/glasser_cabnp/cortical_rows.tsv'
    assert sha(atlas) == SOURCES['atlas'] and sha(table) == SOURCES['row_table']
    if source == 'neurosynth':
        assert sha(image) == SOURCES['neurosynth_association_z_FDR01']['sha256']
    roi = nib.load(atlas)
    img = nib.load(image)
    z = img.get_fdata()
    if z.ndim != 3 or not np.isfinite(z).all():
        raise ValueError('Invalid volumetric map')
    roi_grid = (roi.shape, roi.affine)
    clipped = nib.Nifti1Image(np.maximum(z, 0), img.affine)
    sampled = resample_from_to(clipped, roi_grid, order=1).get_fdata()
    in_grid = resample_from_to(nib.Nifti1Image(np.ones(z.shape, np.uint8), img.affine),
                               roi_grid, order=1).get_fdata() > 0
    labels = np.asarray(roi.dataobj)
    with table.open() as f:
        rows = sorted(csv.DictReader(f, delimiter='\t'), key=lambda r: int(r['ABIDE_row_1based']))
    np.testing.assert_array_equal([int(r['ABIDE_row_1based']) for r in rows], np.arange(1,361))
    values = []
    for r in rows:
        mask = labels == int(r['volume_key'])
        assert mask.any()
        values.append((float(sampled[mask].mean()), int(mask.sum()), int((~in_grid[mask]).sum())))
    means = np.array([v[0] for v in values])
    assert means.min() >= 0 and means.sum() > 0
    weights = means / means.sum()
    np.testing.assert_allclose(weights.sum(), 1)
    output.mkdir(parents=True, exist_ok=True)
    with (output/(source+'_W.tsv')).open('w') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(['ABIDE_row','ROI','volume_key','mean_positive_z','n_vox','outside_FOV','W'])
        for r, val, w in zip(rows, values, weights):
            writer.writerow([r['ABIDE_row_1based'],r['ROI'],r['volume_key'],*val,w])
    top = np.argsort(-weights, kind='stable')[:20]
    data = {'source':source,'input_sha256':sha(image),'exact_zero':int((means==0).sum()),
            'near_zero_1pct_peak':int((means<=.01*means.max()).sum()),'sum_W':float(weights.sum()),
            'outside_FOV_voxels':sum(v[2] for v in values),
            'top20':[{'ROI':rows[i]['ROI'],'W':float(weights[i]),'mean_z':float(means[i])} for i in top]}
    (output/(source+'_summary.json')).write_text(json.dumps(data,indent=2)+'\n')


def read_groups(path):
    lines = [x.strip() for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if not re.fullmatch(r'//\s*Reference\s*=\s*MNI', lines[0], re.I):
        raise ValueError('MNI reference header required; verify original export')
    groups, names, coords, n = [], [], [], None
    for line in lines[1:]+['//END']:
        if line.startswith('//'):
            if coords:
                groups.append((names, n, coords))
                names, coords, n = [], [], None
            match = re.fullmatch(r'//\s*Subjects\s*=\s*(\d+)',line,re.I)
            if match:
                n = int(match[1])
            else:
                names.append(line[2:].strip())
        else:
            xyz = tuple(map(float,line.split()))
            if len(xyz)!=3 or not np.isfinite(xyz).all() or not n or not names:
                raise ValueError('Incomplete header or invalid coordinate: '+line)
            coords.append(xyz)
    if not groups:
        raise ValueError('No coordinate groups')
    return groups


def ale(raw, ledger, output, *, image_name='working_memory_ALE_z.nii.gz', papers=310, experiments=913, stat_name=None):
    from nimare.dataset import Dataset
    from nimare.meta.cbma.ale import ALE
    groups = read_groups(raw)
    with ledger.open() as f:
        annotations = list(csv.DictReader(f, delimiter='\t'))
    assert sorted(int(r['block']) for r in annotations)==list(range(1,len(groups)+1))
    kept, ns = defaultdict(set), {}
    for row in annotations:
        if row['decision']=='exclude' and row['reason'].strip():
            continue
        if row['decision']!='include' or not all(row[k].strip() for k in ['group','reason']):
            raise ValueError('Missing audit evidence')
        _, n, coords = groups[int(row['block'])-1]
        if row.get('keep_lines_1based'):
            indices = [int(i) for i in row['keep_lines_1based'].split(',')]
            assert len(set(indices)) == len(indices) and min(indices) >= 1 and max(indices) <= len(coords)
            coords = [coords[i-1] for i in indices]
        key = row['group']
        n_ale = int(row['n_ale'])
        if n_ale<=0 or (key in ns and ns[key]!=n_ale):
            raise ValueError('Inconsistent sample size')
        ns[key] = n_ale
        kept[key].update(coords)
    ds = {}
    for key, xyz in kept.items():
        arr = np.array(sorted(xyz))
        ds[key] = {'contrasts':{'group':{'coords':dict(space='MNI',x=arr[:,0].tolist(),y=arr[:,1].tolist(),z=arr[:,2].tolist()),'metadata':{'sample_sizes':[ns[key]]}}}}
    dataset = Dataset(ds,target='ale_2mm')
    for key, xyz in kept.items():
        rows = dataset.coordinates.query('study_id == @key')
        np.testing.assert_array_equal(sorted(map(tuple,rows[['x','y','z']].to_numpy())), sorted(xyz))
    result = ALE(null_method='approximate').fit(dataset)
    output.mkdir(parents=True,exist_ok=True)
    result.get_map('z',return_type='image').to_filename(output/image_name)
    if stat_name:
        result.get_map('stat', return_type='image').to_filename(output / stat_name)
    inc = [r for r in annotations if r['decision']=='include']
    def count(rows, field):
        return len({part.strip() for r in rows for part in r[field].split('|') if part.strip()})
    (output/'ale_counts.json').write_text(json.dumps(dict(raw_sha256=sha(raw),ledger_sha256=sha(ledger),
        exported_blocks=len(groups),exported_foci=sum(len(x[2]) for x in groups),
        selected_workspace_papers=papers,selected_workspace_experiments=experiments,
        included_export_blocks=len(inc),
        modeled_group_units=len(kept),included_unique_within_group_foci=sum(map(len,kept.values()))),indent=2)+'\n')


def compare(folder):
    vectors = []
    for name in ('sleuth','neurosynth'):
        with (folder/(name+'_W.tsv')).open() as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        if vectors:
            assert labels == [r['ROI'] for r in rows]
        labels = [r['ROI'] for r in rows]
        vectors.append(np.array([float(r['W']) for r in rows]))
    print(json.dumps({'n':len(labels),'pearson_r':float(pearsonr(*vectors).statistic),'spearman_rho':float(spearmanr(*vectors).statistic)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest='cmd',required=True)
    a = cmd.add_parser('ale')
    for field in ('raw','ledger','output'):
        a.add_argument(field,type=Path)
    a.add_argument('--stat-name', help='Also save the unthresholded ALE statistic under this filename.')
    a = cmd.add_parser('project')
    for field in ('image','atlas','output'):
        a.add_argument(field,type=Path)
    a.add_argument('source',choices=['sleuth','neurosynth'])
    cmd.add_parser('compare').add_argument('folder',type=Path)
    args = vars(p.parse_args())
    fn = {'ale':ale,'project':project,'compare':compare}[args.pop('cmd')]
    fn(**args)
