"""Project a positive ALE map onto audited 5-mm Power spheres on its native MNI grid."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from working_memory_column import ROOT, sha


def table(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def save(path, rows):
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sphere_weights(image, coords_mm):
    img = nib.load(image)
    z = np.maximum(img.get_fdata(),0)
    assert z.ndim == 3 and np.isfinite(z).all()
    world = nib.affines.apply_affine(img.affine,np.indices(z.shape).reshape(3,-1).T)
    vox = nib.affines.apply_affine(np.linalg.inv(img.affine),coords_mm)
    reach = 5*np.linalg.norm(np.linalg.inv(img.affine)[:3,:3],axis=1)
    assert np.all(vox-reach>=0) and np.all(vox+reach<=np.array(z.shape)-1)
    spheres = cKDTree(world).query_ball_point(coords_mm,5.)
    means = np.array([z.ravel()[s].mean() for s in spheres])
    weights = means / means.sum()
    for i, xyz in enumerate(coords_mm):
        # Independent voxel enumeration in a small bounding cube checks boundary inclusion.
        grid = np.array(np.meshgrid(*[np.arange(int(np.floor(v-r)), int(np.ceil(v+r))+1) for v,r in zip(vox[i],reach)],indexing='ij')).reshape(3,-1).T
        used = grid[np.linalg.norm(nib.affines.apply_affine(img.affine,grid)-xyz,axis=1)<=5]
        np.testing.assert_allclose(means[i],z[tuple(used.T)].mean(),atol=1e-12)
    return spheres, means, weights


def run(image, out=ROOT/'reports/working_memory'):
    assert sha(image) == json.loads((out/'sleuth_summary.json').read_text())['input_sha256']
    audit = json.loads((ROOT/'reports/power_cabnp/audit.json').read_text())
    coords = ROOT/'configs/abide_raw_pair/power_2011.csv'
    mapping = ROOT/'configs/power_cabnp/mapping.tsv'
    cortical = ROOT/'configs/glasser_cabnp/cortical_rows.tsv'
    assert [sha(p) for p in (coords,mapping,cortical)] == [audit[k] for k in ('coordinates_sha256','mapping_sha256','source_table_sha256')]
    c = np.loadtxt(coords, delimiter=',', skiprows=1)
    rows = table(mapping)
    hits = table(ROOT/'reports/common_block_transfer_436/power_block_assignment.tsv')
    gl = {int(r['volume_key']):r for r in table(out/'sleuth_W.tsv')}
    networks = table(cortical)
    spheres, means, weights = sphere_weights(image,c[:,1:])
    vals = []
    pairs = []
    for i,(row,hit,crow,s) in enumerate(zip(rows,hits,c,spheres,strict=True)):
        assert i+1==int(row['row'])==int(hit['Power_row'])==crow[0]
        xyz = [int(row[k]) for k in 'xyz']
        np.testing.assert_array_equal(xyz,crow[1:])
        np.testing.assert_array_equal(xyz,[int(hit['MNI_'+k]) for k in 'xyz'])
        parcel = gl.get(int(hit['Glasser_volume_key']))
        if parcel:
            pairs.append((means[i],float(parcel['mean_positive_z'])))
        vals.append(dict(Power_row=i+1,x=xyz[0],y=xyz[1],z=xyz[2],row_confirmed=row['row_confirmed'],
                         CAB_NP=row['name'],center_Glasser_ROI=parcel['ROI'] if parcel else '',
                         n_vox=len(s),mean_positive_z=means[i],W=weights[i]))
    assert len(vals)==264 and len(pairs)==140
    np.testing.assert_allclose(weights.sum(),1)
    save(out/'power264_sleuth_W.tsv',vals)
    stats=[]
    for name in sorted({r['CAB_NP'] for r in vals if r['CAB_NP']!='unassigned'}):
        power=[r['mean_positive_z'] for r in vals if r['CAB_NP']==name]
        glasser=[float(gl[int(r['volume_key'])]['mean_positive_z']) for r in networks if r['network_name']==name]
        stats.append(dict(network=name,n_power=len(power),n_glasser=len(glasser),power_mean_z=np.mean(power),glasser_mean_z=np.mean(glasser)))
    assert sum(r['n_power'] for r in stats)==79
    save(out/'power_glasser_networks.tsv',stats)
    result=dict(n=len(vals),zero=int(sum(means==0)),near_zero=int(sum(means<=.01*means.max())),sum_W=float(weights.sum()),
                peak_mean_z=float(means.max()),voxel_count_range=[min(map(len,spheres)),max(map(len,spheres))],
                top20=[r['Power_row'] for r in sorted(vals,key=lambda r:-r['W'])[:20]],
                n_center_pairs=len(pairs),center_pair_rho=float(spearmanr(*zip(*pairs)).statistic),
                n_networks=len(stats),network_mean_rho=float(spearmanr([r['power_mean_z'] for r in stats],[r['glasser_mean_z'] for r in stats]).statistic),
                ale_sha256=sha(image))
    (out/'power264_summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    run(p.parse_args().image)
