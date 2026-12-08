"""Compare two released Power W columns to one fixed Neurosynth atlas projection."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

from working_memory_column import SOURCES
from working_memory_power import ROOT, save, sha, sphere_weights, table


def compare(image):
    out = ROOT / 'reports/working_memory'
    coords = ROOT / 'configs/abide_raw_pair/power_2011.csv'
    audit = json.loads((ROOT / 'reports/power_cabnp/audit.json').read_text())
    assert sha(coords) == audit['coordinates_sha256']
    assert sha(image) == SOURCES['neurosynth_association_z_FDR01']['sha256']
    c = np.loadtxt(coords, delimiter=',', skiprows=1)
    np.testing.assert_array_equal(c[:,0], np.arange(1,265))
    spheres, means, ref = sphere_weights(image, c[:,1:])
    np.testing.assert_allclose(ref.sum(), 1)
    rows = [dict(Power_row=int(row), x=x, y=y, z=z, n_vox=len(s), mean_positive_z=m, W=w)
            for (row,x,y,z),s,m,w in zip(c,spheres,means,ref,strict=True)]
    reference_file = out / 'power264_neurosynth_W.tsv'
    save(reference_file, rows)
    result = dict(n=264, image_sha256=sha(image), coordinates_sha256=sha(coords),
                  radius_mm=5, reference_W_sha256=sha(reference_file), zero_reference=int(sum(ref==0)))
    for version, folder in [('old_339',out), ('new_328',out/'v328')]:
        file = folder / 'power264_sleuth_W.tsv'
        data = table(file)
        ids = [[float(r[k]) for k in ('Power_row','x','y','z')] for r in data]
        np.testing.assert_array_equal(ids,c)
        w = np.array([float(r['W']) for r in data])
        assert np.isfinite(w).all() and min(w)>=0
        np.testing.assert_allclose(w.sum(),1)
        a,b = pearsonr(w,ref).statistic,spearmanr(w,ref).statistic
        np.testing.assert_allclose([a,b],[np.corrcoef(w,ref)[0,1],np.corrcoef(rankdata(w),rankdata(ref))[0,1]],rtol=0,atol=1e-14)
        result[version] = dict(pearson_r=float(a),spearman_rho=float(b),W_sha256=sha(file))
    result['new_minus_old'] = {k:result['new_328'][k]-result['old_339'][k] for k in ('pearson_r','spearman_rho')}
    (out/'v328/power_neurosynth_comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    compare(parser.parse_args().image)
