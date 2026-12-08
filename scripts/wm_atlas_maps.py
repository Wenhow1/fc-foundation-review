"""Project the archived v328 z map and its verified companion ALE statistic."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from project_concepts_glasser379 import rows, save, sha, ROOT

OUT = ROOT/'reports/wm_maps_subcortical'
ZMAP = ROOT/'reports/working_memory/v328/working_memory_ALE_z.nii.gz'


def project(template, keys, images):
    labels = np.asarray(template.dataobj).astype('int32')
    assert set(np.unique(labels)) == {0, *keys}
    count = np.bincount(labels.ravel())[keys]
    means = []
    for img in images:
        sample = resample_from_to(img, (template.shape, template.affine), order=1).get_fdata()
        means.append(np.bincount(labels.ravel(), weights=sample.ravel())[keys] / count)
    # Build a separate 2-mm display label volume. All numerical summaries above use native supports.
    display = resample_from_to(template, (images[0].shape, images[0].affine), order=0)
    lookup = np.zeros(max(keys)+1, dtype=np.int16)
    lookup[keys] = np.arange(1, len(keys)+1)
    return count, *means, lookup[np.asarray(display.dataobj).astype(int)]


def cuts(labels):
    sets = [set(np.unique(z)) - {0} for z in labels.transpose(2, 0, 1)]
    # Choose representative slices and add planes until all labels are visible.
    selected = set(range(10, 76, 6)) | {42}  # z=12 mm includes small deep parcels.
    missing = set(range(1, int(labels.max())+1)) - set.union(*(sets[k] for k in selected))
    while missing:
        idx = max(range(len(sets)), key=lambda k: len(sets[k] & missing))
        assert sets[idx] & missing
        selected.add(idx)
        missing -= sets[idx]
    return sorted(selected)


def figure(atlas, field, records, labels, affine, vmax):
    indices = cuts(labels)
    values = np.r_[np.nan, [float(r[field]) for r in records]]
    title = 'Relative ROI weight (W)' if field == 'W' else 'Mean activation likelihood (ALE)'
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('white')
    cols = 4
    nrows = (len(indices)+cols-1)//cols
    fig, axes = plt.subplots(nrows, cols, figsize=(9, 2.05*nrows+1.15))
    fig.subplots_adjust(top=.845, bottom=.055, left=.03, right=.97, wspace=.10, hspace=.17)
    for ax in axes.flat:
        ax.axis('off')
    for ax, idx in zip(axes.flat, indices):
        # Native LAS grid has R at low i. Flip so the anatomical left is shown at screen left.
        plane = labels[::-1, :, idx].T
        ax.imshow(values[plane], origin='lower', interpolation='nearest', cmap=cmap, vmin=0, vmax=vmax)
        ax.set(xlim=(-.5,90.5), ylim=(-.5,108.5))
        ax.set_title(f'z = {affine[2,2]*idx + affine[2,3]:+.0f} mm', fontsize=9, color='#485361', pad=0)
    fig.text(.035,.97,atlas+'  /  Working memory', fontsize=17, weight='semibold', va='top')
    fig.text(.035,.922,title, fontsize=12, va='top')
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0,vmax), cmap=cmap),
                       cax=fig.add_axes([.655,.923,.295,.015]), orientation='horizontal', ticks=np.linspace(0, vmax, 4), format='%.3f')
    bar.ax.tick_params(labelsize=8, length=2)
    fig.text(.035,.012,'MNI axial sections   ·   anatomical left on the left   ·   white = outside atlas',fontsize=9)
    fig.savefig(OUT/f'{atlas}_{field}.png', dpi=170, facecolor='white')
    plt.close(fig)
    return [int(affine[2,2]*i+affine[2,3]) for i in indices]


def main(args):
    expected = json.loads((ROOT/'reports/glasser379_prep/concept_projection_provenance.json').read_text())
    assert sha(args.sub) == expected['FreesurferSubcortex_sha256']
    assert sha(args.cortex) == json.loads((ROOT/'configs/working_memory/sources.json').read_text())['atlas']
    provenance = json.loads((ROOT/'configs/coordinates/provenance.json').read_text())['support_sources']
    assert sha(args.aal) == next(v for k,v in provenance.items() if k.endswith('/aal.nii.gz'))
    assert sha(args.stat) == 'd59f23e63e44d4193ccfec42e3420711e862ba512d61a14a1f1c758793999f8e'
    z, stat = nib.load(ZMAP), nib.load(args.stat)
    np.testing.assert_array_equal(z.affine, stat.affine)
    assert z.shape == stat.shape and nib.aff2axcodes(z.affine) == ('L','A','S')
    s = stat.get_fdata()
    assert np.isfinite(s).all() and 0 <= s.min() < s.max() <= 1
    images = [nib.Nifti1Image(np.maximum(z.get_fdata(), 0), z.affine), stat]
    cortex = sorted(rows(ROOT/'configs/glasser_cabnp/cortical_rows.tsv'), key=lambda r:int(r['HCP_row_1based']))
    nc, zc, ac, lc = project(nib.load(args.cortex), [int(r['volume_key']) for r in cortex], images)
    ns, zs, a_s, ls = project(nib.load(args.sub), list(range(361,380)), images)
    glasser = rows(ROOT/'reports/glasser379_prep/Glasser379_W.tsv')
    assert [r['ROI'] for r in cortex] == [r['ROI'] for r in glasser[:360]]
    # On the display grid, overlapping template supports show the noncortical row.
    gl = np.where(ls, ls+360, lc)
    aal = rows(ROOT/'configs/coordinates/ABIDE_AAL116.tsv')
    na, za, aa, la = project(nib.load(args.aal), [int(r['label_key']) for r in aal], images)
    atlases = [('Glasser379', [r['ROI'] for r in glasser], np.r_[nc,ns], np.r_[zc,zs], np.r_[ac,a_s], gl),
               ('AAL116', [r['label'] for r in aal], na, za, aa, la)]
    details = dict(source_sha256={p.name: sha(p) for p in (ZMAP, args.stat, args.cortex, args.sub, args.aal)},
                   display_overlapping_voxels=int(np.count_nonzero(ls*lc)), atlases={})
    for name, names, counts, means, likelihood, labels in atlases:
        w = means/means.sum()
        assert np.isfinite(w).all() and np.isclose(w.sum(), 1) and np.all((0 <= likelihood)&(likelihood <= 1))
        assert set(np.unique(labels)) == set(range(len(names)+1))
        if name == 'Glasser379':
            diff = max(abs(w-np.array([float(r['working_memory']) for r in glasser])))
            assert diff < 1e-12
            details['existing_W_max_error'] = float(diff)
        records = [dict(row=i, ROI=r, n_template_voxels=int(c), mean_positive_z=m, W=v, mean_ALE=a)
                   for i,(r,c,m,v,a) in enumerate(zip(names,counts,means,w,likelihood),1)]
        save(OUT/(name+'.tsv'), records)
        for field, vmax in [('W', max(w)), ('mean_ALE', max(max(x[4]) for x in atlases))]:
            lut = np.array([np.nan, *[r[field] for r in records]], dtype='float32')
            volume = nib.Nifti1Image(lut[labels], z.affine, header=z.header.copy())
            volume.set_data_dtype(np.float32)
            volume.header.set_intent('none')
            volume.to_filename(OUT/f'{name}_{field}.nii.gz')
            planes = figure(name, field, records, labels, z.affine, vmax)
        details['atlases'][name] = dict(rows=len(names), displayed_rows=len(names), axial_z_mm=planes,
                                       sum_W=float(w.sum()), max_mean_ALE=float(max(likelihood)))
    (OUT/'projection.json').write_text(json.dumps(details, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('stat', 'cortex', 'sub', 'aal'):
        p.add_argument(key, type=Path)
    main(p.parse_args())
