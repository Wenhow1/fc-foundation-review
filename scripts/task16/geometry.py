"""Create ledger rows in template-key order using every voxel in the original support."""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import find_objects

SERVER = Path('/data2/project-user/neurostorm_2d/fc_foundation/task16_atlas_order_20261118/sources')
REPO = Path(__file__).resolve().parents[2]


def geometry(source, filename, n, metadata, output):
    image = nib.load(source/filename)
    data = np.squeeze(np.asanyarray(image.dataobj))
    assert data.ndim == 3 and np.array_equal(np.unique(data), np.arange(n+1))
    labels = data.astype(np.int32)
    with (REPO/'configs/coordinates/ABIDE_CC200.tsv').open() as existing:
        fields = next(csv.reader(existing, delimiter='\t'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for key, box in enumerate(find_objects(labels), 1):
            ijk = np.argwhere(labels[box] == key) + [s.start for s in box]
            xyz = nib.affines.apply_affine(image.affine, ijk)
            center = xyz.mean(axis=0)
            hemi = 'bilateral' if xyz[:,0].min() < 0 < xyz[:,0].max() else ('L' if center[0]<0 else 'R')
            info = metadata(key, center, len(xyz))
            chosen = info.pop('center', center)
            author = np.asarray(info.pop('author'))
            distance = float(np.linalg.norm(center-author))
            row = dict(fc_row=key, label_key=key, hemisphere=hemi, vertices=0, voxels=len(xyz),
                       support_path=str(SERVER/filename), support_selector=f'label=={key}',
                       coordinate_source='MNI volume voxel-center mean', **dict(zip(('x_mm','y_mm','z_mm'), chosen)),
                       **dict(zip(('author_x','author_y','author_z'), author)), distance_mm=distance)
            row.update(info)
            writer.writerow(row)


def shen268(source, output):
    rois = json.loads((source/'shen.json').read_text())['rois']
    lobes = json.loads((source/'humanmni.json').read_text())['labels']['data'][0]
    assert len(rois) == 268 and lobes['name'] == 'Lobes'
    def metadata(key, center, count):
        roi = rois[key-1]
        xyz = [roi[k] for k in ('x','y','z')]
        assert np.linalg.norm(center-xyz) < 0.01
        lobe = lobes['labels'][str(roi['attr'][0])]
        tissue = dict(Cerebellum='cerebellum', Subcortical='subcortex', Brainstem='brainstem').get(lobe.split('-')[1],'cortex')
        return dict(label=f'Shen268_{key}', tissue=tissue, author=xyz,
                    evidence=f'BIS ROI {key-1}; template key {key}; BioImage Suite lobe {lobe}')
    geometry(source, 'shen268.nii.gz', 268, metadata, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    shen268(**vars(parser.parse_args()))
