"""Build nested equal-weight ROI groups from atlas metadata alone."""
import argparse
import csv
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass


def make_blocks(volume, table, destination):
    assert hashlib.sha256(volume.read_bytes()).hexdigest() == '407918a9777d3104f838a6d2b18d860e9bc268592c3edc96186e1f256b324aba'
    assert hashlib.sha256(table.read_bytes()).hexdigest() == 'f0816e1ab8152fe0f3528260f6cc4ce573d477a6126576959e4f9e4e886da310'
    with table.open() as handle:
        rows = sorted(csv.DictReader(handle, delimiter='\t'), key=lambda r: int(r['ABIDE_row_1based']))
    np.testing.assert_array_equal([int(r['ABIDE_row_1based']) for r in rows], np.arange(1, 361))
    keys = np.array([int(r['volume_key']) for r in rows])
    assert len(set(keys)) == 360
    img = nib.load(volume)
    data = np.asarray(img.dataobj)
    assert np.all(np.isin(keys, np.unique(data)))
    ijk = center_of_mass(np.ones(data.shape, dtype=np.uint8), data, keys)
    xyz = nib.affines.apply_affine(img.affine, ijk)
    hemis = np.array([r['ROI'].split('_')[0] for r in rows])
    assert set(hemis) == {'L', 'R'} and np.isfinite(xyz).all()
    np.testing.assert_array_equal(hemis == 'L', xyz[:, 0] < 0)
    nets = np.array([int(r['network_1based']) for r in rows])
    blocks = [np.flatnonzero((nets == g) & (hemis == h)) for g in range(1, 13) for h in ('L', 'R')]
    assert all(len(ids) for ids in blocks)
    groups = {}
    for target in (24, 48, 96):
        while len(blocks) < target:
            i = max(range(len(blocks)), key=lambda j: (len(blocks[j]), -min(blocks[j])))
            ids = blocks.pop(i)
            coords = xyz[ids] - xyz[ids].mean(axis=0)
            _, axes = np.linalg.eigh(coords.T @ coords)
            axis = axes[:, -1]
            axis *= np.sign(axis[np.argmax(np.abs(axis))])
            order = ids[np.lexsort((ids, coords @ axis))]
            mid = len(ids) // 2
            blocks.extend([order[:mid], order[mid:]])
        assignment = np.full(360, -1)
        for j, ids in enumerate(sorted(blocks, key=min), start=1):
            assert len(np.unique(nets[ids])) == len(np.unique(hemis[ids])) == 1
            assert np.all(assignment[ids] == -1)
            assignment[ids] = j
        assert np.all(assignment > 0)
        groups[target] = assignment
    with destination.open('w') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['ABIDE_row', 'ROI', 'network', 'volume_key', 'x_mm', 'y_mm', 'z_mm', 'K24', 'K48', 'K96'])
        for i, row in enumerate(rows):
            writer.writerow([i + 1, row['ROI'], nets[i], keys[i], *xyz[i], *(groups[k][i] for k in groups)])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('volume', 'table', 'destination'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    make_blocks(args.volume, args.table, args.destination)
