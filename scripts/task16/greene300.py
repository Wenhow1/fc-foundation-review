"""Use the original Greene atlas file order and the author's voxelized supports."""
import argparse
import csv
from pathlib import Path

import numpy as np

from geometry import geometry


def main(source, output):
    with (source/'coordinates.txt').open() as f:
        coords = list(csv.DictReader(f, delimiter=' '))
    anatomical = np.loadtxt(source/'anatomical.txt', skiprows=1, dtype=int)
    assert len(coords) == len(anatomical) == 300
    def metadata(key, center, count):
        row = coords[key-1]
        xyz = [float(row[k]) for k in ('x','y','z')]
        assert np.linalg.norm(center-xyz) < 0.15
        region = anatomical[key-1]
        tissue = 'cortex' if region < 3 else ('cerebellum' if region == 7 else 'subcortex')
        return dict(label=f'Greene300_{key}_{row["netName"]}', tissue=tissue, center=xyz, author=xyz,
                    coordinate_source='Original Greene MNI sphere center',
                    evidence=f'Author atlas row {key}; radius {row["radius(mm)"]} mm; LABS FC order pending')
    geometry(source, 'Greene.nii', 300, metadata, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    main(**vars(parser.parse_args()))
