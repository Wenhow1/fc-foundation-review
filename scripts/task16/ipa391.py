"""Reconcile original BHA2 volume labels with the deposited anatomical table."""
import argparse
import csv
from pathlib import Path

import numpy as np

from geometry import geometry


def main(source, output):
    with (source/'iPA_391.csv').open() as f:
        rows = {int(r['ROI_number']): r for r in csv.DictReader(f)}
    assert set(rows) == set(range(1, 392))
    def metadata(key, center, count):
        row = rows[key]
        author = [float(row[k]) for k in ('X_MNI','Y_MNI','Z_MNI')]
        assert count == int(row['VOL']) and np.linalg.norm(center-author) < 0.001
        cortical = sum(float(v) for k,v in row.items() if k.endswith(('_L','_R')) and not k.startswith('Subcortical'))
        deep = float(row['Subcortical_L']) + float(row['Subcortical_R'])
        assert abs(cortical + deep - 1) < 1e-5
        tissue = 'subcortex' if deep > 0.5 else ('cortex' if cortical > 0.5 else 'unresolved')
        return dict(label=f'iPA391_{key}', tissue=tissue, author=author,
                    evidence='Author ROI_number and VOL match; BOLD-to-timeseries exporter pending')
    geometry(source, 'iPA_391.nii.gz', 391, metadata, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    main(**vars(parser.parse_args()))
