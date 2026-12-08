"""Build the author reference table; release-specific XMLG is still missing."""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np

from geometry import geometry


def main(source, output):
    filename = 'Shen_1mm_368_parcellation.nii.gz'
    native = nib.load(source/'yale368.nii.gz')
    standard = nib.load(source/filename)
    # The legacy file stores the AP axis in reverse and lacks a usable MNI origin.
    assert np.array_equal(np.asanyarray(native.dataobj)[:, ::-1, :], np.asanyarray(standard.dataobj))
    with (source/'shen_368_BAindexing_MNI').open() as f:
        rows = csv.reader(f)
        next(rows)
        locations = {int(r[0]): (r[1].strip(), np.array(r[2:5], dtype=float)) for r in rows}
    assert set(locations) == set(range(1, 369))
    def metadata(key, center, count):
        name, coords = locations[key]
        assert np.linalg.norm(center-coords) < 1.6
        if key == 368:
            tissue = 'brainstem'
        elif key >= 342:
            tissue = 'cerebellum'
        elif key >= 328:
            tissue = 'subcortex'
        else:
            tissue = 'cortex'
        return dict(label=f'Shen368_{key}_{name}', tissue=tissue, author=coords,
                    evidence='Reference template row only; release-specific grid not established')
    geometry(source, filename, 368, metadata, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    main(**vars(parser.parse_args()))
