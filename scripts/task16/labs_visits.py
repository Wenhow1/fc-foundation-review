"""Audit only A10 Connectome visits and index the earliest available visit per person."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat

base = Path('/data2/project-user/neurostorm_2d/fc_foundation/intake_20261110/extracted/A10')
root, = base.glob('Connectome.zip_*/Connectome')
visits = defaultdict(list)
diagonal = set()
profiles = defaultdict(list)
valid_visits = 0
for p in sorted(root.glob('T[0-9][0-9]/*.mat')):
    assert p.stem.isdigit() and whosmat(p) == [('connectome', (300, 300), 'double')]
    matrix = loadmat(p)['connectome']
    assert np.isfinite(matrix).all() and np.allclose(matrix, matrix.T, rtol=0, atol=1e-8)
    diagonal.update(np.unique(matrix.diagonal()).tolist())
    profile = "near_one" if np.allclose(matrix.diagonal(), 1.) else "five" if np.all(matrix.diagonal()==5.) else "mixed"
    off = matrix[np.triu_indices(300, 1)]
    profiles[profile].append(float(np.max(np.abs(off))))
    visits[p.stem].append(str(p))
    valid_visits += 1
assert all(len(v) == len({Path(p).parent.name for p in v}) for v in visits.values())
manifest = {k: dict(selected=v[0], all_visits=v) for k,v in visits.items()}
Path('private/labs_visits.json').write_text(json.dumps(manifest, indent=2))
summary = dict(people=len(visits), valid_visits=valid_visits, repeated_visits_hist=dict(sorted(Counter(map(len,visits.values())).items())),
               diagonal_values=sorted(diagonal), paired_ts_people=0, admitted_people=0, admitted_views=0)
summary['numeric_profiles'] = {k: dict(visits=len(v), peak_abs_edge=max(v), visits_with_abs_edge_over_one=sum(x>1 for x in v)) for k,v in profiles.items()}
Path('results/labs.json').write_text(json.dumps(summary, indent=2)+'\n')
