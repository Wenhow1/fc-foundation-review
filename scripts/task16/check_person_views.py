"""Independently read back every new person-level file against its eligible source runs."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from replay import PROJECT, RELEASE, candidate_ids

records = {}
for n in (268, 368, 391):
    root = Path(f'private/person_views_{n}')
    cohort, field = ('A07','ID') if n == 391 else ('A09','participant_id')
    ids = candidate_ids(cohort, field)
    assert {p.stem for p in root.glob('*.npy')} == ids
    inventory, hist = {}, Counter()
    max_error = 0.
    for person in sorted(ids):
        if n == 391:
            base, = (PROJECT/'intake_20261110/extracted/A07').glob('*/data/iPA_391/fc')
            files = [base/f'fc_{person}.csv']
        else:
            base = RELEASE / f'A09/source/derivatives/MC_Shen{n}' / person / 'ses-01/func'
            files = sorted(base.glob(f'*_task-rest_run-*_atlas-shen{n}_desc-bis_matrix.tsv'))
        used, statuses = [], {}
        for p in files:
            if p.stat().st_size == 0:
                statuses[str(p)] = 'empty'
                continue
            values = np.loadtxt(p)
            np.fill_diagonal(values, 0)
            if np.any(np.max(np.abs(values), axis=1)==0):
                statuses[str(p)] = 'zero_profile'
                continue
            statuses[str(p)] = 'included'
            used.append(values if n == 391 else np.tanh(values))
        expected = sum(used) / len(used)
        np.fill_diagonal(expected, 1.)
        stored = np.load(root/f'{person}.npy', allow_pickle=False)
        assert stored.shape == (n,n) and np.array_equal(stored, expected.astype('float32'))
        max_error = max(max_error, float(np.max(np.abs(stored-expected))))
        hist[len(used)] += 1
        inventory[person] = statuses
    Path(f'private/run_manifest_{n}.json').write_text(json.dumps(inventory,indent=2))
    records[n] = dict(people=len(ids), used_run_count_hist=dict(sorted(hist.items())), float32_max_abs_rounding=max_error)
Path('results/person_views_check.json').write_text(json.dumps(records, indent=2)+'\n')
