"""Compare a genuinely held-out replay with the previously frozen S2 seed-11 probe."""
import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[1]
new = base/'private/V4_11/sz_cobre'
old = base.parent/'task30/private/fits/t30-r3-sz_cobre-probe-s11'
largest = 0.
for k in range(5):
    with np.load(new/f'fold{k}.npz') as actual, np.load(old/f'fold{k}.npz') as previous:
        p = actual['test']
        reference = previous['p'][:, 1]
        np.testing.assert_allclose(p, reference, rtol=1e-5, atol=1e-6)
        largest = max(largest, float(np.max(np.abs(p-reference))))
        assert np.isfinite(actual['inner']).all()
(base/'reports/pilot.json').write_text(json.dumps({'cohort':'sz_cobre','arm':'V4_11',
    'outer_folds':5,'n':127,'maximum_absolute_probability_difference':largest}, indent=2)+'\n')
