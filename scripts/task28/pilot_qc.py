"""School-only header check on the fixed pilots, exposing aggregate ranges."""
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from extract import template
from prepare import PRIVATE


def main():
    groups = defaultdict(list)
    for row in json.loads((PRIVATE / "pilot.json").read_text()):
        b, t = (nib.load(row[key]) for key in ["bold", "t1"])
        tr = float(json.loads(Path(row["json"]).read_text())["RepetitionTime"])
        assert len(b.shape) == 4 and len(t.shape) == 3
        assert b.header.get_xyzt_units()[1] == "sec" and np.isclose(b.header.get_zooms()[3], tr, atol=.001)
        assert b.shape[3]*tr >= 180
        for img in (b,t):
            assert np.isfinite(img.affine).all() and abs(np.linalg.det(img.affine[:3,:3])) > 0
        groups[row["dataset"]].append((b.shape[3], tr))
    result = {k: dict(people=len(v), min_frames=min(x[0] for x in v),
                      max_frames=max(x[0] for x in v), tr_seconds=sorted({x[1] for x in v}))
              for k,v in groups.items()}
    result["atlas_checks"] = {a: template(a)[-1] for a in ("AAL116","CC200")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
