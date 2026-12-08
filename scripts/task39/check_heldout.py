"""CPU smoke for unseen diagnostics, with synthetic features and signed panel counts."""
from collections import Counter
import json
import numpy as np
from heldout39 import ref,summarize

if __name__=="__main__":
    x=np.eye(4)
    data={("72","mock",a): {str(i):v for i,v in enumerate(x)} for a in ("A","B","C")}
    rows,pts=summarize(data)
    assert len(rows)==12 and len(pts)==4 and all(v==0 for _,_,v in pts)
    assert all(r["top1"]==r["top5"]==1 for r in rows)
    counts=Counter(panel for panel,ds,key,views in ref.panels() if len(views)>=2)
    assert counts["72"]==72 and 0<counts["217"]<=217
    print(json.dumps(dict(eligible_people=counts,synthetic_directions_and_modes=len(rows),
                          scored_real_checkpoints=0),indent=2))
