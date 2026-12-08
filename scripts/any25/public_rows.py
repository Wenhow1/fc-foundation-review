"""Print completed aggregate cells only. No roster or participant scores are opened."""
from pathlib import Path
import json,math
out=[]
for seed in (11,12,13):
    for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
        d=Path('/root/autodl-tmp/fc/runs/any_atlas')/f's{seed}'/task
        for method in ('raw','flat','mean','12','17','116','254','488'):
            for file in sorted(d.glob(method+'_*.json')):
                rep,protocol,mode=file.stem.split('_',2)
                for head,targets in json.loads(file.read_text()).items():
                    for target,row in targets.items():
                        assert set(row)=={'AUROC','ACC','BA'} and all(0<=v<=1 for v in row.values())
                        out.append([seed,task,rep,protocol,mode,head,target,*[row[k] for k in ('AUROC','ACC','BA')]])
print(json.dumps(out,allow_nan=False))
