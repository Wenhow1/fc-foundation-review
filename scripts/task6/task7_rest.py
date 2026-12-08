"""Paired internal REST1 and REST2 evaluation; individual errors stay on AutoDL."""
import os
from pathlib import Path
import numpy as np,torch
import design_rest2_72 as reg

def run(job,model,sha):
    from v2_production_worker import paired
    root=Path('/root/autodl-tmp/fc')
    a,b,coords,baseline,_,overlap=reg.inputs_and_reference(archive_root=root/'data',roster_root=root/'runs/task6/split-design')
    assert max(overlap.values())==0
    ref=root/'runs/task6-budget-rest2-1203/private/reference'
    dest=job/'rest72';dest.mkdir(exist_ok=True)
    controls=[];scores=[]
    with torch.inference_mode():
        for i,(first,second) in enumerate(zip(a,b)):
            old=reg.read(ref/f'person-{i:03d}.json')
            assert old['key']==list(first['subject_key'])
            controls.append(old['mse'])
            p=dest/f'person-{i:03d}.private.json'
            if not p.exists():reg.save(p,dict(weight=sha,errors=reg.score(model,first,second,coords,smoke=i==0)))
            result=reg.read(p);assert result['weight']==sha
            scores.append(result['errors'])
    reg.save(dest/'aggregate.json',paired(np.array(scores),np.array(controls),baseline)['overall'])
