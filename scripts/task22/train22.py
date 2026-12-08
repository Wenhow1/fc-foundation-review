"""Reuse Task 19 scheduling and the registered trainer for Task 22's isolated jobs."""
import copy
import inspect
import os
from pathlib import Path
import subprocess
import sys

D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import torch
from torch import nn

import train_abcd19 as budget_trainer
from train14 import run as train_original, single_layer
from train_task21 import inputs_for
from task21 import PFOLD
from v2_model import V2, inputs
from task22.registry import ALLV, CAP25, CONTINUATIONS, DEPTH, DEPTH_REPLICA, JOBS, LR_JOBS, LR_RATES, Z3, Z5, job, read, spec
from task22.zscore import normalize


def model_for(tag):
    if tag in (*DEPTH,DEPTH_REPLICA):
        model = V2('noSim')
        if tag=='2L-PFold':
            model.profiles = nn.ModuleDict({a:nn.Linear(2*(m.in_features-1),512,bias=False)
                                            for a,m in model.profiles.items()})
        if tag=='2L-CoordLin':
            model.position[1] = nn.Identity()
    else:
        model = single_layer()
        if tag.startswith('Z2-'):
            model.profiles['ABCD_Shen268'] = copy.deepcopy(model.profiles['Shen268'])
    return model


def features(tag,key,features):
    atlas,fc,xyz = features
    if tag==Z5:
        return atlas,normalize(fc),xyz
    if not key.startswith('ABCD/') or not (tag.startswith('Z1-') or tag.startswith(Z3)):
        return features
    assert atlas=='Shen268' and len(fc)==268
    if tag.startswith(Z3):
        return atlas,normalize(fc),xyz
    n = len(fc)
    mu = (fc.sum(dtype=torch.float64) - fc.diag().sum(dtype=torch.float64))/(n*(n-1))
    next_fc = fc-mu.to(fc.dtype)
    next_fc.diagonal().copy_(fc.diag())
    return atlas,next_fc,xyz


def graph(tag,key,args,drop):
    build = inputs_for(PFOLD) if tag=='2L-PFold' else inputs
    a,x,g = build(*args,drop and tag!='2L-NM0')
    if tag.startswith('Z2-') and key.startswith('ABCD/'):
        assert a=='Shen268'
        a = 'ABCD_Shen268'
    return a,x,g


def run(tag,mode):
    modes = ('smoke','measure','train')
    assert tag in (*JOBS,DEPTH_REPLICA) and mode in modes
    if tag==ALLV:
        if mode=='measure' and 'ALLV_MEASURE_CASE' not in os.environ:
            from external16.protocol import write
            from task22.allviews import measured_keys
            folder=job(tag)/mode
            cases=('nodes','padded') if measured_keys('nodes')!=measured_keys('padded') else ('nodes',)
            reports={}
            for case in cases:
                subprocess.run(['bash',str(Q/'run.sh'),'task22/train22.py',tag,mode],check=True,
                               env=dict(os.environ,ALLV_MEASURE_CASE=case))
                reports[case]=read(folder/case/'peak.json')
            peak=max(reports.values(),key=lambda r:r['peak_reserved'])
            write(folder/'peak.json',dict(**peak,cases=reports))
            return
        return train_original(tag,mode,rate=5e-5,all_views=True)
    if tag in LR_JOBS:
        return train_original(tag,mode,rate=LR_RATES[tag])
    if tag in CONTINUATIONS:
        from task22.continue22 import run as resume
        return resume(tag,mode)
    source = inspect.getsource(budget_trainer.main)
    if tag in CAP25:
        # Design Clean excludes ABIDE-II, so the normal smoke selection can
        # contain only two Clean people. Pick a third signed Clean person.
        from_text="[k for k in keys if k.startswith('ABIDE-I/')][:2]"
        to_text="[k for k in keys if k.startswith('ABIDE-I/')][:3]"
        boundary="    }\n    for old,new in replacements.items():"
        assert source.count(boundary)==1
        source=source.replace(boundary,f"        {from_text!r}: {to_text!r},\n"+boundary)
    # Preserve the task-19 batch schedule, warmup and cosine geometry.
    edits = {
        "tag,mode=sys.argv[1:3]": "tag,mode=task22_tag,task22_mode",
        "assert tag in ARMS and mode in ('smoke','measure','train')": "",
        "spec=ARMS[tag]": "spec=registered",
        "'model = single_layer().to(device)'": "'model = task22_model(task22_tag).to(device)'",
        "'rate=.00005'": "'rate=task22_rate'",
        "cfg.update(task11=tag,entry_sha=digest(entry),registered_budget=spec)":
            "cfg.update(task11=tag,task22=True,entry_sha=digest(entry),registered_budget=spec)",
        "    }\n    for old,new in replacements.items():": (
            "        '        a,fc,xyz=data': '        a,fc,xyz=task22_features(task22_tag,key,data)',\n"
            "        'g = inputs(*args, not validation and arm != \"noNodeMask\")':"
            " 'g = task22_graph(task22_tag,key,args,not validation and arm != \"noNodeMask\")',\n"
            "        '        print(json.dumps(record),flush=True)': "
            " '        print(json.dumps(record),flush=True)\\n'"
            " '        if os.environ.get(\"TASK22_SCHOOL_GUARD\")==\"1\" and args.mode==\"train\" and epoch<epochs:\\n'"
            " '            if torch.cuda.mem_get_info()[0] < 2*2**30: raise SystemExit(75)',\n"
            "    }\n    for old,new in replacements.items():"),
        "str(12 if tag in REFERENCES else 11)": "str(task22_seed)",
        "entry=Path(__file__),tag=tag,spec=spec":
            "entry=task22_entry,tag=tag,spec=spec",
    }
    for old,new in edits.items():
        assert source.count(old)==1,old
        source = source.replace(old,new)
    context = dict(vars(budget_trainer),__name__="__main__",task22_tag=tag,task22_mode=mode,registered=spec(tag),
                   task22_model=model_for,task22_features=features,task22_graph=graph,
                   task22_seed=12 if tag==DEPTH_REPLICA else 11,
                   task22_rate=2.5e-5 if tag=='2L-lowLR' else 5e-5,task22_entry=Path(__file__))
    if tag in CAP25 and mode!='measure':
        from task22.cap25 import batches
        context['batches']=batches
    exec(compile(source,inspect.getsourcefile(budget_trainer),'exec'),context)
    context['main']()


if __name__=='__main__':
    run(*sys.argv[1:3])
