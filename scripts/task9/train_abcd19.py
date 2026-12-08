"""Run the fixed 2×2 budgets through the same one-layer no-SimSiam trainer."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from abcd19 import ARMS
from seed12 import REFERENCES
from train14 import single_layer

D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from budget_schedule import roster_blocks


def batches(keys,spec,mode):
    batch=16
    if mode!='train':
        block=[(keys[i:i+batch],1) for i in range(0,len(keys),batch)]
        return [block]*20
    assert len(keys)==spec['people'] and len(keys)==len(set(keys))
    per_block=spec['total']//20
    if spec['cohort']=='design-abcd' and per_block==233:
        schedule=roster_blocks(keys,3717,20)
        counts=Counter(k for b in schedule for k in b)
        assert set(counts)==set(keys) and max(counts.values())-min(counts.values())<=1
        blocks=[[(chunk[i:i+batch],p) for i in range(0,len(chunk),batch)]
                for p,chunk in enumerate(schedule,1)]
    else:
        stream=[]
        passes=math.ceil(spec['total']/math.ceil(len(keys)/batch))
        for p in range(1,passes+1):
            order=np.random.RandomState(11+p).permutation(len(keys))
            chunk=[keys[i] for i in order]
            stream.extend((chunk[i:i+batch],p) for i in range(0,len(chunk),batch))
        stream=stream[:spec['total']]
        blocks=[stream[i:i+per_block] for i in range(0,len(stream),per_block)]
    assert len(blocks)==20 and all(len(b)==per_block for b in blocks)
    return blocks


def main():
    tag,mode=sys.argv[1:3]
    assert tag in ARMS and mode in ('smoke','measure','train')
    spec=ARMS[tag]
    if mode!='smoke':
        budget=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
    trainer=T/'v2_train.py'
    source=trainer.read_text()
    replacements={
        'model = V2(args.arm).to(device)':'model = single_layer().to(device)',
        'and args.arm != "full":':'and args.arm not in ("full","noSim"):',
        'rate=.00025 if args.stress else .0001':'rate=.00005',
        "d=isolated_directory(args,original) if repairing else original":
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry),registered_budget=spec)",
        "if args.cohort in ('clean-abcd','design-abcd'):keys += [k for k in data.train if k.startswith('ABCD/')][:2]":
            "if args.cohort=='design-abcd':keys += [k for k in data.train if k.startswith('ABCD/')][:2]",
        '    nsteps=math.ceil((len(blocks[0]) if blocks else len(keys))/args.batch);history=[];best=math.inf;step=0':
            "    windows=batches(keys,spec,args.mode)\n"
            "    if args.mode=='train':\n"
            "        signature=hashlib.sha256(json.dumps(windows,separators=(',',':')).encode()).hexdigest()\n"
            "        exposures=Counter(k.split('/')[0] for block in windows for who,_ in block for k in who)\n"
            "        dump(d/'schedule.json',dict(updates=sum(map(len,windows)),warmup=spec['warm'],fingerprint=signature,exposures=exposures))\n"
            "    nsteps=len(windows[0]);history=[];best=math.inf;step=0",
        '        start=time.monotonic();epoch_keys=blocks[epoch-1] if blocks else keys':
            '        start=time.monotonic();window=windows[epoch-1];total_people=sum(len(w) for w,_ in window)',
        '        order=range(len(epoch_keys)) if blocks else np.random.RandomState(args.seed+epoch).permutation(len(keys))':'',
        '        for b in range(0,len(epoch_keys),args.batch):\n            people=[epoch_keys[i] for i in order[b:b+args.batch]]':
            '        for b,(people,pair_epoch) in enumerate(window):\n            if args.mode!=\'train\':pair_epoch=epoch',
        'else:batch.extend(data.pair(who,epoch,args.arm))':'else:batch.extend(data.pair(who,pair_epoch,args.arm))',
        "warm=(801 if args.cohort=='design-abcd' else 233) if args.stable and args.mode=='measure' else (233 if args.stable and args.mode=='smoke' else nsteps)":
            "warm=spec['warm']",
        "max(1,(epochs-1)*warm)":"(spec['total']-warm)",
        'expected=rate*args.batch*step/233':'expected=rate*args.batch*step/warm',
        'b+args.batch>=len(epoch_keys)':'b+1==len(window)',
        'people_in_epoch=count, people_total=len(keys)':'people_in_epoch=count, people_total=total_people',
    }
    for old,new in replacements.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','noSim','--seed',str(12 if tag in REFERENCES else 11),
              '--batch','16','--cohort',spec['cohort'],'--through',os.environ.get('THROUGH','20')]
    exec(compile(source,str(trainer),'exec'),dict(globals(),__file__=str(trainer),entry=Path(__file__),tag=tag,spec=spec))


if __name__=='__main__':
    main()
