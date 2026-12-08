"""Batch-4 diagnostic on Clean training records, with independent fixed validation probes."""
import fcntl
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def run(args, model, data, root, validate, dump, digest):
    assert args.batch == 4 and args.arm == 'full' and args.weight == .1
    steps = 400
    lr_peak = .001 * args.lr_factor
    warm = math.ceil(len(data.train)/args.batch) * args.warm_epochs
    target = root/'stability400'/f'lr{lr_peak:g}-warm{warm}'
    target.mkdir(parents=True, exist_ok=True)
    lock = (target/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    bind = dict(clean=digest(root/'private/Clean.json'), code=digest(root/'v2_model.py'),
                entry=digest(Path(__file__)), steps=steps, weight=args.weight, warm_steps=warm, peak_lr=lr_peak)
    order = np.random.RandomState(12).permutation(len(data.train))
    hold = np.random.RandomState(121).choice(data.validation,8,replace=False).tolist()
    opt = torch.optim.AdamW(model.parameters(),lr=lr_peak,weight_decay=.01)
    last = target/'last.pt'
    records, raw, first = [], [], 0
    if last.exists():
        ck = torch.load(last, map_location='cpu',weights_only=False)
        assert ck['bind'] == bind
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        records, raw, first = ck['records'], ck['raw'], ck['step']
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state(ck['cuda_rng'])
        del ck
    else:
        records.append(dict(step=0,val_recon=validate(model,data,hold)))
    start=time.monotonic()
    for step in range(first+1,steps+1):
        model.train()
        people = [data.train[i] for i in order[(step-1)*4:step*4]]
        batch=[view for person in people for view in data.pair(person,1,model.arm)]
        lr=lr_peak*step/warm
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total,recon,sim,z=model.objective(batch,args.weight)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        raw.append(dict(step=step,reconstruction=recon.item(),similarity=sim.item(),
                        z_std=z.std(dim=0,unbiased=False).mean().item(),lr=lr))
        if step==1 or step%50==0:
            rec=dict(step=step,seconds=time.monotonic()-start,lr=lr,metrics=raw[-1])
            if step%50==0:
                rec['window']={k:float(np.mean([r[k] for r in raw[-50:]])) for k in ('reconstruction','similarity','z_std')}
                rec['val_recon']=validate(model,data,hold)
                records.append(rec)
                tmp=last.with_suffix('.tmp')
                torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),records=records,raw=raw,step=step,
                                bind=bind,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
                tmp.replace(last)
            dump(target/'status.json',rec)
            dump(target/'summary.json',dict(config=bind,records=records))
            print(json.dumps(rec,allow_nan=False),flush=True)
    dump(target/'raw_steps.json',raw)
    dump(target/'done.json',dict(step=steps,weight=args.weight))
