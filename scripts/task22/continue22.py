"""Fork a signed E20 training state, preserving weights, Adam state and RNG."""
import hashlib
import inspect
import os
from pathlib import Path
import sys

import torch

from task22.registry import C2_FINAL_SHA, C2_PARENT, CONTINUATIONS, job, read
import v2_train


def file_sha(path):
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda:stream.read(2**20),b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def train_parent(tag, cfg):
    parent_tag = CONTINUATIONS[tag]
    path = C2_PARENT if parent_tag=='C2' else job(parent_tag)/'train/last.pt'
    sha = file_sha(path)
    if parent_tag=='C2':
        assert sha==C2_FINAL_SHA
    else:
        done = read(path.with_name('done.json'))
        assert done['epoch']==20 and done['updates']==4660
        assert sha==file_sha(path.with_name('epoch_020.pt'))
    ck = torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    stamp = ('arm','batch','weight','seed','split','cohort','decoder')
    assert all(cfg[k]==ck['config'][k] for k in stamp)
    assert ck['epoch']==len(ck['history'])==20 and ck['step']==ck['history'][-1]['updates']==4660
    assert ck['optimizer']['state'] and ck['rng'] is not None and ck['gpu_rng'] is not None
    adam_steps = max(int(v['step']) for v in ck['optimizer']['state'].values())
    assert adam_steps==4660
    origin = ck['config']['lr_per_person']
    assert origin==(1e-4 if parent_tag=='C2' else 5e-5)
    lineage = dict(parent=parent_tag,parent_sha256=sha,parent_epoch=20,parent_updates=4660,
                   parent_adam_steps=adam_steps,prior_lr_per_person=origin,
                   lr_per_person=origin/2,warmup_updates=233,total_new_updates=4660)
    return ck,lineage


def run(tag,mode):
    assert mode in ('smoke','measure','train')
    if mode!='smoke':
        budget=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
    src = inspect.getsource(v2_train.main)
    edits = {
        "d=isolated_directory(args,original) if repairing else original":
            """d=child_job/args.mode
    parent_ck,lineage=checked_parent(child_tag,cfg)
    rate=lineage['lr_per_person']
    cfg.update(task11=child_tag,continuation=lineage,epochs=22 if args.mode=='smoke' else 40,
               lr_per_person=rate,entry_sha=digest(child_entry))""",
        "    ck=None\n    probe=None": "    ck=parent_ck\n    del parent_ck\n    probe=None",
        "        del ck\n    if repairing:": """        if not local_last:
            # Keep source epochs for provenance; best is chosen among the continuation epochs.
            assert step==lineage['parent_updates'] and len(history)==lineage['parent_epoch']
            best=math.inf
            assert max(int(v['step']) for v in opt.state.values())==lineage['parent_adam_steps']
            dump(d/'parent.json',lineage)
        del ck
    if repairing:""",
        "            epochs=20 if args.stable else cfg['epochs']\n            scale=step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,(epochs-1)*warm)))":
            """            warm=lineage['warmup_updates']
            phase_step=step-lineage['parent_updates']
            scale=phase_step/warm if phase_step<=warm else .5*(1+math.cos(
                math.pi*(phase_step-warm)/(lineage['total_new_updates']-warm)))""",
        "expected=rate*args.batch*step/233": "expected=rate*args.batch*phase_step/233",
        "if args.stable and step==1:": "if args.stable and phase_step==1:",
    }
    for old,new in edits.items():
        assert src.count(old)==1,old
        src=src.replace(old,new)
    through=os.environ.get('THROUGH','22' if mode=='smoke' else '40')
    sys.argv = ['v2_train.py',mode,'--stable','--decoder','tanh','--arm','noSim','--seed','11',
                '--batch','16','--cohort','design-clean','--through',through]
    env = dict(vars(v2_train),child_job=job(tag),child_tag=tag,child_entry=Path(__file__),
               checked_parent=train_parent)
    exec(compile(src,inspect.getsourcefile(v2_train),'exec'),env)
    env['main']()
