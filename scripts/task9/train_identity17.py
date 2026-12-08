"""Run the registered InfoNCE weights via the existing Task 7 trainer."""
import copy
import json
import os
from pathlib import Path
import sys

import torch

from identity17 import ARMS

D = Path(__file__).resolve().parent
T = D.parent / 'task7-stable'
sys.path.insert(0, str(T))
from formal_bn import FormalBN
from identity_model import Identity, ident, site_order
from v2_model import V2
from seed12 import REFERENCES


def policy():
    r=json.loads((D/'id13-v2/B11.json').read_bytes())
    return any(abs(r[k]['all']['top1']-r[k]['full']['top1'])>=.10
               for k in ('same','cross') if r[k].get('full'))


def task17_model(tag, constant=None):
    if constant is None:
        constant=policy()
    if ARMS[tag][1]=='ID1a':
        return Identity(constant=constant,depth=2,hard_negatives=True)
    # Preserve C3ns construction and RNG. Only the otherwise unused projector changes.
    model=Identity.__new__(Identity)
    V2.__init__(model,'noSim')
    model.layers=model.layers[:1]
    model.norms=model.norms[:1]
    model.constant=constant
    model.hard_negatives=True
    with torch.random.fork_rng(devices=[]):
        model.projector=FormalBN('full','region').projector
    model.key=copy.deepcopy(model)
    model.key.requires_grad_(False)
    model.register_buffer('bank',torch.zeros(4096,1024))
    for field in ('person','site','atlas'):
        model.register_buffer('bank_'+field,torch.full((4096,),-1,dtype=torch.long))
    model.register_buffer('cursor',torch.zeros((),dtype=torch.long))
    model.stats=[]
    return model


def verify_roster(data):
    from external16.protocol import identity
    from gps_baseline_v1 import dev_data

    split=D.parent/'task6/split-design'
    tests=json.loads((split/'site-tests.json').read_bytes())
    external=[r['key'] for rows in tests.values() for r in rows]
    # These copies contain the same signed evaluation identities bound by Task 16.
    archive=D/'external16'
    nyu=json.loads((archive/'diseases/manifest.private.json').read_bytes())['nyu']
    hcp=json.loads((archive/'hcp/manifest.private.json').read_bytes())['people']
    external.extend('ADHD-200/'+r['participant_id'] for r in nyu)
    external.extend(hcp)
    reserved=[k for rows in json.loads((D.parent/'task6/split-bni-emc/site-tests.json').read_bytes()).values()
              for r in rows if (k:=r['key']).startswith('ABIDE-II/')]
    assert len(reserved)==112
    external.extend(reserved)
    rest=['HCP-Aging/'+str(x['subject_key'][1]) for x in dev_data()['validation']]
    expected=dict(rest2=72,validation=191,external=815)
    assert (len(rest),len(data.validation),len(external))==(expected['rest2'],expected['validation'],expected['external'])
    closed=set(rest+data.validation+external)
    train=set(data.train)
    assert len(train)==3717 and not (set(map(identity,train))&set(map(identity,closed)))
    assert len({ident(k) for k in train|closed})==len(train|closed)
    return train, sorted(ident(k) for k in closed), expected


def measure_queue(model,data):
    # Exercise a full negative queue during the peak test only.
    people=(data.train*((len(model.bank)+len(data.train)-1)//len(data.train)))[:len(model.bank)]
    model.bank_person.copy_(torch.tensor([ident(k) for k in people],device=model.bank.device))
    model.bank_site.copy_(torch.tensor([ident(model.sites[k]) if k in model.sites else -1 for k in people],
                                       device=model.bank.device))
    model.bank_atlas.copy_(torch.tensor([ident(data.rows[k]['atlases'][0]) for k in people],
                                        device=model.bank.device))
    model.bank.copy_(torch.nn.functional.normalize(torch.ones_like(model.bank),dim=1))


def main():
    tag, mode=sys.argv[1:3]
    assert tag in ARMS and mode in ('smoke','measure','train')
    weight, base, controls=ARMS[tag]
    old_base=base=='ID1a'
    rate=0.0001 if old_base else 0.00005
    if mode!='smoke':
        budget=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
    trainer=T/'v2_train.py'
    source=trainer.read_text()
    replacements={
        'model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)':
            'model = task17_model(tag, id_coverage).to(device)',
        'model = V2(args.arm).to(device)': 'model = task17_model(tag, id_coverage).to(device)',
        "    weight=0 if args.arm=='noSim' else args.weight": "    weight=contrast_weight",
        'rate=.00025 if args.stress else .0001': 'rate=registered_rate',
        "d=isolated_directory(args,original) if repairing else original":
            "d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(entry),"
            "identity_model_sha=digest(D/'identity_model.py'),contrast=contrast_protocol)",
        '    keys=data.train': '    train_members,blocked,availability=verify_roster(data)\n    keys=data.train',
        "keys=[k for k in keys if k.startswith('ABIDE-I/')][:2]+[k for k in keys if k.startswith('ABIDE-II/')][:2]":
            "site_map=read(T/'sites.private.json');keys=[k for k in keys if site_map.get(k)=='KKI'][:4];assert len(keys)==4",
        '    for epoch in range': (
            "    model.sites=read(T/'sites.private.json');model.people=[]\n"
            "    blocked=torch.tensor(blocked,device=device,dtype=torch.long)\n"
            "    assert not torch.isin(model.bank_person,blocked).any()\n"
            "    if args.mode=='measure':measure_queue(model,data)\n"
            "    if args.mode!='measure':dump(d/'id-admission.json',dict(frozen_groups=availability,train=3717,overlap=0))\n"
            "    for epoch in range"),
        '        model.train();totals=':
            '        if within_site_batch:order=site_order(epoch_keys,model.sites,args.seed+epoch,args.batch)\n'
            '        model.train();totals=',
        '            step+=1': '            assert set(people)<=train_members\n            model.people=people\n            step+=1',
        "            if args.mode=='smoke' and args.arm!='noSim':": "            if args.mode=='smoke':",
        '        history.append(record)': (
            "        assert not torch.isin(model.bank_person,blocked).any()\n"
            "        entry_stats=model.epoch_stats();assert 'gradient_norm_ratio' in entry_stats\n"
            "        entry_stats['gradient_norm_ratio_weighted']=weight*entry_stats['gradient_norm_ratio']\n"
            '        record.update(entry_stats)\n        history.append(record)'),
    }
    for old,new in replacements.items():
        assert source.count(old)==1,old
        source=source.replace(old,new)
    start=source.index("            if args.arm=='noSim':\n")
    stop=source.index("            if args.mode=='smoke':\n",start)
    assert 'loss,recon,sim,z=model.objective(batch,weight)' in source[start:stop]
    source=source[:start]+"            loss,recon,sim,z=model.objective(batch,weight)\n"+source[stop:]
    constant=policy()
    protocol=dict(base=base, controls=controls, weight=weight,temperature=.1,queue=4096,
                  hard_negative='same site and target atlas',constant_coverage=constant,
                  within_site_batch=old_base,measure_with_full_queue=True)
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm','full' if old_base else 'noSim',
              '--seed',str(12 if tag in REFERENCES else 11),'--batch','16','--cohort','design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(source,str(trainer),'exec'),dict(globals(),__file__=str(trainer),entry=Path(__file__),tag=tag,
         id_coverage=constant,registered_rate=rate,contrast_weight=weight,within_site_batch=old_base,
         contrast_protocol=protocol))


if __name__=='__main__':
    main()
