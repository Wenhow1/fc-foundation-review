"""C3 replicas, noSim depth ablation and registered ABCD sampling budgets."""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from weekend11 import JOBS
from continuation13 import ID_REPLICAS
from identity_model import Identity,site_order
tag,mode=sys.argv[1:3]
assert tag in JOBS
identity=tag in ('ID1a','ID1b',*ID_REPLICAS)
rescans=tag.startswith('ID1b') or tag=='ID1-hard'
if tag=='TG1-tgt-B':
    import runpy
    runpy.run_path(str(D/'tg1_target.py'),run_name='__main__');sys.exit()
if tag.startswith(('P0-C','P1a05-C')):
    import runpy
    runpy.run_path(str(D/'entry.py'),run_name='__main__')
    sys.exit()
if mode!='smoke':
    torch.cuda.set_per_process_memory_fraction(min(1,(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory))
from v2_model import V2

def depth_no_sim():
    model=V2('noSim')
    model.layers=torch.nn.ModuleList([model.layers[0]])
    model.norms=torch.nn.ModuleList([model.norms[0]])
    return model

def temperature_blocks(keys, epochs, seed):
    datasets=np.array([k.split('/')[0] for k in keys])
    _, inverse, counts=np.unique(datasets,return_inverse=True,return_counts=True)
    weights=1/np.sqrt(counts[inverse])
    prob=weights/weights.sum()
    return [[keys[i] for i in np.random.RandomState(seed+ep).choice(len(keys),len(keys),p=prob)] for ep in range(1,epochs+1)]

if __name__=='__main__':
    src=(T/'v2_train.py').read_text()
    def swap(old,new):
        global src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    if identity:
        swap('model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)',
             f"model=Identity(constant=id_constant,depth={1 if tag=='ID1a-1L' else 2},hard_negatives={tag!='ID1-hard'}).to(device)")
        swap("keys=[k for k in keys if k.startswith('ABIDE-I/')][:2]+[k for k in keys if k.startswith('ABIDE-II/')][:2]","site_map=read(T/'sites.private.json');keys=[k for k in keys if site_map.get(k)=='KKI'][:4];assert len(keys)==4")
        swap('    for epoch in range', "    model.sites=read(T/'sites.private.json');model.people=[]\n    for epoch in range")
        swap('        model.train();totals=', '        order=site_order(epoch_keys,model.sites,args.seed+epoch,args.batch);model.train();totals=')
        swap('            step+=1','            model.people=people\n            step+=1')
        swap('        history.append(record)','        record.update(model.epoch_stats())\n        history.append(record)')
        if rescans:
            from rescan13 import Rescans
            rescan=Rescans(D)
            swap('            model.people=people',"""            model.other_views=[];model.other_people=[]
            for who in people:
                alt=rescan.pair(data,who,epoch)
                if alt:model.other_views.extend(alt);model.other_people.append(who)
            model.people=people""")
            swap("site_map=read(T/'sites.private.json');keys=[k for k in keys if site_map.get(k)=='KKI'][:4];assert len(keys)==4","keys=[k for k in keys if k in rescan.repeat][:2]+[k for k in keys if k in rescan.halves and k not in rescan.repeat][:2];assert len(keys)==4")
        receipt=D/'id13-v2/B11.json'
        id0=json.loads(receipt.read_bytes()) if receipt.exists() else {}
        id_constant=any(abs(id0[k]['all']['top1']-id0[k]['full']['top1'])>=.10 for k in ('same','cross') if id0.get(k,{}).get('full'))
    abcd=tag.startswith('J5-')
    arm='pretrain-1L' if tag.startswith('C3-s') else 'noSim'
    seedno=tag.split('-s')[-1] if '-s' in tag else '11'
    if identity:arm='full'
    if abcd:swap('and args.arm != "full":','and args.arm not in ("full","noSim"):')
    if tag.startswith('C3ns'):swap('model = V2(args.arm).to(device)','model = depth_no_sim().to(device)')
    swap('d=isolated_directory(args,original) if repairing else original',"d=D/'jobs'/tag/args.mode;cfg.update(task11=tag,entry_sha=digest(Path(__file_of_entry__)))")
    if tag=='J5-eq':swap("if args.stress and args.cohort=='design-abcd'", "if args.cohort=='design-abcd'")
    if tag=='J5-temp':swap('    nsteps=math.ceil','    if args.mode!="measure": blocks=temperature_blocks(keys,cfg["epochs"],args.seed)\n    nsteps=math.ceil')
    sys.argv=['v2_train.py',mode,'--stable','--decoder','tanh','--arm',arm,'--seed',seedno,'--batch','16','--cohort','design-abcd' if abcd else 'design-clean','--through',os.environ.get('THROUGH','20')]
    exec(compile(src,str(T/'v2_train.py'),'exec'),dict(globals(),__file__=str(T/'v2_train.py'),__file_of_entry__=__file__))
