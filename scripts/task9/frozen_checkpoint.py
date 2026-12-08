"""Checkpoint binding shared by internal and registered external CPU readouts."""
import os
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
J = D.parent / 'task7-j'
T = D.parent / 'task7-stable'
base = T / 'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1'
sys.path.insert(0, str(J))
from native import FormalBN, V2, inputs, torch
from school_v2_probes import make_model
from residual import ResidualModel
from depth import D0
from mask20 import ARMS as MASK20, MASK_SPECS
from continuation13 import ID_REPLICAS
from weekend11 import J4_JOBS, TG1_TASK15, ID17, ABCD19
from seed12 import REFERENCES
from task21 import ABLATIONS


def location(t):
 from task22.registry import C2_PARENT, CONTINUATIONS
 if t in CONTINUATIONS:return D/'jobs'/t/'train/epoch_040.pt'
 if t=='K1':return D.parent/'task7-k/K1/train/epoch_020.pt'
 if t=='K1-s12':return D.parents[1]/'handoff/power-1205/K1-s12-final/epoch_020.pt'
 if t=='P1a05-B-s12':return D.parents[1]/'handoff/power-1205/task9/jobs/P1a05-B-s12/train/epoch_020.pt'
 if t=='P0zero-C':t='P0-C'
 if t=='B11':return base/'epoch_020.pt'
 if t=='B13':return Path(str(base).replace('seed-11','seed-13'))/'epoch_020.pt'
 if t=='D0':return J/'D0/train/epoch_020.pt'
 if t=='R1':return J/'R1/train-residual-v2/epoch_020.pt'
 if t in ('TV-B','B12','R2','C2','C2-s12','C3','C4','D0'):
  path=Path('/dev/shm/fc-task9-eval')/(t+'.pt')
  return C2_PARENT if t=='C2' and not path.is_file() and C2_PARENT.is_file() else path
 for root in (D/'jobs',Path('/root/task9-weekend')):
    if (root/t/'train/done.json').exists():return root/t/'train/epoch_020.pt'
 return D/'not-ready'


def bind(tag, c2_replay=None):
    from task22.registry import CONTINUATIONS
    tg15 = tag in TG1_TASK15
    p=D/'jobs/C2-s13/train/best.pt' if c2_replay=='--c2-replay-best' else location(tag)
    assert p.exists()
    ck=torch.load(p,map_location='cpu',mmap=True,weights_only=False);cfg=ck['config']
    if tag in REFERENCES:
        assert cfg['seed']==12
    assert c2_replay=='--c2-replay-best' or ck['epoch']==(40 if tag in CONTINUATIONS else 20)
    candidate=cfg.get('task9')
    if tag in CONTINUATIONS:
        assert ck['step']==9320 and cfg['task11']==tag and cfg['continuation']['parent_epoch']==20
        model=V2('noSim');build=inputs
    elif tg15:
        from train_tg1_task15 import score_view, single_layer, validation_target
        assert cfg['task11']==tag and cfg['training_n']==3681 and cfg['decoder']=='linear'
        model=single_layer() if tag.endswith('C3ns') else make_model('pretrain-1L')
        model.decoder[-1]=torch.nn.Identity();build=inputs
    elif cfg.get('task22'):
        from task22.train22 import model_for
        from task22.registry import DEPTH_REPLICA, spec
        from train_task21 import inputs_for
        from task21 import PFOLD
        assert cfg['task11']==tag and cfg['seed']==(12 if tag==DEPTH_REPLICA else 11) and ck['step']==spec(tag)['total']
        model=model_for(tag)
        build=inputs_for(PFOLD) if tag=='2L-PFold' else inputs
    elif tag in ABLATIONS:
        from train_task21 import inputs_for, model_for
        assert cfg['task21']==tag and cfg['seed']==11 and ck['step']==4660
        model=model_for(tag);build=inputs_for(tag)
    elif tag in MASK20:
        from train14 import single_layer
        assert cfg['task11']==tag and cfg['node_mask']==list(MASK_SPECS[tag]) and ck['step']==4660
        model=single_layer();build=inputs
    elif tag in ABCD19:
        from train14 import single_layer
        assert cfg['task11']==tag and cfg['registered_budget']==ABCD19[tag] and ck['step']==ABCD19[tag]['total']
        model=single_layer();build=inputs
    elif tag in ID17:
        from train_identity17 import task17_model
        assert cfg['task11']==tag and cfg['contrast']['weight']==ID17[tag][0]
        model=task17_model(tag,constant=cfg['contrast']['constant_coverage']);build=inputs
    elif tag in J4_JOBS:
        from train_j4_priority import make_model as make_j4
        model=make_j4();build=inputs
    elif tag=='K1-s12-half':
        from train14_fill import K1_SHA, prototype12
        assert cfg['original_k1_sha']==K1_SHA
        model=prototype12();build=inputs
    elif tag=='P0-C-s12-half':
        candidate=tag
        assert cfg['held_out']==['CC200','CC200sphere']
        model=FormalBN('full','region');build=inputs
    elif tag in ('K1','K1-s12'):
        sys.path.insert(0,str(D.parent/('power1205-k1' if tag.endswith('s12') else 'task7-k')))
        from proto import K1
        model=K1();build=inputs
    elif tag=='TG1-tgt-B':
        model=FormalBN('full','region');model.decoder[-1]=torch.nn.Identity();build=inputs
    elif tag in ('ID1a','ID1b',*ID_REPLICAS):
        from identity_model import Identity
        model=Identity(depth=1 if tag=='ID1a-1L' else 2,hard_negatives=tag!='ID1-hard');build=inputs
    elif cfg.get('task11'):
        assert cfg['task11']==tag
        model=make_model('pretrain-1L') if cfg['arm']=='pretrain-1L' else V2('noSim')
        if tag.startswith('C3ns-'):
            model.layers=torch.nn.ModuleList([model.layers[0]])
            model.norms=torch.nn.ModuleList([model.norms[0]])
        build=inputs
    elif candidate:
        kind=cfg['variant']
        if kind in ('P2','P2plain','P1a05'):
            pre=(D/'entry.py').read_text().split('src=(T/')[0]
            pre=pre.replace('name,mode=sys.argv[1:3]',"name,mode=tag,'smoke'")
            ctx=dict(globals(),tag=tag);exec(pre,ctx);model=ctx['Candidate']();build=ctx['build']
        else:model=V2('noSim') if tag=='J5-B' else FormalBN('full','region');build=inputs
    elif tag in ('R1','R2'):model=ResidualModel(tag);build=inputs
    elif tag=='D0':model=D0();build=inputs
    elif tag=='C3':model=make_model('pretrain-1L');build=inputs
    elif tag in ('C2','C2-s12'):model=V2('noSim');build=inputs
    else:model=FormalBN(cfg['arm'],'region');build=inputs
    model.load_state_dict(ck['model']);model.eval().requires_grad_(False)
    if tag in J4_JOBS:model=model.encoder
    if candidate and candidate.split('-')[1]=='C':
        if hasattr(model,'delta'):
            for a in ('CC200','CC200sphere'):
                if a in model.delta:del model.delta[a]
        if cfg['variant']=='P1a05':
            for a in ('CC200','CC200sphere'):
                if a in model.profiles:del model.profiles[a]
    return model, build, ck, p, candidate
