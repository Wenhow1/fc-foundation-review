"""One continuous HCP trajectory from the previously verified active random initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import atomic_checkpoint, data_digest, seed_all, train_run
from frozen_glasser_random import model_hash


def read(p):
    return json.loads(p.read_text())


def run_training(out, resume):
    root=out.parent
    cfg=read(out/'configs/glasser_epoch10.json')
    base=read(root/'stage1_scale_20261111/run/context.json')
    seed=cfg['seed']
    training={**base['config'],'seed':seed,'epochs':cfg['epochs'],'checkpoint_epochs':cfg['read_epochs'][1:]}
    table=out/'configs/glasser_cabnp/cortical_rows.tsv'
    assert hashlib.sha256(table.read_bytes()).hexdigest()==cfg['mapping']
    groups=membership(table,'HCP_row_1based',379)
    seed_all(seed)
    zero=NetworkGPS(**training['model'])
    with torch.no_grad():
        b=1/np.sqrt(zero.input.in_features)
        zero.input.weight[:,5:].uniform_(-b,b)
    previous=read(root/'glasser_frozen_random_436_20261111'/f'seed_{seed}.json')
    assert model_hash(zero)==previous['before_after_model_hash']
    dest=out/'hcp'
    dest.mkdir(exist_ok=True)
    path=dest/'epoch_000.pt'
    if not path.exists():
        atomic_checkpoint(path,{'epoch':0,'model':zero.state_dict(),'model_hash':model_hash(zero)})
    saved=torch.load(path,weights_only=False,map_location='cpu')
    assert all(torch.equal(v,saved['model'][k]) for k,v in zero.state_dict().items())
    def initialized(**arch):
        model=NetworkGPS(**arch)
        model.load_state_dict(saved['model'])
        return model
    def graph(fc,mask):
        return augmented_graph(fc,mask,groups if len(fc)==379 else None)
    data=torch.load(root/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False,map_location='cpu')
    train,val=data['train'],data['validation']
    assert len(train)==cfg['train_people'] and len(val)==72 and data['split_sha256']==base['provenance']['split_sha256']
    for rows,tag in [(train,'train'),(val,'validation')]:
        assert data_digest(rows)==base[f'{tag}_data_sha256']
        assert all((len(v['fc'])==379)==(v['atlas_id']=='GlasserFreesurfer') for p in rows for v in p['views'])
    provenance={'epoch0_hash':model_hash(zero),'row_table':cfg['mapping'],'protocol':cfg,
                'source':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),out/'src/fcfoundation/training.py',out/'src/fcfoundation/network_features.py']}}
    train_run(train,val,training,dest,provenance,resume=resume,model_factory=initialized,graph_builder=graph)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--resume',action='store_true')
    args=p.parse_args();run_training(args.run.resolve(),args.resume)
