"""Repeat the stage-one HCP training protocol, changing only the Glasser input features."""
import argparse
import json
from pathlib import Path
import torch
from fcfoundation.training import data_digest, train_run
from fcfoundation.network_features import augmented_graph, membership, NetworkGPS
from encode_abide_people5 import sha


def main(root,run):
    original=root/'stage1_scale_20261111/run'
    context=json.loads((original/'context.json').read_text())
    cfg=context['config']
    data=torch.load(root/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False,map_location='cpu')
    train,validation=data['train'],data['validation']
    assert len(train)==1668 and len(validation)==72
    assert data['split_sha256']==context['provenance']['split_sha256']
    for samples,part in [(train,'train'),(validation,'validation')]:
        assert data_digest(samples)==context[f'{part}_data_sha256']
        for sample in samples:
            assert all((len(v['fc'])==379)==(v['atlas_id']=='GlasserFreesurfer') for v in sample['views'])
    table=run/'configs/glasser_cabnp/cortical_rows.tsv'
    groups=membership(table,'HCP_row_1based',379)
    def build(fc,mask):
        return augmented_graph(fc,mask,groups if len(fc)==379 else None)
    provenance={'parent_context_sha256':sha(original/'context.json'),'row_map_sha256':sha(table),
                'mask_policy':'visible off-diagonal edges only','network_input':'Glasser only; other atlas channels zero',
                'source_hashes':{p.name:sha(p) for p in [Path(__file__),run/'src/fcfoundation/training.py',run/'src/fcfoundation/network_features.py']}}
    dest=run/'hcp'
    train_run(train,validation,cfg,dest,provenance,model_factory=NetworkGPS,graph_builder=build)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('run',type=Path)
    a=parser.parse_args()
    main(a.root.resolve(),a.run.resolve())
