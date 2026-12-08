"""Audit the pinned author's BrainGFM checkpoint with safe tensor-only loading."""
import hashlib
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
Q = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Q))

from external16.protocol import write
from task22.fm14.panel import PRIVATE
from task22.registry import OUT
import torch

VENDOR = PRIVATE/'gfm'
BLOB = 'c7dc4028d8f08f4dfb585e3dac6b2ab89e71ae89'
SOURCE = 'f9739d729d1e3d186486ef8056337867c5fcfcf3'


def load_checkpoint(filename):
    digest=hashlib.sha256()
    git=hashlib.sha1(f'blob {filename.stat().st_size}\0'.encode())
    with filename.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            git.update(chunk)
            digest.update(chunk)
    assert filename.stat().st_size==40753831 and git.hexdigest()==BLOB
    payload=torch.load(filename,map_location='cpu',weights_only=True)
    if isinstance(payload,dict) and any(k in payload for k in ('state_dict','model')):
        key='state_dict' if 'state_dict' in payload else 'model'
        payload=payload[key]
    assert isinstance(payload,dict) and all(isinstance(v,torch.Tensor) for v in payload.values())
    return payload,digest.hexdigest()


def make_model():
    sys.path.insert(0,str(VENDOR))
    import BrainGFM_Gprompt as gfm

    # The author fallback makes the constructor offline. The signed checkpoint
    # replaces these embeddings, including the neutral 'none' input token.
    def fixed(embed_dim=768,seed=42):
        g=torch.Generator().manual_seed(seed)
        return {k.lower():torch.randn(embed_dim,generator=g) for k in gfm.disease_names}

    gfm.get_disease_embeddings=fixed
    torch.manual_seed(11)
    encoder=gfm.BrainGFM(ff_hidden_size=512,num_classes=2,num_self_att_layers=4,dropout=.2,
                         num_GNN_layers=4,nhead=8,hidden_dim=256,max_feature_dim=512,rwse_steps=5,
                         moe_num_experts=1,gcn_residual=True,gcn_norm=True,gcn_layer_norm=True,
                         prenorm=True,attn_bias=True,readout='meanmax_ln',rwse_fixed=True,
                         token_init=.02,node_id_emb=True)
    return gfm.DiseaseGraphClassifier(encoder=encoder,hidden_dim=encoder.out_dim,num_classes=2)


def overlaps(model,payload):
    target=model.state_dict()
    matching={k for k in target.keys()&payload.keys() if payload[k].shape==target[k].shape}
    mismatch={k for k in target.keys()&payload.keys() if k not in matching}
    return dict(matched_tensors=len(matching),total_tensors=len(target),missing=sorted(target.keys()-matching),
                extra=sorted(payload.keys()-target.keys()),shape_mismatch=sorted(mismatch),
                matched_elements=sum(target[k].numel() for k in matching),
                total_elements=sum(v.numel() for v in target.values()))


def bound():
    model=make_model()
    payload,sha=load_checkpoint(VENDOR/'checkpoint'/'BrainGFM_pretrained.pth')
    direct=overlaps(model,payload)
    if not direct['shape_mismatch']:
        checks=model.load_state_dict(payload,strict=False)
        assert sorted(checks.missing_keys)==direct['missing'] and sorted(checks.unexpected_keys)==direct['extra']
    target=model.state_dict()
    choices={
        'unchanged':payload,
        'add encoder prefix':{'encoder.'+k:v for k,v in payload.items()},
        'strip module prefix':{k.removeprefix('module.'):v for k,v in payload.items()},
    }
    chosen,mapped=max(choices.items(),key=lambda row:overlaps(model,row[1])['matched_elements'])
    report=overlaps(model,mapped)
    missing_active=[k for k in report['missing'] if k.startswith('encoder.') and
                    not k.startswith('encoder.predictions.')]
    state=dict(sha256=sha,git_blob=BLOB,revision=SOURCE,direct=direct,adjustment=chosen,
               actual=report,missing_active=missing_active)
    if missing_active:
        write(OUT/'fm14-gfm-checkpoint.json',dict(state,state='blocked_active_weights'))
        return None
    checks=model.load_state_dict(mapped,strict=False)
    assert sorted(checks.missing_keys)==report['missing']
    assert all(torch.equal(model.state_dict()[k],mapped[k])
               for k in target.keys()&mapped.keys() if k not in report['shape_mismatch'])
    model.eval()
    checks={}
    with torch.inference_mode():
        for atlas,n in (('aal116',116),('power264',264)):
            g=torch.Generator().manual_seed(11)
            x=torch.randn((2,n,n),generator=g).mul(.2)
            x=(x+x.transpose(1,2))/2
            x.diagonal(dim1=1,dim2=2).fill_(1.)
            adj=(x>.3).int()
            z=model.encoder(x,adj,atlas,'none')
            logit=model(x,adj,atlas,'none')
            assert z.shape==(2,512) and logit.shape==(2,2)
            assert torch.isfinite(z).all() and not torch.equal(z[0],z[1])
            checks[atlas]=dict(nodes=n,embedding=list(z.shape),logits=list(logit.shape),finite=True)
    write(OUT/'fm14-gfm-checkpoint.json',dict(state,state='synthetic_forward_passed',forward=checks))
    return model


if __name__=='__main__':
    os.umask(0o077)
    bound()
