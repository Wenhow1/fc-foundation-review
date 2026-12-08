"""Matched line A trajectories; validation is intentionally absent from the loop."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from cross_scan_anchor import read,sha
from fcfoundation.network_features import NetworkGPS,augmented_graph,membership
from fcfoundation.model import reconstruction_loss
from fcfoundation.training import atomic_checkpoint,atomic_json,data_digest,digest,masks_for,seed_all


def fit(base,out,arm):
    receipt=read(out/'freeze.json')
    anchor=read(out/'anchor_receipt.json')
    assert receipt['mask_sha256']==anchor['validation_mask_sha256']
    path=base/'glasser_matched_epoch10_20261112'
    cfg=read(path/'hcp/context.json')['config']
    assert cfg['seed']==11 and cfg['epochs']==10
    groups=membership(path/'configs/glasser_cabnp/cortical_rows.tsv','HCP_row_1based',379)
    init=path/'hcp/epoch_000.pt'
    assert sha(init)==receipt['epoch0_sha256']
    rows=torch.load(base/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)['train']
    assert sha(out/'pairs.private.json')==receipt['private_manifest_sha256']
    keys=[tuple(r['key']) for r in read(out/'pairs.private.json')]
    lookup={tuple(r['subject_key']):r for r in rows}
    first=[lookup[k] for k in keys]
    targets=first if arm=='same' else torch.load(out/'train_rest2.private.pt',mmap=True,weights_only=False)
    assert digest(keys)==receipt['ordered_keys_sha256'] and len(keys)==1593
    assert [tuple(r['subject_key']) for r in targets]==keys
    assert data_digest(first)==receipt['input_sha256']['paired_rest1']
    assert data_digest(targets)==receipt['input_sha256']['paired_rest1' if arm=='same' else 'paired_rest2']
    dest=out/arm
    dest.mkdir(exist_ok=True)
    seed_all(11)
    model=NetworkGPS(**cfg['model'])
    model.load_state_dict(torch.load(init,weights_only=False)['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    context={'freeze':sha(out/'freeze.json'),'anchors':sha(out/'anchor_receipt.json'),'source':sha(Path(__file__)),
             'arm':arm,'epochs':10,'score_epoch':10,'config':cfg,'device':'cpu','threads':1}
    history=[]
    if (dest/'last.pt').exists():
        state=torch.load(dest/'last.pt',weights_only=False)
        assert state['context']==context
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        history=state['history']
    atomic_json(dest/'context.json',context)
    for epoch in range(len(history)+1,11):
        model.train()
        order=torch.randperm(len(keys),generator=torch.Generator().manual_seed(11+epoch)).tolist()
        online=[]
        mask_stream=hashlib.sha256()
        for step,i in enumerate(order,1):
            views=first[i]['views']
            masks=masks_for([first[i]],cfg,'train',epoch)[0]
            opt.zero_grad()
            losses=[]
            for view,mask,target in zip(views,masks,targets[i]['views']):
                assert view['atlas_id']==target['atlas_id']
                fc=view['fc']
                graph=augmented_graph(fc.masked_fill(mask,0),mask,groups if len(fc)==379 else None)
                prediction=model([graph])[0]
                loss=reconstruction_loss(prediction,target['fc'],mask)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                (loss/len(views)).backward()
                losses.append(loss.item())
                mask_stream.update(mask.numpy().tobytes())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            online.append(np.mean(losses))
            if step%200==0:
                print(arm,epoch,step,flush=True)
        history.append({'epoch':epoch,'steps':len(order),'train_mse':float(np.mean(online)),
                        'order_sha256':digest(order),'masks_sha256':mask_stream.hexdigest()})
        state={'context':context,'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),
               'rng':torch.get_rng_state(),'history':history}
        if epoch in (5,10):
            atomic_checkpoint(dest/f'epoch_{epoch:03}.pt',state)
        atomic_checkpoint(dest/'last.pt',state)
        atomic_json(dest/'history.json',history)
        print(arm,'saved',epoch,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arm',choices=('same','cross'))
    a=p.parse_args()
    fit(a.base,a.out,a.arm)
