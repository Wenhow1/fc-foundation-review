"""Leave one HCP atlas family out of masked REST1 reconstruction, epoch 10 only."""
import argparse
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from fcfoundation.model import SharedGPS, build_graph, edge_mask
from fcfoundation.training import atomic_json, atomic_checkpoint, data_digest, digest, seed_all, seed_for

FAMILIES={116:'Schaefer116',246:'BN246',349:'Gordon349',379:'Glasser379',416:'Schaefer416'}
ARMS=('true','shuffle','zero')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coordinates(root):
    base=root/'configs/coordinates'
    registry=read(base/'layout_review/audit.json')['controls']
    result={}
    for cohort in ('A01','A02'):
        for n,family in FAMILIES.items():
            tag=f'{cohort}_{family}'
            pair=[]
            for sub,key in [('', 'source_sha256'),('shuffled_seed11','table_sha256')]:
                path=base/sub/(tag+'.tsv')
                assert sha(path)==registry[tag][key]
                with path.open() as handle:
                    rows=list(csv.DictReader(handle,delimiter='\t'))
                assert [int(r['fc_row']) for r in rows]==list(range(1,n+1))
                pair.append(torch.tensor([[float(r[k+'_mm']) for k in 'xyz'] for r in rows],dtype=torch.float32)/100)
            order=np.random.Generator(np.random.PCG64(11)).permutation(n)
            assert torch.equal(pair[1],pair[0][order])
            result[cohort,n]=dict(zip(ARMS,[*pair,torch.zeros_like(pair[0])]))
    return result


def model_init(cfg):
    seed_all(11)
    model=SharedGPS(**cfg['model'])
    model.input=nn.Linear(8,cfg['model']['width'])
    return model


def graph(fc,mask,coords):
    g=build_graph(fc.masked_fill(mask,0),mask)
    g.x=torch.cat((g.x,coords),dim=1)
    return g


def predict(model,g,ij):
    h=model.encode(Batch.from_data_list([g]))
    u,v=h[ij[0]],h[ij[1]]
    return model.decoder(torch.cat([u+v,(u-v).abs(),u*v],dim=1)).flatten()


def contract(cfg):
    m=model_init(cfg)
    fc=torch.rand(12,12);fc=(fc+fc.T)/2;fc.fill_diagonal_(1)
    mask=edge_mask(fc,0.5,11)
    xyz=torch.rand(12,3)
    a=graph(fc,mask,xyz);b=graph(fc.masked_fill(mask,-.8),mask,xyz)
    assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('x','edge_index','edge_attr'))
    ij=torch.triu(mask,1).nonzero().T
    loss=predict(m,a,ij).square().mean()
    direct=m([a])[0][ij[0],ij[1]].square().mean()
    torch.testing.assert_close(loss,direct)
    grads=torch.autograd.grad(loss,tuple(m.parameters()))
    ref=torch.autograd.grad(direct,tuple(m.parameters()))
    for x,y in zip(grads,ref):
        torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-4)


def setup(base,out):
    cfg=read(base/'glasser_matched_epoch10_20261112/hcp/context.json')
    cfg0=cfg['config']
    contract(cfg0)
    coords=coordinates(out)
    cache=torch.load(base/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)
    train,val,second=[cache[k] for k in ('train','validation','second')]
    assert (len(train),len(val),len(second))==(1668,72,72)
    keys=lambda people:[tuple(r['subject_key']) for r in people]
    assert keys(val)==keys(second) and len(set(keys(train)+keys(val)))==1740
    assert data_digest(train)==cfg['train_data_sha256'] and data_digest(val)==cfg['validation_data_sha256']
    prior=read(base/'line_a_20261116/freeze.json')
    assert cache['split_sha256']==prior['split_sha256'] and data_digest(second)==prior['input_sha256']['validation_rest2']
    assert all({len(v['fc']) for v in p['views']}==set(FAMILIES) and len(p['views'])==5 for p in train+val+second)
    masks=hashlib.sha256()
    for person in val:
        for v in person['views']:
            masks.update(make_mask(person,v,'validation',0).numpy().tobytes())
    assert masks.hexdigest()==prior['mask_sha256']
    init=model_init(cfg0)
    ih=hashlib.sha256(b''.join(v.numpy().tobytes() for v in init.state_dict().values())).hexdigest()
    freeze={'train_n':1668,'validation_n':72,'epochs':10,'seed':11,'config':cfg0,'initial_state_sha256':ih,
        'cache_split_sha256':cache['split_sha256'],'train_data_sha256':cfg['train_data_sha256'],'validation_data_sha256':cfg['validation_data_sha256'],
        'validation_rest2_sha256':prior['input_sha256']['validation_rest2'],'validation_mask_sha256':masks.hexdigest(),
        'coordinates_commit':'791b59a6e9288708761f3436366071c4f47dab0a','coordinate_controls_sha256':sha(out/'configs/coordinates/layout_review/audit.json'),
        'source_sha256':sha(Path(__file__)),'dependencies':{s:sha(base/'glasser_matched_epoch10_20261112/src/fcfoundation'/s) for s in ('model.py','training.py')}}
    receipt=out/'freeze.json'
    if receipt.exists():
        assert read(receipt)==freeze
    else:
        atomic_json(receipt,freeze)
    return train,val,second,coords,cfg0


def make_mask(person,view,phase,epoch):
    return edge_mask(view['fc'],.5,seed_for(11,person['subject_key'],view['atlas_id'],phase,epoch))


def init_worker(base,out,cfg):
    global TRAINING
    seed_all(11)
    train=torch.load(base/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)['train']
    TRAINING=train,coordinates(out),cfg,out


def fit(task):
    held,arm=task
    train,coords,cfg,out=TRAINING
    dest=out/f'{held}_{arm}';dest.mkdir(exist_ok=True)
    model=model_init(cfg);opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    hist=[]
    freeze=sha(out/'freeze.json')
    if (dest/'last.pt').exists():
        ck=torch.load(dest/'last.pt',weights_only=False)
        assert ck['freeze']==freeze and (ck['held'],ck['arm'])==task
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);hist=ck['history']
        torch.set_rng_state(ck['rng'])
    # Limit the worker's training iterator to the other four atlas families.
    permitted=[(p['subject_key'],[v for v in p['views'] if len(v['fc'])!=held]) for p in train]
    assert all(len(v)==4 and {len(x['fc']) for x in v}==set(FAMILIES)-{held} for _,v in permitted)
    for epoch in range(len(hist)+1,11):
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(11+epoch)).tolist()
        masks=hashlib.sha256();loss_sum=0.
        for step,i in enumerate(order,1):
            key,views=permitted[i];opt.zero_grad(set_to_none=True)
            for v in views:
                fc=v['fc'];n=len(fc)
                mask=edge_mask(fc,.5,seed_for(11,key,v['atlas_id'],'train',epoch))
                masks.update(mask.numpy().tobytes())
                ij=torch.triu(mask,1).nonzero().T
                pred=predict(model,graph(fc,mask,coords[key[0],n][arm]),ij)
                loss=(pred-fc[ij[0],ij[1]]).square().mean()/4
                loss.backward();loss_sum+=loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if step%250==0:
                atomic_json(dest/'progress.json',{'epoch':epoch,'step':step})
        hist.append({'epoch':epoch,'order_sha256':digest(order),'masks_sha256':masks.hexdigest(),'updates':len(order),'online_train_mse':loss_sum/len(order)})
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'history':hist,'epoch':epoch,'arm':arm,'held':held,'freeze':freeze,'rng':torch.get_rng_state()}
        if epoch in (5,10):atomic_checkpoint(dest/f'epoch_{epoch:03d}.pt',ck)
        atomic_checkpoint(dest/'last.pt',ck);atomic_json(dest/'history.json',hist)
        atomic_json(dest/'progress.json',{'epoch':epoch,'step':1668})
    return task


def evaluate(base,out):
    train,val,second,coords,cfg=setup(base,out)
    errors=np.empty((72,5,4,2),dtype=float)
    for j,n in enumerate(FAMILIES):
        val_atlas=next(v['atlas_id'] for v in val[0]['views'] if len(v['fc'])==n)
        bank=[v['fc'] for r in train for v in r['views'] if v['atlas_id']==val_atlas]
        assert len(bank)==(580 if n==416 else 1668)
        mu=torch.stack(bank).double().mean(0)
        models=[];trace=[]
        for arm in ARMS:
            ck=torch.load(out/f'{n}_{arm}/epoch_010.pt',weights_only=False)
            assert ck['epoch']==10 and ck['held']==n and ck['arm']==arm and ck['freeze']==sha(out/'freeze.json')
            assert [r['updates'] for r in ck['history']]==[1668]*10
            trace.append([(r['order_sha256'],r['masks_sha256']) for r in ck['history']])
            model=model_init(cfg);model.load_state_dict(ck['model']);models.append(model.eval())
        assert trace[0]==trace[1]==trace[2]
        with torch.inference_mode():
            for i,(a,b) in enumerate(zip(val,second)):
                fc=next(v for v in a['views'] if v['atlas_id']==val_atlas)
                fc2=next(v['fc'] for v in b['views'] if v['atlas_id']==val_atlas)
                mask=make_mask(a,fc,'validation',0);ij=torch.triu(mask,1).nonzero().T
                indices=tuple(ij);fc=fc['fc']
                preds=[mu[indices]]+[predict(m,graph(fc,mask,coords[a['subject_key'][0],n][arm]),ij).double() for m,arm in zip(models,ARMS)]
                for k,pred in enumerate(preds):
                    for t,target in enumerate((fc,fc2)):
                        errors[i,j,k,t]=(pred-target[indices].double()).square().mean().item()
    assert np.isfinite(errors).all()
    np.save(out/'errors.private.npy',errors)
    draws=np.random.default_rng(11).integers(0,72,(10000,72))
    def report(z):
        mean=z.mean(0);E=100*(1-mean/mean[:1])
        raw=z[draws].mean(1);delta=100*(raw[:,2:]-raw[:,1:2])/raw[:,:1]
        return {'MSE':mean.tolist(),'E_percent':E.tolist(),'true_minus_control_pp':(E[1]-E[2:]).tolist(),
                'lower95':np.quantile(delta,.025,axis=0).tolist(),'upper95':np.quantile(delta,.975,axis=0).tolist()}
    overall=report(errors.mean(1));atlas={n:report(errors[:,j]) for j,n in enumerate(FAMILIES)}
    count=sum(all(d[0]>0 for d in v['true_minus_control_pp']) for v in atlas.values())
    pos=all(d[0]>0 for d in overall['true_minus_control_pp'])
    passed=all(d[0]>0 for d in overall['lower95']) and count>=4
    decision='passed' if passed else 'not_met' if not pos or count<4 else 'inconclusive'
    atomic_json(out/'results.json',{'arms':['mean',*ARMS],'endpoints':['REST1','REST2'],'comparators':['shuffle','zero'],
        'overall':overall,'by_atlas':atlas,'positive_atlases_rest1':count,'decision':decision,'errors_sha256':sha(out/'errors.private.npy')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('train','score'))
    parser.add_argument('base',type=Path);parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=15)
    args=parser.parse_args()
    if args.mode=='train':
        train,val,second,coords,cfg=setup(args.base,args.out)
        del train,val,second,coords
        jobs=[(n,arm) for n in FAMILIES for arm in ARMS]
        with multiprocessing.get_context('spawn').Pool(args.workers,initializer=init_worker,initargs=(args.base,args.out,cfg)) as pool:
            for done in pool.imap_unordered(fit,jobs):
                print('completed',done,flush=True)
    else:
        evaluate(args.base,args.out)
