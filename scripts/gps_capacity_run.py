"""Worker, parity check, reconstruction and frozen probe for the preregistered scan."""
import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
from fcfoundation.paths import verify_probe_index
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

from fcfoundation.model import SharedGPS, edge_mask
from fcfoundation.training import atomic_checkpoint, atomic_json, digest, seed_all
from gps_baseline_v1 import (ARMS, BASE, CONFIG, configure_gpu, coordinates, dev_data, make_mask,
                             model_for, parameter_counts, predict, prepare_graph, read, sha)

V1=BASE/'gps_baseline_v1_gpu_20261117'
REF=Path('published.json')


class CoordinateProjection(nn.Linear):
    """Project the three MNI coordinates and optionally activate before concatenation."""
    def __init__(self, output_size, activation):
        super().__init__(3, output_size)
        choices = {"identity": nn.Identity(), "relu": nn.ReLU(), "sigmoid": nn.Sigmoid()}
        if activation not in (*choices, "sin"):
            raise ValueError(f"Unknown coordinate activation: {activation}")
        self.activation = torch.sin if activation == "sin" else choices[activation]

    def forward(self, xyz):
        return self.activation(super().forward(xyz))


class Branch(nn.Module):
    def __init__(self,width,coordinate_activation="identity"):
        super().__init__()
        pos=width//4
        self.statistics=nn.Linear(5,width-pos)
        self.position=CoordinateProjection(pos,coordinate_activation)

    def forward(self,x):
        return torch.cat((self.statistics(x[:,:5]),self.position(x[:,5:])),dim=1)


def make_model(c,arm):
    w=c['width'];seed_all(c['seed'])
    model=SharedGPS(width=w,layers=c['layers'],heads=c['heads'])
    full=nn.Linear(8,w); model.input=full
    with torch.no_grad():
        if arm=='A0':
            model.input=nn.Linear(5,w)
            model.input.weight.copy_(full.weight[:,:5]);model.input.bias.copy_(full.bias)
        elif arm=='A2':
            torch.manual_seed(c['seed']);model.input=Branch(w,c.get("coordinate_activation","identity"))
            k=w-w//4
            model.input.statistics.weight.copy_(full.weight[:k,:5]);model.input.statistics.bias.copy_(full.bias[:k])
            model.input.position.weight.copy_(full.weight[k:,5:]);model.input.position.bias.copy_(full.bias[k:])
        else:
            assert arm=='A1'
    return model


def preflight(c,out):
    # A2 has the extra independent branch. Test the actual selected arm after publication.
    arm=c.get('arm','A2')
    configure_gpu()
    m=make_model(c,arm);gpu=make_model(c,arm).cuda()
    if (c['width'],c['layers'],c['heads'],c['seed'])==(32,2,4,11):
        for x,y in zip(m.parameters(),model_for(arm).parameters()):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
    n=416;fc=torch.rand(n,n);fc=(fc+fc.T)/2;xyz=torch.rand(n,3)
    mask=edge_mask(fc,.5,11);ij=mask.triu(1).nonzero().T
    g=prepare_graph(fc,mask,{'true':xyz},arm)
    y=predict(m,g,ij); ref=y.detach()
    (y-fc[tuple(ij)]).square().mean().backward()
    opt=torch.optim.AdamW(gpu.parameters(),lr=.001)
    v=predict(gpu,g.to('cuda'),ij.cuda());torch.testing.assert_close(v.cpu(),ref,atol=3e-5,rtol=2e-4)
    (v-fc[tuple(ij)].cuda()).square().mean().backward()
    for x,z in zip(m.parameters(),gpu.parameters()):
        torch.testing.assert_close(x.grad,z.grad.cpu(),atol=4e-5,rtol=4e-4)
    opt.step();torch.cuda.synchronize()
    peak=torch.cuda.max_memory_reserved()/2**20
    used=process_mib()
    atomic_json(out,{'config':c,'reserved_MiB':peak,'process_MiB':used,'counts':parameter_counts(m)})


def process_mib():
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    return max(int(s.split(',')[1]) for s in rows.splitlines() if int(s.split(',')[0])==os.getpid())


def published():
    gate=read(REF);r=read(V1/'aggregate/hcp.json')
    assert gate['sha256']==sha(V1/'aggregate/hcp.json')
    assert r==read(V1/'hcp_result.json')
    qc=read(V1/'aggregate/verification.json')
    assert qc['independent_error_interval_check'] and qc['abide_auc_check'] and qc['null_summary_check']
    gap=r['overall']['paired_pp']['A2-A1'][1][0]
    selected='A0' if r['overall']['paired_pp']['A2-A3'][1][1]<=0 else ('A2' if abs(gap)<.5 or gap>0 else 'A1')
    assert r['selected']==gate['arm']==selected
    return selected,r


def train(c,d):
    arm,hcp=published();configure_gpu();model=make_model(c,arm).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=.01)
    coord=coordinates(Path('.')); rows=dev_data()['train']
    history=[];elapsed=0.;peak_process=0;alloc=reserved=0.
    if (d/'last.pt').exists():
        state=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        assert state['config']==c and state['gate']==read(REF)
        history=state['history'];elapsed=state['elapsed_s'];peak_process=state['process_MiB']
        alloc=state['allocated_MiB'];reserved=state['reserved_MiB']
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
    for ep in range(len(history)+1,11):
        start=time.monotonic()
        order=torch.randperm(1668,generator=torch.Generator().manual_seed(11+ep)).tolist()
        masks=hashlib.sha256()
        for pos,i in enumerate(order,1):
            r=rows[i];opt.zero_grad(set_to_none=True)
            for v in r['views']:
                fc=v['fc'];mask=make_mask(r,v,'train',ep);masks.update(mask.numpy().tobytes())
                ij=mask.triu(1).nonzero().T
                g=prepare_graph(fc,mask,coord[r['subject_key'][0],len(fc)],arm)
                loss=(predict(model,g.to('cuda'),ij.cuda())-fc[tuple(ij)].cuda()).square().mean()/5
                if not loss.isfinite().item():raise FloatingPointError(f'nonfinite loss at epoch {ep} update {pos}')
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not norm.isfinite().item():raise FloatingPointError(f'nonfinite gradient at epoch {ep} update {pos}')
            opt.step()
            if pos%250==0:
                peak_process=max(peak_process,process_mib());atomic_json(d/'progress.json',{'epoch':ep,'step':pos})
        if not all(p.isfinite().all() for p in model.parameters()):
            raise FloatingPointError(f'nonfinite parameters in epoch {ep}')
        trace={'epoch':ep,'updates':1668,'order':digest(order),'mask':masks.hexdigest()}
        assert hcp['common_epoch_trace'][ep-1]==trace
        torch.cuda.synchronize();dt=time.monotonic()-start;elapsed+=dt
        history.append({**trace,'elapsed_s':dt});peak_process=max(peak_process,process_mib())
        alloc=max(alloc,torch.cuda.max_memory_allocated()/2**20);reserved=max(reserved,torch.cuda.max_memory_reserved()/2**20)
        ck={'config':c,'gate':read(REF),'model':model.state_dict(),'optimizer':opt.state_dict(),'history':history,
            'elapsed_s':elapsed,'allocated_MiB':alloc,'reserved_MiB':reserved,'process_MiB':peak_process}
        if ep in (5,10):atomic_checkpoint(d/f'epoch_{ep:03}.pt',ck)
        atomic_checkpoint(d/'last.pt',ck)
        atomic_json(d/'train.json',{'epoch':ep,'elapsed_s':elapsed,'allocated_MiB':alloc,'reserved_MiB':reserved,
                      'process_MiB':peak_process,'counts':parameter_counts(model),'epoch_seconds':[v['elapsed_s'] for v in history]})
        print('epoch',ep,flush=True)



def model_at(c,d,arm):
    ck=torch.load(d/'epoch_010.pt',map_location='cpu',weights_only=False)
    assert ck['config']==c and len(ck['history'])==10 and ck['gate']==read(REF)
    model=make_model(c,arm);model.load_state_dict(ck['model'])
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def score(c,d):
    arm,r=published()
    cache=dev_data();val,second=cache['validation'],cache['second'];coord=coordinates(Path('.'))
    ref_file=V1/'hcp_errors.private.npy'
    assert sha(ref_file)==r['errors_sha256']
    ref=np.load(ref_file)
    ref=ref[:,:,[0,1,2+ARMS.index(arm)],:]
    model=model_at(c,d,arm)
    z=np.empty((72,5,2))
    for i,(r1,r2) in enumerate(zip(val,second)):
        assert r1['subject_key']==r2['subject_key']
        for j,(v,v2) in enumerate(zip(r1['views'],r2['views'])):
            assert v['atlas_id']==v2['atlas_id']
            fc=v['fc'];mask=make_mask(r1,v,'validation',0);ij=mask.triu(1).nonzero().T
            g=prepare_graph(fc,mask,coord[r1['subject_key'][0],len(fc)],arm)
            y=predict(model,g,ij).double()
            z[i,j]=[(y-x[tuple(ij)].double()).square().mean().item() for x in (fc,v2['fc'])]
    assert np.isfinite(z).all()
    np.save(d/'errors.private.npy',z)
    report_errors(d,ref,z,[len(v['fc']) for v in val[0]['views']])


def report_errors(d,ref,z,sizes):
    rng=np.random.default_rng(11);ix=rng.integers(0,72,(10000,72))
    def one(v):
        means=v.mean(0); E=100*(1-means/means[:1])
        boot=v[ix].mean(1)
        out={'E':E[-1].tolist()}
        for j,name in [(1,'PCA'),(2,'instruction1')]:
            gap=100*(boot[:,j]-boot[:,-1])/boot[:,0]
            out[name]=np.column_stack((E[-1]-E[j],*np.quantile(gap,[.025,.975],axis=0))).tolist()
        return out
    a=np.concatenate([ref,z[:,:,None,:]],axis=2)
    atomic_json(d/'score.json',{'overall':one(a.mean(1)), 'atlas':{str(n):one(a[:,j]) for j,n in enumerate(sizes)}})


def probe(c,d):
    from gps_baseline_v1_probe import (ATLASES, ARCH, cohort, abide_coordinates, csv_rows,
                                      source_matrix, probe as logistic)
    arm,_=published();model=model_at(c,d,arm)
    people,roster,prior=cohort(ARCH)
    index=BASE/'abide_person_inventory_20261111/usable_views.private.csv'
    verify_probe_index(index, prior, 'view_index', read(prior/'freeze.json')['view_index'])
    sources={(v['atlas'],v['SUB_ID']):v for v in csv_rows(index)}
    y=np.array([p['y'] for p in people]);fold=np.array([p['fold'] for p in people])
    scores={}
    for a,n in ATLASES.items():
        part=d/f'probe_{a}.json'
        if part.exists():scores[a]=read(part);continue
        features=np.empty((436,n*c['width']),np.float32); banks={};table=abide_coordinates(a)
        upper=np.triu_indices(n,1);mask=torch.zeros(n,n,dtype=torch.bool)
        with np.load(prior/'stage_probe_436'/(a+'.features.private.npz')) as f:
            assert str(f['roster_hash'])==roster;raw=f['raw']
        with torch.inference_mode():
            for i,p in enumerate(people):
                fc=source_matrix(sources[a,p['id']],n,banks)
                np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)),raw[i])
                g=prepare_graph(torch.from_numpy(fc),mask,table,arm)
                features[i]=model.encode(Batch.from_data_list([g])).numpy().ravel()
        oof,folds=logistic(features,y,fold,read(ARCH/'protocol.json')['C_grid'])
        np.save(d/f'{a}_oof.private.npy',oof)
        scores[a]={'AUROC':float(np.mean(folds)),'by_fold':folds}
        atomic_json(part,scores[a])
    atomic_json(d/'abide.json',scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['preflight','train','score','probe'])
    parser.add_argument('directory',type=Path)
    args=parser.parse_args();dest=args.directory;cfg=read(dest/'config.json')
    lock=(dest/(args.action+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if args.action=='train' and ((dest/'epoch_010.pt').exists() and (dest/'train.json').exists() and read(dest/'train.json')['epoch']==10):
        raise SystemExit(0)
    if args.action=='preflight':preflight(cfg,dest/'capacity.json')
    elif args.action=='score':score(cfg,dest)
    elif args.action=='probe':probe(cfg,dest)
    else:
        try:train(cfg,dest)
        except FloatingPointError as error:
            atomic_json(dest/'diverged.json',{'config':cfg,'reason':str(error)})
            raise
