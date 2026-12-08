"""Freeze the signed C3ns-half encoder and fit the registered F-B readout."""
import os
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))
CUDA = os.environ.get('CUDA_VISIBLE_DEVICES')

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from common116 import atlas_fc, average_views, bind, cohorts, row_views, torch
from external16.protocol import digest, read, write
from seed12_metrics import paired_draws, task_metrics
from task22.multiview_fit import atlas_dev, native_lr, weighted_dev
from task22.multiview_readout import connect_grams, public_banks, weighted_grams

source = spec_from_file_location('task10a_frozen_fusion',Q.parent/'task10a/fusion.py')
original = module_from_spec(source)
source.loader.exec_module(original)
Head, checkpoint = original.Head, original.checkpoint

if CUDA is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = CUDA

TASKS = {'asd': ('CC200','AAL116'), 'adhd': ('Power264','AAL116sphere','CC200sphere'),
         'ucla': ('Power264','AAL116sphere')}
COUNTS = {'asd': 718, 'adhd': 277, 'ucla': 171}
DECAYS = (.001,.01,.1)
BATCH = 8
EPOCHS = 20
PROTOCOL = 'native-overlap-mm-v1'
ROOT = D/'private'/PROTOCOL
RESULTS = D/'results'
SECTION19 = Q/'task22/private/multiview19'
OLD_MAP_SHA = '9fda405760457c223148c4d39766f95cea586757ebb32d30e39040af29e5ac91'
NODES = {'CC200': 200, 'AAL116': 116, 'Power264': 264, 'AAL116sphere': 116,
         'CC200sphere': 200}


class FusionHead(Head):
    def __init__(self, weights):
        super().__init__(weights[0], 'FB')
        for index, weight in enumerate(weights[1:],1):
            weight = weight/weight.sum(1,keepdim=True).clamp_min(1e-12)
            self.register_buffer(f'aux_{index}',weight)
        if self.w.shape[0] != 200:
            self.head = torch.nn.Linear(self.w.shape[0]*1024,1)

    def forward(self, primary, auxiliary, available):
        if len(auxiliary) == 1:
            return super().forward(primary,auxiliary[0],available[:,0])
        fused = torch.zeros_like(primary)
        count = torch.zeros_like(primary[..., :1])
        for i, other in enumerate(auxiliary):
            overlap = self.w if i==0 else getattr(self,f'aux_{i}')
            valid = available[:,i,None,None] & (overlap>0).any(1)[None,:,None]
            args = SimpleNamespace(w=overlap, kind=self.kind, q=self.q, k=self.k, gate=self.gate)
            blended = Head.combine(args,primary,other,available[:,i])
            fused = fused + torch.where(valid,blended,0.)
            count = count + valid
        matrix = torch.where(count>0,fused/count.clamp_min(1),primary)
        return self.head(matrix.flatten(1)).ravel()


def overlaps(task, coords):
    if task=='asd':
        path = Q.parent/'arch25/task5/a0/whole-AAL116-0/ABIDE-I__CC200.npy'
        assert digest(path)==OLD_MAP_SHA
        return [np.load(path,allow_pickle=False).astype(np.float32)]
    primary, *auxiliary = TASKS[task]
    radius = 10.  # The registered MNI sphere-support radius used by the geometry audit.
    matrices = []
    for atlas in auxiliary:
        separation = np.linalg.norm(coords[primary][:,None]-coords[atlas][None,:],axis=-1)
        scaled = np.minimum(separation/radius, 2.)
        # Fractional intersection volume for two equal-radius spheres.
        matrices.append(((4.+scaled)*(2.-scaled)**2/16.).astype(np.float32))
    return matrices


def select_panel(task, seed):
    dev,_,index,_ = cohorts()
    tag = f'C3ns-s{seed}-half'
    rows = dev[task]
    previous = read(SECTION19/tag/f'dev-{task}.private.json')
    assert all(previous[k]==[r[field] for r in rows] for k,field in
               (('keys','key'),('y','y'),('fold','fold')))
    assert all(len(previous['p']['public'][name])==len(rows) for name in ('b','R','W','c'))
    present = [row_views(r,index) for r in rows]
    atlases = TASKS[task]
    if task!='asd':
        assert all(atlases[0] in a and set(a)<=set(atlases) for a in present)
    ix = np.flatnonzero([set(a)==set(atlases) if task=='asd' else True for a in present])
    assert len(ix)==COUNTS[task]
    rows = [rows[i] for i in ix]
    assert all(atlases[0] in row_views(r,index) for r in rows)
    ref = {k:[row[field] for row in rows] for k,field in
           (('keys','key'),('y','y'),('fold','fold'),('site','site'))}
    return tag,rows,index,ref,previous,ix


def encode(tag, task, rows, index, folder, expected):
    encoder,build,ck,weight,_ = bind(tag)
    sha = digest(weight)
    assert sha==expected and ck['epoch']==20 and len(encoder.layers)==1
    assert not any(p.requires_grad for p in encoder.parameters())
    n = len(rows)
    result, coords, counts = {}, {}, {}
    present = [row_views(row,index) for row in rows]
    known = set()
    with torch.inference_mode():
        for atlas in TASKS[task]:
            ix = np.flatnonzero([atlas in avail for avail in present])
            assert len(ix)
            m = NODES[atlas]
            lookup = np.full(n,-1,dtype=int)
            lookup[ix] = np.arange(len(ix))
            bank = np.lib.format.open_memmap(folder/f'{atlas}.npy',mode='w+',dtype='float32',
                                            shape=(len(ix),m,1024))
            xyz = None
            for j,i in enumerate(ix):
                cell,fc,one_xyz = atlas_fc(rows[i],atlas,index,known,xyz)
                points = np.asarray(one_xyz,dtype=np.float64)*100.  # Restore MNI mm from encoder xyz/100.
                if atlas in coords:
                    np.testing.assert_allclose(points,coords[atlas],rtol=0,atol=1e-5)
                else:
                    coords[atlas] = points
                if atlas=='Power264':
                    xyz = one_xyz
                g = build(cell,fc,one_xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
                z = encoder.encode([g])[0].numpy()
                assert z.shape==(m,1024) and np.isfinite(z).all()
                bank[j] = z
            bank.flush()
            result[atlas] = (lookup,bank)
            counts[atlas] = len(ix)
    matrices = overlaps(task,coords)
    assert all(w.shape==(NODES[TASKS[task][0]],NODES[atlas]) and np.isfinite(w).all()
               and (w>=0).all() and (w>0).any()
               for atlas,w in zip(TASKS[task][1:],matrices,strict=True))
    assert all(0 < np.count_nonzero(w) < .2*w.size for w in matrices)
    return result,matrices,counts


def batches(ix):
    return (ix[i:i+BATCH] for i in range(0,len(ix),BATCH))


def evaluate(model, bank, ix, device, active=None):
    values, availability = [], []
    for lookup, data in bank.values():
        pos = lookup[ix]
        x = np.array(data[np.maximum(pos,0)],copy=True)
        x[pos<0] = 0.
        values.append(torch.from_numpy(x).to(device))
        availability.append(pos>=0)
    assert availability[0].all()
    auxiliary = np.stack(availability[1:],axis=1)
    if active is not None:
        auxiliary &= active[:,None]
    return model(values[0],values[1:],torch.as_tensor(auxiliary,device=device))


def score(model, bank, ix, y, device):
    model.eval()
    with torch.inference_mode():
        p = torch.cat([evaluate(model,bank,b,device).sigmoid().cpu() for b in batches(ix)]).numpy().astype(float)
    assert np.isfinite(p).all()
    truth = y[ix]
    return p,dict(n=len(ix),loss=log_loss(truth,p,labels=[0,1]),auc=roc_auc_score(truth,p),
                  acc=float(np.mean((p>=.5)==truth)))


def fit(bank, weights, y, train, valid, outer, decay, epochs, folder, device, *, through=None, refit=False):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(11+outer)
    model = FusionHead(weights).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=decay)
    target = torch.as_tensor(y,dtype=torch.float32,device=device)
    ratio = target.new_tensor(np.count_nonzero(y[train]==0)/np.count_nonzero(y[train]==1))
    stamp = dict(decay=decay,epochs=epochs,outer=outer,refit=refit)
    path = folder/'last.pt'
    history = []
    if path.is_file():
        saved = torch.load(path,map_location='cpu',weights_only=False)
        assert saved['stamp']==stamp
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'])
        history = saved['history']
    for epoch in range(len(history)+1, (through or epochs)+1):
        start = time.monotonic()
        generator = np.random.default_rng(11000+outer*100+epoch)
        model.train()
        for ix in batches(generator.permutation(train)):
            opt.zero_grad(set_to_none=True)
            z = evaluate(model,bank,ix,device,generator.random(len(ix))>=.25)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z,target[ix],pos_weight=ratio)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
        record = dict(epoch=epoch,train=score(model,bank,train,y,device)[1],
                      seconds=time.monotonic()-start,gate=float(model.gate.detach()))
        if not refit:
            record['validation'] = score(model,bank,valid,y,device)[1]
        history.append(record)
        state = dict(stamp=stamp,model=model.state_dict(),optimizer=opt.state_dict(),history=history,
                     rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None)
        if not refit and record['validation']['loss']==min(row['validation']['loss'] for row in history):
            checkpoint(folder/'best.pt',state)
        checkpoint(path,state)
        write(folder/'metrics.json',history)
    return model,history


def asd_controls(tag, index, sha, ref, keep):
    source = cohorts()[0]['asd']
    full = public_banks(tag,'dev','asd',source,index,sha,TASKS['asd'])
    bank = {}
    for atlas,(ix,x,mask) in full.items():
        take = np.isin(ix,keep)
        bank[atlas] = np.searchsorted(keep,ix[take]),x[take],mask[take]
    n = len(keep)
    gram,avail = connect_grams((bank,),(n,))
    fit_ref = dict(ref,site=['all']*n)
    result,_ = atlas_dev(gram,avail,fit_ref,'asd')
    ordered = [np.asarray(fit_ref[k]) for k in ('y','site','fold','keys')]
    y,site,fold,keys = ordered
    flattened = average_views(bank,n)
    result['R'],_,_ = native_lr(flattened@flattened.T,y,site,fold,keys,keys,np.ones(n,dtype=bool))
    del flattened
    result['W'],_ = weighted_dev(weighted_grams(bank,n),fit_ref)
    return result


def summarize(ref, predictions, mask):
    example = {k:np.asarray(v)[mask] for k,v in ref.items()}
    scores = {k:task_metrics(example,p[mask]) for k,p in predictions.items()}
    result = {}
    for name in ('b','R','W','c'):
        boot = paired_draws(dict(example,p=predictions['FB'][mask]),dict(example,p=predictions[name][mask]))
        result[name] = dict(delta=(scores['FB']-scores[name])[:2].tolist(),
                            ci95=np.quantile(boot[:,:2],[.025,.975],axis=0).T.tolist())
    return dict(n=int(mask.sum()),metrics={k:x.tolist() for k,x in scores.items()},paired=result)


def work(task, seed, mode):
    tag, rows, index, ref, previous, keep = select_panel(task,seed)
    smoke = mode=='smoke'
    device = 'cpu' if smoke else 'cuda'
    folder = ROOT/tag/task/mode
    folder.mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    receipt = folder/('restore-verified.json' if smoke else 'complete.json')
    if receipt.is_file():
        return
    torch.set_num_threads(1)
    if not smoke:
        limit = (int(os.environ['TASK24_GPU_MIB'])-1024)*2**20
        torch.cuda.set_per_process_memory_fraction(min(1,limit/torch.cuda.get_device_properties(0).total_memory))
    y,fold,site = (np.asarray(ref[k]) for k in ('y','fold','site'))
    manifest_sha = hashlib.sha256('\n'.join(ref['keys']).encode()).hexdigest()
    if smoke:
        # Cover each class and, for ADHD, include both the multi- and single-view sites.
        cells = [(k,c,s) for k in range(5) for c in (0,1) for s in
                 (tuple(np.unique(site)) if task=='adhd' else (None,))]
        subset = np.concatenate([np.flatnonzero((fold==k)&(y==c)&((site==s) if s else True))[:2]
                                 for k,c,s in cells])
        y,fold = y[subset],fold[subset]
        rows = [rows[i] for i in subset]
    with tempfile.TemporaryDirectory(prefix=f'fc24-{seed}-{task}-') as cache:
        bank,mats,counts = encode(tag,task,rows,index,Path(cache),previous['checkpoint'])
        w = [torch.from_numpy(x) for x in mats]
        geometry = [dict(sha256=hashlib.sha256(m.tobytes()).hexdigest(),edges=int(np.count_nonzero(m)),
                         support=int(np.count_nonzero(m.any(1)))) for m in mats]
        predictions = np.full(len(rows),np.nan)
        for outer in range(1 if smoke else 5):
            path = folder/f'fold{outer}'
            train,test = np.flatnonzero(fold!=outer),np.flatnonzero(fold==outer)
            fit_idx,valid_idx = next(StratifiedShuffleSplit(n_splits=1,test_size=.25,
                                        random_state=11+outer).split(train,y[train]))
            fit_ids,val_ids = train[fit_idx],train[valid_idx]
            assert not set(test).intersection(fit_ids) and not set(test).intersection(val_ids)
            if smoke:
                smoke_fit(bank,w,y,fit_ids,val_ids,outer,path,counts,task)
                break
            state = path/'oof.private.json'
            if state.is_file():
                saved = read(state)
                assert saved['checkpoint']==previous['checkpoint'] and saved['held']==test.tolist()
                predictions[test] = saved['probabilities']
                continue
            trials = []
            for decay in DECAYS:
                _, history = fit(bank,w,y,fit_ids,val_ids,outer,decay,EPOCHS,
                                 path/f'decay-{decay:g}',device)
                loss,epoch = min((r['validation']['loss'],r['epoch']) for r in history)
                trials.append((loss,decay,epoch))
            _,decay,epoch = min(trials)
            write(path/'selection.json',dict(decay=decay,epoch=epoch,trials=trials))
            model,_ = fit(bank,w,y,train,None,outer,decay,epoch,path/'refit',device,refit=True)
            p,_ = score(model,bank,test,y,device)
            predictions[test] = p
            write(state,dict(held=test.tolist(),probabilities=p.tolist(),checkpoint=previous['checkpoint']))
        if smoke:
            write(receipt,dict(task=task,seed=seed,n=len(rows),counts=counts,steps=2,
                               geometry=geometry))
            return
        coverage = np.sum([lookup>=0 for lookup,_ in bank.values()],axis=0)
        assert np.isfinite(predictions).all()
        if task=='adhd':
            assert not any(r['site']=='KKI' and n!=1 for r,n in zip(rows,coverage))
    if task=='asd':
        controls = asd_controls(tag,index,previous['checkpoint'],ref,keep)
    else:
        controls = {k:np.asarray(previous['p']['public'][k])[keep] for k in ('b','R','W','c')}
    variants = dict(FB=predictions,**controls)
    assert all(np.isfinite(p).all() and p.shape==predictions.shape for p in variants.values())
    panels = {'all':np.ones(len(rows),dtype=bool)}
    if task=='adhd':
        panels['PKU_multi'] = (site=='PKU')&(coverage>1)
        panels['KKI_single'] = (site=='KKI')&(coverage==1)
    results = {k:summarize(ref,variants,mask) for k,mask in panels.items()}
    write(folder/'predictions.private.json',dict(**ref,p={k:v.tolist() for k,v in variants.items()},
                                               checkpoint=previous['checkpoint'],coverage=coverage.tolist()))
    write(RESULTS/f'{tag}-{task}.json',dict(task=task,seed=seed,counts=counts,panels=results,
                                        geometry=geometry,manifest_sha=manifest_sha,
                                        checkpoint=previous['checkpoint']))
    write(receipt,dict(n=len(rows),task=task,seed=seed,peak_cuda_bytes=torch.cuda.max_memory_reserved()))


def smoke_fit(bank,w,y,tr,va,outer,path,counts,task):
    fit(bank,w,y,tr,va,outer,.01,2,path,'cpu',through=1)
    for name in ('last.pt','best.pt'):
        state = torch.load(path/name,map_location='cpu',weights_only=False)
        assert state['optimizer']['state'] and len(state['history'])==1
    model,history = fit(bank,w,y,tr,va,outer,.01,2,path,'cpu')
    assert len(history)==2 and history[-1]['gate']!=0
    for name in ('last.pt','best.pt'):
        state = torch.load(path/name,map_location='cpu',weights_only=False)
        assert state['optimizer']['state']
    arrays = [torch.as_tensor(np.array(data[:2])) for _,data in bank.values()]
    primary, *auxiliary = arrays
    off = torch.zeros((2,len(w)),dtype=torch.bool)
    torch.testing.assert_close(model(primary,auxiliary,off),model.head(primary.flatten(1)).ravel(),rtol=0,atol=0)
    if len(w)==1 and w[0].shape[0]==200:
        old = Head(w[0],'FB')
        old.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(primary,auxiliary,~off),old(primary,auxiliary[0],(~off)[:,0]),rtol=0,atol=0)
    if task=='adhd':
        assert counts['Power264'] > counts['AAL116sphere'] and len(w)==2


if __name__=='__main__':
    os.umask(0o077)
    task,seed,mode=sys.argv[1:]
    assert task in TASKS and int(seed) in (11,12,13,14) and mode in ('smoke','train')
    work(task,int(seed),mode)
