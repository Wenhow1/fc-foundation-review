"""CPU-only engineering gate for Task 22 §8, with the registered H1 inputs."""
import fcntl
import math
import os
from pathlib import Path
import sys

if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.update(OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q))

import numpy as np
from sklearn.metrics import roc_auc_score
from common116 import ATLAS_ORDER, atlas_fc, mapping, torch
from external16.protocol import digest, read, write
from frozen_checkpoint import bind
from head1207_common import SOURCE, inputs
from task22.heads22 import h
from task22.registry import MODEL, OUT
from task22.representations import source
from train14 import single_layer

nn = torch.nn
F = torch.nn.functional
STAGES = ('a', 'b', 'c')
TASKS = ('asd', 'adhd', 'ucla')
PRIVATE = D/'private'/'finetune-smoke'
RECEIPT = OUT/'finetune-smoke.json'
ENCODER = ('position', 'network', 'profiles', 'layers', 'norms')


class Classifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(116*1024, 1)

    def set_stage(self, stage, epoch, head_epochs):
        parts = ENCODER if stage!='b' else ENCODER[:-1]
        self.encoder.requires_grad_(False)
        if stage!='c' or epoch>head_epochs:
            for name in parts:
                getattr(self.encoder,name).requires_grad_(True)

    def features(self, samples):
        encoded = self.encoder.encode([v[0] for v in samples])
        return torch.stack([(v[1].to(h.device)@h.double()).flatten().float() for v,h in zip(samples,encoded,strict=True)])

    def forward(self, samples):
        return self.head(self.features(samples)).flatten()


def classifier(kind):
    trained, build, _, checkpoint, _ = bind(MODEL)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        if kind=='random':
            random = single_layer()
            assert [(k,p.shape) for k,p in trained.state_dict().items()] == [
                (k,p.shape) for k,p in random.state_dict().items()]
            trained = random
        torch.manual_seed(11)
        model = Classifier(trained)
    return model, build, checkpoint


def graphs(task, atlas, ids, roster, dev, index, build):
    seen = set()
    for i in ids:
        key = roster['keys'][i]
        cell, fc, coords = atlas_fc(dev[task][key],atlas,index,seen,None)
        graph = build(cell,fc,coords,torch.zeros_like(fc,dtype=torch.bool),None,False)
        w, _ = mapping(cell)
        yield graph, torch.from_numpy(w)


def choose(ids,y):
    return np.sort(np.concatenate([ids[y[ids]==k][:2] for k in (0,1)]))


def bind_panels(build, dev, index):
    report = {}
    verifier,_,_ = classifier('pretrained')
    verifier.eval()
    for task in TASKS:
        private,roster,ref,_ = inputs(task)
        assigned = np.full(len(ref['y']),'',dtype='<U25')
        max_diff = 0.
        assert tuple(roster['atlas_order'])==ATLAS_ORDER[task]
        with torch.inference_mode():
            for atlas in roster['atlas_order']:
                ix = np.asarray(roster['views'][atlas])
                empty = assigned[ix]==''
                assigned[ix[empty]] = atlas
                official = np.load(SOURCE/f'dev-{task}-{atlas}.npy',mmap_mode='r',allow_pickle=False)
                for j in (0,len(ix)-1):
                    batch = list(graphs(task,atlas,ix[[j]],roster,dev,index,build))
                    source_features = official[j].ravel().astype(np.float32)
                    computed = verifier.features(batch)[0].numpy()
                    np.testing.assert_array_equal(computed,source_features)
                    max_diff = max(max_diff,float(np.max(np.abs(computed-source_features))))
        assert np.all(assigned!='')
        report[task] = dict(n=len(assigned),outer_folds=np.bincount(ref['fold'],minlength=5).tolist(),
                            atlas_counts={a:int(np.count_nonzero(assigned==a)) for a in roster['atlas_order']},
                            mapping_max_difference=max_diff, binding_sha=digest(private/'binding.json'))
    _,roster,ref,_ = inputs('ucla')
    y,fold,keys = (np.asarray(ref[k]) for k in ('y','fold','keys'))
    outer_train = np.flatnonzero(fold!=0)
    tr, va = h.inner_partition(outer_train,y,keys)[0]
    tr, va = choose(tr,y),choose(va,y)
    assert not (set(tr)&set(va)) and (fold[np.r_[tr,va]]!=0).all()
    assert len(tr)==len(va)==4 and set(y[tr])==set(y[va])=={0,1}
    batches = [list(graphs('ucla','Power264',ix,roster,dev,index,build)) for ix in (tr,va)]
    return (*batches,torch.as_tensor(y[tr],dtype=torch.float32),torch.as_tensor(y[va],dtype=torch.float32)),report


def step_lr(base,step,steps_per_epoch):
    if step <= steps_per_epoch:
        return base*step/steps_per_epoch
    progress = (step-steps_per_epoch)/(49*steps_per_epoch)
    return base*(1+math.cos(math.pi*min(1.,progress)))/2


def scores(model,data,y):
    model.eval()
    with torch.no_grad():
        logits = model(data)
        assert logits.isfinite().all() and logits.std()>0
        loss = F.binary_cross_entropy_with_logits(logits,y).item()
        auc = roc_auc_score(y.numpy(),logits.numpy())
    return dict(loss=loss,auc=float(auc),n=len(y),logit_sd=logits.std().item())


def set_verified(path, obj):
    tmp = path.with_suffix('.next')
    torch.save(obj,tmp)
    tmp.replace(path)


def atomically_link(src,path):
    tmp = path.with_suffix('.next')
    tmp.unlink(missing_ok=True)
    os.link(src,tmp)
    tmp.replace(path)


def fit_epochs(model, panel, stage, folder, end, *, head_epochs):
    train,valid,y,v = panel
    folder.mkdir(parents=True,exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    last = folder/'last.pt'
    checkpoint = torch.load(last,weights_only=False,map_location='cpu') if last.exists() else None
    history, step, best = [],0,None
    if checkpoint is not None:
        history,step,best = checkpoint['history'],checkpoint['step'],checkpoint['best']
        model.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])
        assert read(folder/'epochs.json')==history and step==len(history)
        assert scores(model,valid,v)==history[-1]['validation']
    for epoch in range(len(history)+1,end+1):
        model.set_stage(stage,epoch,head_epochs)
        model.train()
        step += 1
        for group in opt.param_groups:
            group['lr'] = step_lr(1e-4,step,1)
        opt.zero_grad(set_to_none=True)
        weight = len(y)/(2*torch.bincount(y.long(),minlength=2))[y.long()]
        logit = model(train)
        loss = F.binary_cross_entropy_with_logits(logit,y,weight=weight)
        assert loss.isfinite()
        loss.backward()
        grads = [name for name,p in model.named_parameters() if p.grad is not None]
        assert 'head.weight' in grads
        assert any(x.startswith('encoder.layers.') for x in grads)==(stage!='c' or epoch>head_epochs)
        assert any(x.startswith('encoder.norms.') for x in grads)==(stage!='b' and (stage!='c' or epoch>head_epochs))
        assert not any(x.startswith(('encoder.decoder.','encoder.projector.','encoder.predictor.')) for x in grads)
        assert torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)>0
        opt.step()
        train_scores = scores(model,train,y)
        validation = scores(model,valid,v)
        history.append(dict(epoch=epoch,updates=step,lr=opt.param_groups[0]['lr'],loss=loss.item(),
                            train=train_scores,validation=validation,head_only=stage=='c' and epoch<=head_epochs))
        improved = best is None or validation['loss'] < best['loss']
        if improved:
            best = dict(epoch=epoch,loss=validation['loss'])
        state = dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,step=step,best=best)
        set_verified(last,state)
        atomically_link(last,folder/f'epoch_{epoch:03}.pt')
        if improved:
            atomically_link(last,folder/'best.pt')
        write(folder/'epochs.json',history)
        for name,n,rows in [('last.pt',epoch,history),(f'epoch_{epoch:03}.pt',epoch,history),
                            ('best.pt',best['epoch'],history[:best['epoch']])]:
            payload = torch.load(folder/name,weights_only=False,map_location='cpu',mmap=True)
            assert payload['step']==n and payload['history']==rows
        assert read(folder/'epochs.json')==history
    return history


def storages(value):
    found = {}
    def visit(x):
        if isinstance(x,torch.Tensor):
            mem = x.untyped_storage()
            found[mem.data_ptr()] = mem.nbytes()
        elif isinstance(x,dict):
            for child in x.values():
                visit(child)
        elif isinstance(x,(tuple,list)):
            for child in x:
                visit(child)
    visit(value)
    return found


def profile(model, samples, y, stage):
    model.train()
    model.set_stage(stage,2,1)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    constants = storages([model.state_dict(),[(x,g.x,g.edge_index,g.edge_attr,g.pool,w) for (_,x,g),w in samples],y])
    saved = {}
    def pack(tensor):
        saved.update(storages(tensor))
        return tensor
    optimizer.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        logits = model(samples)
        loss = F.binary_cross_entropy_with_logits(logits,y)
        loss.backward()
    optimizer.step()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    grad_moments = storages([[p.grad for p in model.parameters()],optimizer.state_dict()])
    fixed = sum(constants.values())
    activation = sum(size for ptr,size in saved.items() if ptr not in constants)
    training = sum(size for ptr,size in grad_moments.items() if ptr not in constants)
    # One 4096-edge BlockGINE tile in FP32, excluding CUDA library/workspace and allocator overhead.
    tile = 4096*1024*4
    return dict(trainable_with_head=parameters,fixed_bytes=fixed,saved_activation_bytes=activation,
                grad_optimizer_bytes=training,gine_tile_bytes=tile,tensor_estimate_bytes=fixed+activation+training+tile)


def run():
    dev,index = source()
    _,build,_,checkpoint,_ = bind(MODEL)
    panel,cohorts = bind_panels(build,dev,index)
    fits = []
    for kind in ('pretrained','random'):
        for stage in STAGES:
            folder = PRIVATE/kind/stage
            torch.manual_seed(11)
            model,_,_ = classifier(kind)
            fit_epochs(model,panel,stage,folder,1,head_epochs=1)
            del model
            model,_,_ = classifier(kind)
            history = fit_epochs(model,panel,stage,folder,2,head_epochs=1)
            fits.append(dict(init=kind,stage=stage,updates=history[-1]['updates'],
                             best=torch.load(folder/'best.pt',weights_only=False,mmap=True)['step'],
                             validation_losses=[x['validation']['loss'] for x in history],
                             c_switch=stage=='c' and history[0]['head_only'] and not history[1]['head_only']))
            write(RECEIPT,dict(state='running',cohorts=cohorts,smoke=fits))
    memory = []
    for stage in STAGES:
        for n in (1,4):
            model,_,_ = classifier('pretrained')
            memory.append(dict(stage=stage,batch=n,nodes=264,**profile(model,panel[0][:n],panel[2][:n],stage)))
    write(RECEIPT,dict(state='complete',base_sha=digest(checkpoint),cohorts=cohorts,smoke=fits,memory=memory))


if __name__=='__main__':
    os.umask(0o077)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    assert not torch.cuda.is_available()
    with (D/'finetune-smoke.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists() and read(RECEIPT).get('state')=='complete':
            sys.exit(0)
        write(RECEIPT,dict(state='binding'))
        try:
            run()
        except Exception as exc:
            state = read(RECEIPT)
            write(RECEIPT,dict(state,state='failed',reason=type(exc).__name__))
            raise
