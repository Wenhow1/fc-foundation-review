"""Bounded CPU engineering training. No family-independent evaluation claim."""
import copy, datetime, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from .model import SharedGPS, build_graph, edge_mask, reconstruction_loss


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_for(seed, subject, atlas, phase, epoch=0):
    return int(digest([seed, list(subject), atlas, phase, epoch])[:15], 16)


def _numpy_json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_json(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, default=_numpy_json));temp.replace(path)


def atomic_checkpoint(path, value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temp);temp.replace(path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)


def data_digest(samples):
    h=hashlib.sha256()
    for s in samples:
        h.update(json.dumps(list(s['subject_key'])).encode())
        for v in s['views']:
            h.update(v['atlas_id'].encode());h.update(v['fc'].contiguous().numpy().tobytes())
    return h.hexdigest()


def masks_for(samples, config, phase, epoch=0):
    return [[edge_mask(v['fc'], config['mask_ratio'], seed_for(config['seed'],s['subject_key'],v['atlas_id'],phase,epoch))
             for v in s['views']] for s in samples]


def mean_targets(train):
    groups={}
    for s in train:
        for v in s['views']:groups.setdefault(v['atlas_id'],[]).append(v['fc'])
    return {k:torch.stack(v).mean(0) for k,v in groups.items()}


@torch.no_grad()
def evaluate(model, samples, masks, means, graph_builder=build_graph):
    model.eval();subjects=[];by_atlas={};zero=[];group=[]
    for s,ms in zip(samples,masks):
        ls=[];zs=[];gs=[]
        for v,m in zip(s['views'],ms):
            a=v['fc'];p=model([graph_builder(a,m)])[0]
            loss=reconstruction_loss(p,a,m).item();ls.append(loss)
            by_atlas.setdefault(v['atlas_id'],[]).append(loss)
            zs.append(reconstruction_loss(torch.zeros_like(a),a,m).item())
            gs.append(reconstruction_loss(means[v['atlas_id']],a,m).item())
        subjects.append(float(np.mean(ls)));zero.append(float(np.mean(zs)));group.append(float(np.mean(gs)))
    result={'mse':float(np.mean(subjects)), 'by_atlas_mse':{k:float(np.mean(v)) for k,v in by_atlas.items()},
            'zero_baseline_mse':float(np.mean(zero)), 'training_group_mean_baseline_mse':float(np.mean(group))}
    if not np.isfinite(result['mse']):raise RuntimeError('nonfinite validation loss')
    return result


def train_epoch(model, optimizer, train, masks, seed, epoch, graph_builder=build_graph):
    model.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    total=[];grad_norms=[]
    for step,i in enumerate(order, 1):
        s=train[i];optimizer.zero_grad();values=[]
        for v,m in zip(s['views'],masks[i]):
            a=v['fc'];prediction=model([graph_builder(a,m)])[0]
            loss=reconstruction_loss(prediction,a,m)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
            # Accumulating divided gradients equals averaging all views of this person.
            (loss/len(s['views'])).backward();values.append(loss.item())
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        grad_norms.append(float(norm));optimizer.step();total.append(float(np.mean(values)))
        if len(order) >= 100 and step % 100 == 0:
            print(f'epoch {epoch}: trained {step}/{len(order)} participants', flush=True)
    return {'online_train_mse':float(np.mean(total)), 'max_unclipped_gradient_norm':max(grad_norms),
            'optimizer_steps':len(train)}


def train_run(train, validation, config, out, provenance, resume=False, stop_after=None, *, model_factory=SharedGPS, graph_builder=build_graph):
    """Resume only own trusted checkpoints; immutable config/data/source fingerprint."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train_keys={tuple(s['subject_key']) for s in train};val_keys={tuple(s['subject_key']) for s in validation}
    if not train or not validation or train_keys & val_keys or len(train_keys)!=len(train) or len(val_keys)!=len(validation):
        raise ValueError('nonempty unique participant-disjoint engineering partitions required')
    if any(not s['views'] for s in train+validation):raise ValueError('empty participant views')
    seed_all(config['seed']);model=model_factory(**config['model'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    context={'config':config,'train_data_sha256':data_digest(train),'validation_data_sha256':data_digest(validation),'provenance':provenance}
    fingerprint=digest(context);last=out/'last.pt'
    probe_people = config.get('train_probe_people')
    probe_train = train if probe_people is None else sorted(
        train, key=lambda sample: digest([config['seed'], list(sample['subject_key']), 'probe'])
    )[:probe_people]
    means=mean_targets(train);vm=masks_for(validation,config,'validation');tm=masks_for(probe_train,config,'train_probe')
    mask_sha=hashlib.sha256(b''.join(m.numpy().tobytes() for ms in vm for m in ms)).hexdigest()
    start=0;history=[];best=float('inf');best_epoch=None
    if resume:
        state=torch.load(last,map_location='cpu',weights_only=False)
        if state['fingerprint']!=fingerprint or state['validation_mask_sha256']!=mask_sha:
            raise ValueError('resume config/data/source/mask mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        start=state['epoch'];history=state['history'];best=state['best'];best_epoch=state['best_epoch'];initial=state['initial']
        torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        restored=evaluate(model,validation,vm,means,graph_builder)
        if restored != history[-1]['validation']:
            raise RuntimeError('restored model does not reproduce saved validation metrics')
        atomic_json(out/'resume_receipt.json',{'restored_epoch':start,'validation_reproduced_exactly':True,
                    'restored_validation_mse':restored['mse'],'fingerprint':fingerprint})
    else:
        if last.exists():raise FileExistsError('run exists; resume explicitly or choose a new directory')
        initial={'validation':evaluate(model,validation,vm,means,graph_builder),'train_fixed_probe':evaluate(model,probe_train,tm,means,graph_builder)}
        atomic_json(out/'context.json',context)
    end=min(config['epochs'],stop_after if stop_after is not None else config['epochs'])
    if end<start:raise ValueError('requested endpoint precedes checkpoint')
    for epoch in range(start+1,end+1):
        atomic_json(out/'progress.json',{'phase':'training','epoch':epoch,'target_epochs':config['epochs'],'completed_epochs':epoch-1})
        tr=train_epoch(model,optimizer,train,masks_for(train,config,'train',epoch),config['seed'],epoch,graph_builder)
        val=evaluate(model,validation,vm,means,graph_builder);probe=evaluate(model,probe_train,tm,means,graph_builder)
        history.append({'epoch':epoch,**tr,'validation':val,'train_fixed_probe':probe})
        improved=val['mse']<best
        if improved:best=val['mse'];best_epoch=epoch
        state={'epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'history':history,'initial':initial,
               'best':best,'best_epoch':best_epoch,'fingerprint':fingerprint,'validation_mask_sha256':mask_sha,
               'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()}
        atomic_checkpoint(last,state)
        if epoch%5==0 or epoch==config['epochs'] or epoch in config.get('checkpoint_epochs', []):atomic_checkpoint(out/f'epoch_{epoch:03d}.pt',state)
        if improved:
            atomic_checkpoint(out/'best.pt',state);atomic_json(out/'best.json',{'epoch':epoch,'fixed_validation_mse':best})
        atomic_json(out/'history.json',history)
        print(json.dumps({'epoch':epoch,'train_fixed_probe_mse':probe['mse'],'validation_mse':val['mse'],'best_epoch':best_epoch}),flush=True)
    result={'phase':'complete' if end==config['epochs'] else 'segment_complete','completed_epochs':end,
            'target_epochs':config['epochs'],'train_people':len(train),'validation_people':len(validation),
            'initial':initial,'final':history[-1] if history else None,'best_epoch':best_epoch,'best_validation_mse':best,
            'validation_mask_sha256':mask_sha,'fingerprint':fingerprint,'scope':config.get('purpose', 'participant-disjoint engineering run') + '; family and scan QC not verified'}
    atomic_json(out/'progress.json',result);return result
