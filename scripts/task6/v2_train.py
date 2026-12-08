"""V2 training, admission measurements and CPU resume check share the same entry."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from v2_model import ARMS,V2,inputs,legacy
from architecture02_models import ARMS as DESIGN_PROBES
from school_v2_probes import ARMS as SCHOOL_PROBES
from v2_pretrain_preflight import edge_mask
from v2_release import Abcd, GEOMETRY, development_index, development_views, load_roster

ROOT=Path(__file__).resolve().parent
P=ROOT/'private'
def read(p): return json.loads(p.read_text())
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def seed(*items):
    return int.from_bytes(hashlib.sha256(json.dumps(items).encode()).digest()[:8],'little') % (2**32)
def dump(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False)+'\n');tmp.replace(p)

class Clean:
    def __init__(self):
        record=read(ROOT/'freeze.json')
        for name in ('Clean','validation.json','mask-index.json','masks.bin'):
            path=P/(name+'.json' if name=='Clean' else name)
            assert digest(path)==record['hashes'][name]
        self.split_path=P/'Clean.json'
        self.train=read(self.split_path)['people']
        self.validation=read(P/'validation.json')
        assert not set(self.train)&set(self.validation)
        path=legacy.e.DATA/'index.private.json'
        signed=read(legacy.e.DATA/'receipt.json')
        assert digest(path)==signed['files'][path.name]
        self.rows={r['dataset']+'/'+r['id']:r for r in read(path)}
        self.seen=set()
        blob=(P/'masks.bin').read_bytes()
        self.masks={(ds+'/'+sid,a):np.unpackbits(np.frombuffer(blob[o:o+l],np.uint8),bitorder='little',count=n*n).reshape(n,n).astype(bool)
                    for ds,sid,a,n,o,l in read(P/'mask-index.json')}
        extra=legacy.e.DATA/'new_masks.private.npz'
        assert digest(extra)==signed['files'][extra.name]
        with np.load(extra) as z:
            for sid in z.files:
                who='ADNI2/'+sid
                if who in self.validation:self.masks[who,'AAL116sphere']=z[sid].copy()

    def use_double_holdout(self, name="Clean", available_smoke=False, design=False):
        self.split_path, people = load_roster(ROOT, name, design=design)
        assert not set(people).intersection(self.validation)
        eligible = {key for key in people if key.startswith("ABIDE-II/")}
        for value in list(self.rows.values()):
            if value["dataset"] == "ABIDE-II":
                key = "ABIDE-II/" + str(int(value["id"].removeprefix("sub-")))
                if key in self.rows and self.rows[key] is not value:
                    raise ValueError("Duplicate ABIDE-II subject in the signed index")
                self.rows[key] = value
        self.approved = development_index(ROOT, eligible) if eligible else {}
        if self.approved.keys() & self.rows.keys():
            raise ValueError("Duplicate FC source for approved participant")
        self.rows.update({k: dict(dataset="ABIDE-II", atlases=r["atlases"]) for k, r in self.approved.items()})
        if name == "Clean+ABCD":
            self.abcd = Abcd(ROOT.parents[1], people)
            self.rows.update({k: dict(dataset="ABCD", atlases=["Shen268"]) for k in self.abcd.index})
        missing = set(people) - self.rows.keys()
        if missing and not available_smoke:
            raise ValueError(f"{name} {len(people)} is waiting for {len(missing)} registered FC inputs")
        self.train = [key for key in people if key not in missing]

    def views(self,key):
        if key.startswith("ABCD/"):
            return self.abcd.views(key)
        if key in getattr(self, "approved", {}):
            return development_views(ROOT, self.approved[key], self.seen)
        return list(legacy.e.w.views(self.rows[key],legacy.e.DATA,self.seen))

    def example(self,key,data,epoch,side,arm,validation=False):
        a,fc,xyz=data
        k=seed(11 if validation else getattr(self,"seed",11),key,a,epoch,side)
        mask=torch.from_numpy(self.masks[key,a]) if validation else edge_mask(fc,.5,k)
        pairs=mask.triu(1).nonzero().T
        cell=key.split('/')[0]+'/'+a
        args = (GEOMETRY.get(cell,cell), fc, xyz, mask, torch.Generator().manual_seed(k+1))
        if arm in DESIGN_PROBES and not validation:
            from architecture02_models import training_view
            g = training_view(arm, *args)
        elif arm in SCHOOL_PROBES and not validation:
            from school_v2_probes import training_view
            g = training_view(arm, *args)
        else:
            g = inputs(*args, not validation and arm != "noNodeMask")
        g[2].atlas_dataset = GEOMETRY.get(cell,cell).split("/")[0]
        return g,pairs,fc[tuple(pairs)]

    def pair(self,key,epoch,arm):
        views=self.views(key)
        rng=np.random.RandomState(seed(getattr(self,'seed',11),key,epoch,'pair'))
        order=rng.permutation(len(views))
        twin=order[1] if len(order)>1 and arm!='sameAtlas' else order[0]
        return [self.example(key,views[i],epoch,side,arm) for side,i in enumerate((order[0],twin))]

@torch.no_grad()
def validate(model,data,keys):
    model.eval();scores=[]
    for k in keys:
        vals=[]
        for view in data.views(k):
            g,ij,y=data.example(k,view,0,0,model.arm,True)
            h=model.encode([g])[0]
            vals.append(float(model.reconstruct(h,ij,y)))
        scores.append(np.mean(vals))
    return float(np.mean(scores))

def atomic_link(src,dst):
    p=dst.with_suffix('.next');p.unlink(missing_ok=True);os.link(src,p);p.replace(dst)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','train','measure','checks','diagnostic'])
    parser.add_argument('--arm',choices=ARMS+DESIGN_PROBES+SCHOOL_PROBES,default='full')
    parser.add_argument('--batch',type=int,choices=[1,2,4,16],default=2)
    parser.add_argument('--weight',type=float,choices=[.1,1.],default=.1)
    parser.add_argument('--cohort',choices=['legacy','double-holdout','clean-abcd','design-clean','design-abcd'],default='legacy')
    parser.add_argument('--through',type=int,default=20)
    parser.add_argument('--warm-epochs',type=int,choices=[1,2],default=1)
    parser.add_argument('--lr-factor',type=float,choices=[1.,.5,.25],default=1.)
    parser.add_argument('--available-smoke',action='store_true',help='CPU integration check on available inputs only')
    from repair_run import add_arguments, validate_arguments, isolated_directory, load_parent, old_unmodified_continuation
    add_arguments(parser)
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--stable',action='store_true',help='Task 7 linear output and numerical stop')
    parser.add_argument('--stress',action='store_true',help='Task 7 original 0.004 peak stress')
    parser.add_argument('--decoder',choices=['linear','tanh'],default='linear')
    args=parser.parse_args()
    if args.stress:
        parser.error('task 7 stress mode withdrawn')
    if args.stress and not args.stable:
        parser.error('--stress requires --stable')
    if args.stable and args.repair_from:
        parser.error('stable runs start with their own initialization')

    validate_arguments(parser,args)
    repairing=args.repair_from is not None
    if args.available_smoke and (args.mode != 'smoke' or args.cohort == 'legacy'):
        parser.error('--available-smoke is restricted to released-roster CPU checks')
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    cpu=args.mode in ('smoke','checks')
    device=torch.device('cpu' if cpu else 'cuda')
    data=Clean()
    data.seed=args.seed
    if args.mode == "train" and args.cohort == "legacy":
        parser.error("Formal runs require a released roster")
    if args.cohort in ("clean-abcd", "design-abcd") and args.arm != "full":
        parser.error("Clean+ABCD is registered for the full arm only")
    released = args.cohort != "legacy"
    if released:
        data.use_double_holdout("Clean+ABCD" if args.cohort in ("clean-abcd","design-abcd") else "Clean",
                                available_smoke=args.available_smoke, design=args.cohort.startswith("design-"))
    if args.arm in DESIGN_PROBES + SCHOOL_PROBES:
        if args.cohort != "design-clean":
            parser.error("The projection and node-mask comparisons use design-Clean")
        if args.arm in SCHOOL_PROBES:
            from school_v2_probes import make_model
        else:
            from architecture02_models import make_model
        model = make_model(args.arm).to(device)
    elif released and args.arm != "noSim":
        from formal_bn import FormalBN
        model = FormalBN(args.arm, "region" if args.cohort.startswith("design-") else "bn").to(device)
    else:
        model = V2(args.arm).to(device)
    if (args.stable and args.decoder=='linear') or (repairing and args.repair_decoder == 'linear'):
        if not isinstance(model.decoder[-1],torch.nn.Tanh):
            raise ValueError('linear repair requires the expected terminal Tanh')
        model.decoder[-1]=torch.nn.Identity()
    if args.mode=='diagnostic':
        from stability import run
        run(args,model,data,ROOT,validate,dump,digest);return
    if args.mode=='checks':
        from v2_checks import check
        check(model,data);return
    weight=0 if args.arm=='noSim' else args.weight
    cfg=dict(arm=args.arm,batch=args.batch,weight=weight,seed=args.seed,split=digest(data.split_path),
             source={p:digest(ROOT/p) for p in ['v2_train.py','v2_model.py']},epochs=2 if args.mode=='smoke' else 20)
    if args.arm in DESIGN_PROBES:
        cfg["source"]["architecture02_models.py"] = digest(ROOT/"architecture02_models.py")
    if args.arm in SCHOOL_PROBES:
        cfg["source"]["school_v2_probes.py"] = digest(ROOT/"school_v2_probes.py")
    if released:
        cfg["source"].update({p:digest(ROOT/p) for p in ("v2_release.py","formal_bn.py","anticollapse.py")})
        cfg["cohort"] = args.cohort
        cfg["available_smoke"] = args.available_smoke
    base=Path(os.environ.get('FC_V2_SMOKE_ROOT',str(ROOT/'smoke'))) if args.mode=='smoke' else ROOT/args.mode
    if args.available_smoke:
        base = base / "available-only"
    if released:
        base = base / ("design-region-v1" if args.cohort.startswith("design-") else "release-2216") / args.cohort
    if args.stable:
        from stable_guard import evaluate, halt
        rate=.00025 if args.stress else .0001
        cfg.update(decoder=args.decoder,lr_per_person=rate,stress=args.stress)
        cfg["source"].update({p:digest(ROOT/p) for p in ("stable_guard.py","repair_probe.py")})
        base=base/("stress" if args.stress else "stable")
    if args.stable or args.seed!=11:
        base=base/f"seed-{args.seed}"/args.decoder
        if args.mode=='measure':base=base/'formal-warmup'
    original=base/f'{args.arm}-b{args.batch}-w{weight:g}'
    d=isolated_directory(args,original) if repairing else original
    if args.with_repair_probe:
        d = original / 'with-repair-probe'
    if repairing and d.exists() and not (d/'lineage.json').is_file() and any(p.name!='run.lock' for p in d.iterdir()):
        raise ValueError('repair destination already contains unrelated files')
    d.mkdir(parents=True,exist_ok=True)
    lock=(d/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    opt=torch.optim.AdamW(model.parameters(),lr=.00025*args.batch,weight_decay=.01)
    keys=data.train
    if args.mode=='smoke':
        if released:
            keys=[k for k in keys if k.startswith('ABIDE-I/')][:2]+[k for k in keys if k.startswith('ABIDE-II/')][:2]
            if args.cohort in ('clean-abcd','design-abcd'):keys += [k for k in data.train if k.startswith('ABCD/')][:2]
        else:
            keys=[k for k in keys if k.startswith('ABIDE-I/')][:4]
    if args.mode=='measure':
        def nodes(key):
            row = data.rows[key]
            sizes = []
            for atlas in row["atlases"]:
                cell = row["dataset"] + "/" + atlas
                sizes.append(len(legacy.e.membership(GEOMETRY.get(cell,cell),"Yeo7_strict",False)))
            sizes.sort(reverse=True)
            return sizes[0] + (sizes[1] if len(sizes)>1 and args.arm!="sameAtlas" else sizes[0])
        keys=sorted(keys,key=nodes,reverse=True)[:args.batch]
    blocks=None
    if args.stress and args.cohort=='design-abcd' and args.mode!='measure':
        from budget_schedule import roster_blocks
        blocks=roster_blocks(keys,3717 if args.mode=='train' else 3,cfg['epochs'])
        cfg['source']['budget_schedule.py']=digest(ROOT/'budget_schedule.py')
    nsteps=math.ceil((len(blocks[0]) if blocks else len(keys))/args.batch);history=[];best=math.inf;step=0
    ck=None
    probe=None
    if args.stable and (d/'status.json').exists() and read(d/'status.json')['status'] in ('unstable','above_reference'):
        raise RuntimeError('unstable run is closed')
    if repairing or args.with_repair_probe or args.stable:
        from repair_probe import FixedTrainingProbe
        probe=FixedTrainingProbe(data)
    if repairing:
        cfg['source'].update({p:digest(ROOT/p) for p in ('repair_run.py','repair_probe.py')})
        parent,parent_sha=load_parent(args,cfg,nsteps)
        cfg['repair']=dict(name=args.repair_name,parent_sha256=parent_sha,parent_epoch=1,parent_step=nsteps,
                           parent_source=parent['config']['source'],lr_factor=args.lr_factor,decoder=args.repair_decoder)
        manifest=d/'lineage.json'
        if manifest.exists():
            if read(manifest)!=cfg:
                raise ValueError('repair name is already bound to a different configuration')
        elif any(p.name!='run.lock' for p in d.iterdir()):
            raise ValueError('refusing nonempty repair directory without its lineage record')
        else:
            dump(manifest,cfg)
        for name in ('probes','steps'):
            (d/name).mkdir(exist_ok=True)
        ck=parent
        del parent
    local_last=(d/'last.pt').is_file()
    if local_last:
        ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
        if not old_unmodified_continuation(ck['config'],cfg):
            raise ValueError('local checkpoint configuration differs from this run')
        if repairing and (ck['epoch']!=len(ck['history']) or ck['step']!=nsteps*ck['epoch'] or
                          ck['history'][-1]['updates']!=ck['step']):
            raise ValueError('local repair checkpoint history or update count differs')
        if not repairing:
            # Preserve parent lineage for old jobs resumed by a newer launcher.
            cfg=ck['config']
    if ck is not None:
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best'];step=ck['step']
        torch.set_rng_state(ck['rng'])
        if device.type=='cuda':torch.cuda.set_rng_state(ck['gpu_rng'])
        if repairing and not local_last:
            # The inherited history describes the original Tanh head. Start the
            # new best-score comparison at the actual E1 prediction function.
            if args.repair_decoder=='linear':
                best=validate(model,data,data.validation[:1] if args.mode=='smoke' else data.validation)
            ck=dict(ck,config=cfg,best=best)
            initial=d/'epoch_001.pt'
            tmp=initial.with_suffix('.tmp');torch.save(ck,tmp);tmp.replace(initial)
            atomic_link(initial,d/'best.pt');atomic_link(initial,d/'last.pt')
        del ck
    if repairing:
        # last.pt is authoritative if a previous stop fell between its link and JSON write.
        dump(d/'metrics.json',history)
    if repairing and len(history)==1:
        # Also recreate a missing initial probe/receipt after an interrupted fork.
        dump(d/'probes'/f'step_{step:06d}.json',dict(epoch=1,updates=step,stage='parent',lr=opt.param_groups[0]['lr'],
             probe=probe.measure(model)))
        dump(d/'parent_validation.json',dict(epoch=1,inherited_tanh_mse=history[0]['val_recon'],
             active_decoder=args.repair_decoder,active_decoder_validation=best))
    if args.stable and args.mode=='smoke':
        stamp=hashlib.sha256()
        for who in data.validation:
            stamp.update(who.encode())
            for (key,atlas),mask in sorted(data.masks.items()):
                if key==who:
                    stamp.update(atlas.encode());stamp.update(mask.tobytes())
        order=np.random.RandomState(args.seed+1).permutation(len(data.train))[:32]
        if args.seed==11:
            assert np.array_equal(order,np.random.RandomState(12).permutation(len(data.train))[:32])
        dump(d/'sampling.json',dict(validation_people=len(data.validation),mask_sha256=stamp.hexdigest(),
            first_two_batches_sha256=seed(list(np.array(data.train)[order]))))
    if args.mode=='train':
        # Keep every epoch; best/last are hardlinks. Reserve space for other live work.
        size=sum(p.numel()*p.element_size() for p in model.parameters())*3
        need=size*(min(9,cfg['epochs']-len(history)+1) if args.stable else cfg['epochs']-len(history)+1)+3*2**30
        if shutil.disk_usage(d).free<need:raise RuntimeError(f'checkpoint space needed: {need} bytes')
    for epoch in range(len(history)+1,min(args.through,cfg['epochs'])+1):
        start=time.monotonic();epoch_keys=blocks[epoch-1] if blocks else keys
        order=range(len(epoch_keys)) if blocks else np.random.RandomState(args.seed+epoch).permutation(len(keys))
        model.train();totals=np.zeros(3);count=0;z_sum=z_sq=None;z_n=0
        if repairing:
            step_records=[]
            last_probe=None
        for b in range(0,len(epoch_keys),args.batch):
            people=[epoch_keys[i] for i in order[b:b+args.batch]]
            batch=[]
            for who in people:
                if args.mode=='measure':
                    views=sorted(data.views(who),key=lambda v:-len(v[1]))
                    batch += [data.example(who,views[0 if args.arm=='sameAtlas' else min(i,len(views)-1)],epoch,i,args.arm) for i in (0,1)]
                else:batch.extend(data.pair(who,epoch,args.arm))
            step+=1
            warm=(801 if args.cohort=='design-abcd' else 233) if args.stable and args.mode=='measure' else (233 if args.stable and args.mode=='smoke' else nsteps)
            epochs=20 if args.stable else cfg['epochs']
            scale=step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/max(1,(epochs-1)*warm)))
            lr=(rate if args.stable else .00025)*args.batch*scale*(args.lr_factor if repairing else 1.)
            for group in opt.param_groups: group['lr']=lr
            if args.stable and args.mode=='smoke':
                expected=rate*args.batch*step/233
                actual=opt.param_groups[0]['lr']
                assert math.isclose(actual,expected,rel_tol=1e-14)
                dump(d/f'lr-{step}.json',dict(step=step,expected=expected,actual=actual))
            opt.zero_grad(set_to_none=True)
            if args.arm=='noSim':
                views,pairs,targets=zip(*batch)
                hidden=model.encode(views)
                recon=torch.stack([model.reconstruct(h,ij,t) for h,ij,t in zip(hidden,pairs,targets)]).mean()
                loss=recon
                sim=recon.new_zeros(())
                z=F.normalize(torch.stack([v[2].pool.to(h.device)@h.detach() for v,h in zip(views,hidden)]),dim=1)
            else:
                loss,recon,sim,z=model.objective(batch,weight)
            if args.mode=='smoke' and args.arm!='noSim':
                params=[model.position[0].weight,model.network.weight]
                grads=[torch.autograd.grad(term,params,retain_graph=True) for term in (recon,sim)]
                norms=[float(torch.stack([g.square().sum() for g in branch]).sum().sqrt()) for branch in grads]
                print(json.dumps(dict(epoch=epoch,step=step,recon=float(recon),sim=float(sim),grad_recon=norms[0],grad_sim=norms[1])),flush=True)
            if args.stable and not torch.isfinite(torch.stack([loss,recon,sim])).all():
                halt(d,model,opt,epoch,step,'nonfinite loss',dump)
            if args.stable and step==1:
                dump(d/'first-lr.json',dict(actual=opt.param_groups[0]['lr'],peak=rate*args.batch))
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=not args.stable)
            if args.stable and not torch.isfinite(grad_norm):
                halt(d,model,opt,epoch,step,'nonfinite gradient',dump)
            opt.step()
            if args.stable and (step%50==0 or b+args.batch>=len(epoch_keys)):
                pr=probe.measure(model)
                dump(d/f'probe-{step:06d}.json',dict(step=step,preclip_grad_norm=float(grad_norm),**pr))
                constant = pr['prediction_sd'] == 0 if args.mode == 'smoke' else pr['prediction_sd'] < .01
                if not pr['finite'] or not math.isfinite(pr['prediction_sd']) or constant:
                    halt(d,model,opt,epoch,step,'nonfinite or constant prediction',dump)
            totals+=np.array([float(loss.detach()),float(recon.detach()),float(sim.detach())])*len(people);count+=len(people)
            if repairing:
                step_records.append(dict(updates=step,lr=opt.param_groups[0]['lr'],loss=float(loss.detach()),
                    reconstruction=float(recon.detach()),similarity=float(sim.detach()),preclip_grad_norm=float(grad_norm)))
                if step==nsteps+1 or step%10==0 or count==len(keys):
                    last_probe=probe.measure(model)
                    dump(d/'probes'/f'step_{step:06d}.json',dict(epoch=epoch,updates=step,stage='after_step',
                         lr=opt.param_groups[0]['lr'],probe=last_probe))
                    dump(d/'steps'/f'epoch_{epoch:03d}.json',step_records)
            if args.mode=="train" and (b==0 or step % 25==0):
                dump(d/"progress.json", dict(epoch=epoch, updates=step, people_in_epoch=count, people_total=len(keys),
                     seconds_in_epoch=time.monotonic()-start, loss=float(loss.detach()), time=time.time(),
                     **({'lr':opt.param_groups[0]['lr']} if repairing else {})))
            z=z.cpu().double()
            if z.ndim==2:
                z=z.unsqueeze(1)
            z_n=z_n+torch.isfinite(z[:,:,0]).sum(0)[:,None]
            z=z.nan_to_num(nan=0.)

            z_sum=z.sum(0) if z_sum is None else z_sum+z.sum(0)
            z_sq=z.square().sum(0) if z_sq is None else z_sq+z.square().sum(0)

            if args.mode=='measure':
                torch.cuda.synchronize()
                peak=dict(batch=len(people),nodes=[len(it[0][1]) for it in batch])
                if probe is not None:
                    peak['probe']=probe.measure(model)
                    torch.cuda.synchronize()
                dump(d/'peak.json',dict(peak,peak_reserved=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start));return
        valkeys=data.validation[:1] if args.mode=='smoke' else data.validation
        extra=evaluate(model,data,valkeys) if args.stable else {}
        score=extra['val_recon'] if args.stable else validate(model,data,valkeys)
        if args.stable and not all(math.isfinite(v) for v in extra.values()):
            halt(d,model,opt,epoch,step,'nonfinite validation',dump)
        record=dict(epoch=epoch,updates=step,train=(totals/count).tolist(),val_recon=score,seconds=time.monotonic()-start,
                    z_std=float((z_sq/z_n.clamp_min(1)-(z_sum/z_n.clamp_min(1)).square()).clamp_min(0).sqrt()[(z_n[:,0]>1)].mean()))
        if repairing:
            record.update(validation_n=1 if args.mode=='smoke' else len(data.validation),probe=last_probe,
                          lr_first=step_records[0]['lr'],lr_last=step_records[-1]['lr'])
        if args.stable:
            record.update(extra,spike=score>.05)
        if args.stable and (args.mode != 'smoke' or len(valkeys) != 1):
            if score>.05 and history and history[-1]['val_recon']>.05:
                dump(d/'failed-validation.json',record)
                halt(d,model,opt,epoch,step,'two consecutive validation MSEs above 0.05',dump)
        history.append(record)
        best=min(best,score)
        ck=dict(config=cfg,epoch=epoch,step=step,model=model.state_dict(),optimizer=opt.state_dict(),best=best,history=history,
                rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None)
        final=d/f'epoch_{epoch:03d}.pt'
        tmp=final.with_suffix('.tmp');torch.save(ck,tmp);tmp.replace(final)
        if best==score:atomic_link(final,d/'best.pt')
        atomic_link(final,d/'last.pt');dump(d/'metrics.json',history)
        if (args.stable and args.mode=='train' and args.decoder=='linear' and args.arm=='full' and
                args.cohort=='design-clean' and args.seed==11 and epoch<=2 and score>1.2*(.0146,.0130)[epoch-1]):
            dump(d/'status.json',dict(status='above_reference',epoch=epoch,mse=score))
            raise RuntimeError('above mainline reference threshold')
        if args.stable and args.mode=='train' and epoch>3 and (epoch-1)%5 and epoch-1!=2:
            (d/f'epoch_{epoch-1:03d}.pt').unlink(missing_ok=True)
        print(json.dumps(record),flush=True)
    if len(history)==cfg['epochs']:dump(d/'done.json',dict(epoch=len(history),updates=step,config=cfg))
if __name__=='__main__':main()
