"""Train independent M5 atlas encodings; only the training objective couples graphs."""
import copy,sys,os,json,time,hashlib,random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import engine as e
from model23 import Model,prepare
from configs import config
from updates import learning_rate
from train import seal
ROOT=e.FC/'runs/task38'
def groups(rows,manifest):
    g=defaultdict(list)
    for r in rows:
        key=r['dataset']+'/'+r['id']
        if len(r['atlases'])>=2 and (r['dataset'].startswith('HCP-') or key in manifest):
            g[r['dataset']].append(r)
    return g
def batches(g,ep):
    rng=np.random.default_rng(11+ep);out=[]
    for ds,rows in sorted(g.items()):
        ids=rng.permutation(len(rows))
        for i in range(0,len(ids)-3,4):
            out.append([(rows[j],rng.choice(rows[j]['atlases'],2,replace=False).tolist()) for j in ids[i:i+4]])
    rng.shuffle(out);return out
ORIGINAL_TRAINER = "fac96ad73d793ce74c67c16aebe1cc185ef3f9f6dfa8dfabb26d644ae7c90491"

def schedule_digest(schedule):
    records = [[(r['dataset'], r['id'], chosen) for r, chosen in batch] for batch in schedule]
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()

def mlp():return nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,256))
class Net(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm;self.model=Model(config('C0'),'M5');self.project=mlp()
        if arm=='X2':self.protos=nn.Parameter(torch.randn(16,256))
        if arm=='X3':
            self.target=copy.deepcopy(self.model).requires_grad_(False);self.tp=copy.deepcopy(self.project).requires_grad_(False);self.predictor=mlp()
    def encode(self,model,g,m):
        b=model.encoder.input;h=torch.cat((b.statistics(g.x[:,:-3]),b.position(g.x[:,-3:])),1)
        batch=g.edge_index.new_zeros(len(h))
        for l,n in zip(model.encoder.layers,model.encoder.norms):h=n(l(h,g.edge_index,batch,edge_attr=g.edge_attr))
        mass=m.sum(0);return h,((m.T@h)[mass>0]/mass[mass>0,None]).mean(0)
    def one(self,g,m,ij,y):
        h,v=self.encode(self.model,g,m);u,w=h[ij[0]],h[ij[1]];pred=self.model.encoder.decoder(torch.cat((u+w,(u-w).abs(),u*w),1)).flatten()
        return F.mse_loss(pred,y),self.project(v)
    def loss(self,items,wrong):
        zs=[];rs=[];ts=[]
        for g,m,ij,y in items:
            rec,z=checkpoint(self.one,g,m,ij,y,use_reentrant=False);rs.append(rec);zs.append(z)
            if self.arm=='X3':
                with torch.no_grad():ts.append(self.tp(self.encode(self.target,g,m)[1]))
        raw=torch.stack(zs);z=F.normalize(raw);similar=z@z.T
        mates=torch.tensor([3,6,5,0,7,2,1,4] if wrong else [1,0,3,2,5,4,7,6],device=z.device)
        eye=torch.eye(8,dtype=torch.bool,device=z.device);diff=(torch.arange(8,device=z.device)[:,None]//2!=torch.arange(8,device=z.device)[None,:]//2)
        aux=raw.new_zeros(())
        if self.arm=='X1':aux=F.cross_entropy((similar/.1).masked_fill(eye,-torch.inf),mates)
        if self.arm=='X2':
            logp=F.log_softmax(z@F.normalize(self.protos).T/.1,1);p=logp.exp();mean=p.mean(0)
            aux=(p*(logp-logp[mates])).sum(1).mean()-(p*logp).sum(1).mean()+(mean*(mean.clamp_min(1e-12)*16).log()).sum()
        diag={}
        if self.arm=='X3':
            target=F.normalize(torch.stack(ts));pred=F.normalize(self.predictor(raw));aux=2-2*(pred*target[mates]).sum(1).mean()
            diag=dict(online_target_same=float((z.detach()*target).sum(1).mean()),online_target_cross=float((pred.detach()*target[mates]).sum(1).mean()))
        with torch.no_grad():
            sim=similar[diff];diag.update(var=raw.var(0,unbiased=False).tolist(),cos_q=torch.quantile(sim,torch.tensor([0.,.25,.5,.75,1.],device=z.device)).tolist(),uniformity=float((-4*(1-sim)).exp().mean().log()))
        return torch.stack(rs).mean(),aux,diag
    @torch.no_grad()
    def ema(self):
        if self.arm=='X3':
            for online,target in [(self.model,self.target),(self.project,self.tp)]:
                for p,t in zip(online.parameters(),target.parameters()):t.lerp_(p,.004)
                for p,t in zip(online.buffers(),target.buffers()):t.copy_(p)
def run(name,mode):
    arm=name[:2];device='cpu' if mode=='cpu' else 'cuda';torch.set_num_threads(1)
    if device=='cuda':
        e.configure();torch.cuda.set_per_process_memory_fraction((int(os.environ['CAP_MIB'])-640)*2**20/torch.cuda.get_device_properties(0).total_memory)
    tr,val,cache,tables=e.data();bank=e.FC/'runs/task37/private'
    if not bank.exists():bank=e.FC/'data/task37_fusion/private'
    src=bank/'scans.json';assert e.sha(src)=='b6f4db062294dfd6545c4e0e006305248527eb49dc1cbdeaeefa569b9f653ffa'
    manifest=e.read(src)['people'];g=groups(tr,manifest);n=len(batches(g,1));assert n*10>1668
    d=ROOT/name;d.mkdir(exist_ok=True,parents=True);cfg=e.specification('V1',11);cfg.update(config('C0'));cfg.update(statistics_width=192,coordinate_width=64)
    net=Net(arm).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.01)
    hist=[];seen=set();best=None;flags={};last=d/'last.pt';logs=[]
    lam=0 if arm=='X0' else (1 if mode=='cpu' else e.read(ROOT/arm/'cpu.json')['lambda'])
    bind=[e.sha(Path(__file__)),e.binding(),lam,name]
    receipt=d/'resume_epoch2.json'
    if mode=='train' and receipt.exists() and not last.exists():
        raise FileNotFoundError('Required recovery checkpoint is missing')
    if mode=='train' and last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['binding'] in (bind,[ORIGINAL_TRAINER,*bind[1:]])
        assert ck['config']==cfg and ck['step']==n*len(ck['history'])
        if receipt.exists() and len(ck['history'])<=2:
            assert ck['step']==1496 and e.sha(last)==e.read(receipt)['checkpoint_sha256']
        np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);hist=ck['history'];best=ck['best'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    for ep in range(len(hist)+1,11):
        batches_ep=batches(g,ep);start=time.monotonic()
        if ep==3 and mode=='train' and receipt.exists():
            actual=schedule_digest(batches_ep)
            assert actual==e.read(receipt)['epoch3_schedule_sha256']
            e.dump(d/'resume_verified.json',dict(checkpoint_step=ck['step'],epoch=ep,batches=len(batches_ep),schedule_sha256=actual))
        if mode=='measure':
            # Include 4 HCP people and the two largest atlas sizes, all eight graphs.
            rows=next(v for k,v in g.items() if k.startswith('HCP'));batches_ep=[[(r,['Schaefer416','Glasser379']) for r in rows[:4]]]*3
        for pos,batch in enumerate(batches_ep,1):
            t=(ep-1)*n+pos;opt.param_groups[0]['lr']=learning_rate(t,.0005,1668,n*10,True);items=[]
            for r,chosen in batch:
                rec=manifest.get(r['dataset']+'/'+r['id'],{});extra={}
                if 'file' in rec:
                    p=bank/rec['file'];assert e.sha(p)==rec['sha256']
                    with np.load(p) as z:extra={a:torch.from_numpy(z[a]) for a in z.files}
                row={a:(extra.get(a,x),xyz) for a,x,xyz in e.w.views(r,e.DATA,seen) if a in chosen}
                for a in chosen:
                    x,xyz=row[a];c=r['dataset']+'/'+a;mk=e.w.mask(r,a,x,ep);ij=mk.triu(1).nonzero().T
                    graph=prepare(x,mk,xyz,[e.membership(c,s,False) for s in e.B],'M5').fine.to(device)
                    m=torch.cat([e.membership(c,s,False) for s in ('Schaefer100','TianS1')],1).to(device)
                    items.append((graph,m,ij.to(device),x[tuple(ij)].to(device)))
            opt.zero_grad(set_to_none=True);r,a,diag=net.loss(items,name.endswith('R'));loss=r+lam*a
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();net.ema()
            if mode=='cpu':
                logs.append(dict(step=t,reconstruction=float(r.detach()),alignment=float(a.detach()),**diag))
                if pos%10==0:e.dump(d/'cpu_progress.json',dict(step=pos))
                if pos==200:
                    scale=0 if arm=='X0' else .15*np.median([v['reconstruction'] for v in logs])/np.median([v['alignment'] for v in logs])
                    assert np.isfinite(scale) and (arm=='X0' or scale>0)
                    e.dump(d/'cpu.json',dict(**{'lambda':float(scale)},steps=logs,eligible={ds:len(v) for ds,v in g.items()},steps_per_epoch=n));return
            elif mode=='measure' and pos==3:
                from gps_capacity_run import process_mib
                peak=max(torch.cuda.max_memory_reserved()/2**20+640,process_mib());e.dump(d/'measure.json',dict(peak_MiB=peak,reserve_mib=int(np.ceil(peak/128)*128+128)));return
            if pos%25==0:e.dump(d/'pace.json',dict(step=t,seconds=(time.monotonic()-start)*n/pos))
        net.eval();h,v=e.evaluate(net.model,cfg,ep,d/f'e{ep:02}',cache,tables,val,seen,True);net.train()
        better=bool(best is None or v['all']['MSE']<best)
        if better:best=v['all']['MSE']
        hist.append(dict(epoch=ep,hcp=h,v21=v,best_now=better,seconds=time.monotonic()-start))
        e.w.save_state(last,net,opt,cfg,t,hist,flags,best,bind);seal(d,ep,better,True);e.dump(d/'epochs.json',dict(history=hist))
    e.dump(d/'done.json',dict(epoch=10))
if __name__=='__main__':run(*sys.argv[1:])
