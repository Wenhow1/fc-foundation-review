"""Train a single shared adapter per arm, then enumerate all nonempty source subsets."""
import hashlib,itertools,json,os,sys,time,fcntl
from pathlib import Path
import numpy as np
import torch
from torch import nn
import engine as e
from runner import views,spatial,mapping,graph,quadrant
from stable_gps import configure_encoder

ROOT=e.FC/'runs/hcp_five_fusion'
CELLS=sorted('HCP-Aging/'+s for s in e.SIZES.values())
MATS={t:[e.membership(t,s,False).numpy() for s in e.SCALES['V4']] for t in CELLS}
MEM={t:np.concatenate(v,1).astype(float) for t,v in MATS.items()}
def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
def parts(scan,t,q):
    fc=scan[t][0];vis,_=spatial(t,q);ok=vis&np.isfinite(fc)
    return np.where(ok,fc,0.)@MEM[t],ok@MEM[t]
def mapped(pre,target,source):
    n,d=pre[source]
    if source==target:return n,d
    o=mapping(target+'|'+source);return o@n,o@d
def extra(pairs,equal=False):
    n=sum(z[0] for z in pairs);d=sum(z[1] for z in pairs)
    mean=n/np.where(d>0,d,1)
    if equal:
        means=sum(v/np.where(w>0,w,1) for v,w in pairs);cnt=sum((w>0).astype(int) for _,w in pairs)
        mean=means/np.maximum(cnt,1)
    return np.column_stack((mean,d,d==0,np.zeros(len(d)))).astype('float32')
class Branch(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;self.extra=nn.Linear(1465,384,bias=False);self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,x):return self.base(x[:,:1478])+self.alpha*self.extra(x[:,1478:])
def run(smoke):
    os.umask(0o077);torch.set_num_threads(1);torch.manual_seed(11)
    fold=ROOT/('smoke' if smoke else 'formal');fold.mkdir(exist_ok=True,parents=True)
    lock=(fold/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seen=set();idx=e.DATA/'index.private.json';assert e.sha(idx)=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
    tr=[r for r in e.read(idx) if r['dataset']=='HCP-Aging' and r['split']=='train'];assert len(tr)==551
    cache=e.w.dev_data();first=cache['validation'];second=cache['second']
    assert len(first)==len(second)==72 and not ({r['id'] for r in tr}&{str(r['subject_key'][1]) for r in first})
    for k,h in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:assert e.w.data_digest(cache[k])==e.w.CONTEXT[h]
    tables=e.w.coordinates(e.w.T10)
    def unpack(r):
        return {'HCP-Aging/'+e.SIZES[len(v['fc'])]:(v['fc'].numpy(),tables[r['subject_key'][0],len(v['fc'])]['true'].numpy()) for v in r['views']}
    cp=e.FC/'runs/task32/S2/epoch_020.pt';assert e.sha(cp)=='bef9ad82aa67ae7cdee8003bd1f0f207d35450237fb49abeadda3a4ed1918f32'
    ck=torch.load(cp,map_location='cpu',weights_only=False);m=e.build_model(ck['config']);configure_encoder(m.encoder,qk_norm=True);m.load_state_dict(ck['model']);del ck
    m.requires_grad_(False).eval();b=Branch(m.encoder.input.statistics);m.encoder.input.statistics=b
    params=[b.alpha,b.extra.weight];initial=[p.detach().clone() for p in params]
    def restore(z):
        with torch.no_grad():
            for p,v in zip(params,z):p.copy_(v)
    def pred(scan,t,q,x):
        fc,xyz=scan[t];vis,sc=spatial(t,q);ij=np.where(np.triu(sc&np.isfinite(fc),1));assert len(ij[0])
        g=graph(fc,xyz,vis,MATS[t],x);return m(g,torch.tensor(np.stack(ij))),ij
    epochs=2 if smoke else 4
    if smoke:tr=tr[:1];first=first[:2];second=second[:2]
    tic=time.monotonic()
    for arm in ('multi','single'):
        path=fold/(arm+'.pt');restore(initial);opt=torch.optim.AdamW(params,lr=.00025,weight_decay=.01)
        start=0
        if path.exists():
            state=torch.load(path,weights_only=False);restore(state['params']);opt.load_state_dict(state['opt']);start=state['epoch'];assert opt.state
        for ep in range(start,epochs):
            begin=time.monotonic()
            for j,i in enumerate(np.random.default_rng(11+ep).permutation(len(tr)),1):
                i=int(i);scan=views(tr[i],seen);assert set(scan)==set(CELLS)
                q=(quadrant('HCP-Aging',tr[i]['id'],'cycle')+ep)%4
                pre={t:parts(scan,t,q) for t in CELLS};opt.zero_grad()
                for h,t in enumerate(CELLS):
                    rng=np.random.default_rng([11,i,h,ep]);k=(i+h+ep)%4+1
                    others=[z for z in CELLS if z!=t]
                    src=rng.choice(others,k,replace=False) if arm=='multi' else [t]
                    y,ij=pred(scan,t,q,extra([mapped(pre,t,z) for z in src]))
                    loss=(y-torch.from_numpy(scan[t][0][ij])).square().mean();assert torch.isfinite(loss);(loss/5).backward()
                opt.step()
                if j in (1,3) or j%10==0:write(fold/'status.json',dict(stage='training',arm=arm,epoch=ep+1,person=j,total=len(tr),seconds_per_person=(time.monotonic()-begin)/j))
            with torch.no_grad():
                scan=unpack(first[0]);t=CELLS[0];z=t if arm=='single' else CELLS[1]
                predval,ij=pred(scan,t,0,extra([mapped({z:parts(scan,z,0)},t,z)]));v=float((predval-torch.from_numpy(scan[t][0][ij])).square().mean());assert np.isfinite(v)
            state=dict(epoch=ep+1,params=[p.detach() for p in params],opt=opt.state_dict(),validation_mse=v)
            tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
            best=fold/(arm+'_best.pt')
            if not best.exists() or v<torch.load(best,weights_only=False)['validation_mse']:
                torch.save(state,tmp);tmp.replace(best)
            if smoke and ep==0:return
    mu={};counts={}
    for r in tr:
        for t,(fc,_) in views(r,seen).items():
            ok=np.isfinite(fc);mu.setdefault(t,np.zeros_like(fc,dtype=float));counts.setdefault(t,np.zeros_like(fc,dtype=int));mu[t]+=np.where(ok,fc,0);counts[t]+=ok
    for t in mu:mu[t]/=np.where(counts[t],counts[t],np.nan)
    perm=np.random.default_rng(11).permutation(len(first));donors=dict(zip(perm,np.roll(perm,1)))
    weights={arm:torch.load(fold/(arm+'.pt'),weights_only=False)['params'] for arm in ('single','multi')}
    records=[]
    with torch.inference_mode():
        for i,(r,s) in enumerate(zip(first,second)):
            path=fold/f'val_{i:02}.private.json'
            if path.exists():records.append(json.loads(path.read_text()));continue
            begin=time.monotonic();assert r['subject_key']==s['subject_key']
            own=unpack(r);dst=unpack(s);wrong=unpack(first[donors[i]]);q=quadrant(*r['subject_key'],'fixed')
            pre=[{z:parts(scan,z,q) for z in CELLS} for scan in (own,wrong)]
            rec={}
            for t in CELLS:
                others=[z for z in CELLS if z!=t]
                def error(x):
                    y,ij=pred(own,t,q,x);p=y.numpy().astype(float);v=np.stack([own[t][0][ij],dst[t][0][ij]])
                    keep=np.isfinite(v).all(0)&np.isfinite(mu[t][ij]);assert keep.any()
                    return ((v[:,keep]-p[keep])**2).mean(1).tolist(),((v[:,keep]-mu[t][ij][keep])**2).mean(1).tolist()
                a=extra([pre[0][t]]);restore(weights['single']);sa,den=error(a);b.alpha.zero_();orig,_=error(a)
                rec[t]=dict(den=den,single=sa,original=orig);restore(weights['multi'])
                for label,bank in zip(('self','wrong'),pre):
                    pairs={z:mapped(bank,t,z) for z in others}
                    for k in range(1,5):
                        for subset in itertools.combinations(others,k):
                            key='+'.join(z.split('/')[1] for z in subset);lst=[pairs[z] for z in subset]
                            rec[t][label+':'+key]=error(extra(lst))[0]
                            if label=='self':
                                rec[t]['equal:'+key]=rec[t][label+':'+key] if k==1 else error(extra(lst,True))[0]
            write(path,rec);records.append(rec);write(fold/'status.json',dict(stage='evaluation',people=i+1,total=len(first),seconds_per_person=time.monotonic()-begin))
    def arr(t,k):return np.array([r[t][k] for r in records])
    den=np.mean([arr(t,'den') for t in CELLS],axis=0)
    def score(v,d):return (100*(1-v.mean(0)/d.mean(0))).tolist()
    curves={};named={}
    for t in CELLS:named[t]={k:score(arr(t,k),arr(t,'den')) for k in records[0][t] if k!='den'}
    for label in ('self','wrong','equal'):
        for k in range(1,5):
            curves[f'{label}{k}']=np.mean([np.mean([arr(t,key) for key in records[0][t] if key.startswith(label+':') and key.count('+')==k-1],axis=0) for t in CELLS],axis=0)
    for key in ('original','single'):curves[key]=np.mean([arr(t,key) for t in CELLS],axis=0)
    ix=np.random.default_rng(11).integers(len(records),size=(10000,len(records)));paired={}
    for ref in ('self1','wrong4','single'):
        delta=curves[ref]-curves['self4']
        draws=100*delta[ix].mean(1)/den[ix].mean(1)
        paired[ref]=dict(pp=(100*delta.mean(0)/den.mean(0)).tolist(),CI95=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    write(fold/'result.json',dict(train=len(tr),validation=len(records),order=['REST1','REST2'],scores={k:score(v,den) for k,v in curves.items()},by_target_subset=named,paired=paired,suggest_confirm=all(v['CI95'][1][0]>0 for v in paired.values())))
    write(fold/'status.json',dict(stage='complete',seconds=time.monotonic()-tic))

if __name__=='__main__':run(sys.argv[1]=='smoke')
