from runner import *
from updates import learning_rate
from torch import nn
parent=run
run=e.FC/'runs/task31c'
class SplitBranch(nn.Module):
    def __init__(self,wide,gated):
        super().__init__()
        n=wide.in_features-409
        with torch.random.fork_rng(devices=[]):
            self.base=nn.Linear(n,wide.out_features)
            self.other=nn.Linear(409,wide.out_features,bias=False) if gated else None
        with torch.no_grad():
            self.base.weight.copy_(wide.weight[:,:n]);self.base.bias.copy_(wide.bias)
            if gated:self.other.weight.copy_(wide.weight[:,n:])
        if gated:self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        n=self.base.in_features
        base=self.base(x[:,:n])
        return base if self.other is None else base+self.alpha*self.other(x[:,n:])

def build(cfg,arm):
    m=fusion_model(cfg)
    if arm!='F1c':
        branch=m.encoder.input
        branch.statistics=SplitBranch(branch.statistics,arm!='F0c')
    return m
def gate_value(m):
    alpha=getattr(m.encoder.input.statistics,'alpha',None)
    return float(alpha.detach()) if alpha is not None else None
def formal(arm):
    source_arm={'F0c':'F0','F1c':'F1','F1Gc':'F1','F1GRc':'F1R'}[arm]
    assert e.read(parent/'pca.json')['pca_gain_pp']>0
    e.configure()
    import os
    if os.environ.get('MOVE_CAP'):torch.cuda.set_per_process_memory_fraction(int(os.environ['MOVE_CAP'])/torch.cuda.get_device_properties(0).total_memory)
    train,val,cache,tables=e.data();seen=set();cfg=config('C0');model=build(cfg,arm).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
    mu=mean_file(train);dt=donors(train);dv=donors(val);d=run/arm;d.mkdir(exist_ok=True,parents=True)
    history=[];best=None;binding=[e.sha(op/'direct.npz'),arm,'cosine10-gate-v1']
    if (d/'last.pt').exists():
        ck=torch.load(d/'last.pt',weights_only=False,map_location='cpu');assert ck['binding']==binding
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);history=ck['history'];best=ck['best']
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        seal(d,len(history),history[-1]['best_now'])
    for ep in range(len(history)+1,11):
        start=time.monotonic();model.train()
        for pos,i in enumerate(torch.randperm(len(train),generator=torch.Generator().manual_seed(11+ep)).tolist(),1):
            r=train[i];own=views(r,seen);src=views(train[dt[i]],seen) if source_arm=='F1R' else own;q=quadrant(r['dataset'],r['id'],ep)
            t=(ep-1)*len(train)+pos;opt.param_groups[0]['lr']=learning_rate(t,cfg['lr'],1668,10*len(train),True);opt.zero_grad(set_to_none=True)
            for c,(x,_) in own.items():
                g,ix=make(c,own,src,q,source_arm);assert ix.shape[1]
                pred=model(g.cuda(),ix.cuda());loss=(pred-torch.from_numpy(x[tuple(ix)]).cuda()).square().mean()
                assert torch.isfinite(loss);(loss/len(own)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if pos%100==0:e.dump(d/'pace.json',dict(step=t,seconds=(time.monotonic()-start)*len(train)/pos))
        model.eval();hcp=[];internal=[]
        def scans(r):
            return {'HCP-Aging/'+e.SIZES[len(v['fc'])]:(v['fc'].numpy(),tables[r['subject_key'][0],len(v['fc'])]['true'].numpy()) for v in r['views']}
        perm=np.random.default_rng(11).permutation(72);other=dict(zip(perm,np.roll(perm,1)))
        with torch.no_grad():
            for i,(r,s) in enumerate(zip(cache['validation'],cache['second'])):
                own=scans(r);target=scans(s);src=scans(cache['validation'][other[i]]) if source_arm=='F1R' else own
                q=quadrant(*r['subject_key'],'fixed');line=[]
                for c in sorted(own):
                    g,ix=make(c,own,src,q,source_arm);y=model(g.cuda(),ix.cuda()).cpu().double().numpy();base=mu[c][tuple(ix)]
                    vals=[x[c][0][tuple(ix)] for x in (own,target)];ok=np.isfinite(base)&np.isfinite(vals).all(0);assert ok.any()
                    line.append([[((y[ok]-z[ok])**2).mean(),((base[ok]-z[ok])**2).mean()] for z in vals])
                hcp.append(line)
            for i,r in enumerate(val):
                own=views(r,seen);src=views(val[dv[i]],seen) if source_arm=='F1R' else own
                for c,(x,_) in own.items():
                    g,ix=make(c,own,src,quadrant(r['dataset'],r['id'],'fixed'),source_arm)
                    y=model(g.cuda(),ix.cuda()).cpu().double().numpy();z=x[tuple(ix)];base=mu[c][tuple(ix)];ok=np.isfinite(base);assert ok.any()
                    internal.append((i,c,len(own),float(((y[ok]-z[ok])**2).mean()),float(((base[ok]-z[ok])**2).mean())))
        h=np.array(hcp);assert h.shape==(72,5,2,2)
        np.save(d/f'h{ep}.private.npy',h);e.dump(d/f'i{ep}.private.json',internal)
        mse=float(np.mean([np.mean([z[3] for z in internal if z[0]==i]) for i in range(217)]))
        better=best is None or mse<best
        if better:best=mse
        v=h.mean((0,1));history.append(dict(epoch=ep,REST=(100*(1-v[:,0]/v[:,1])).tolist(),best_now=better,gate=gate_value(model),seconds=time.monotonic()-start))
        e.w.save_state(d/'last.pt',model,opt,cfg,t,history,{},best,binding);seal(d,ep,better);e.dump(d/'epochs.json',history)

    e.dump(d/'complete.json',dict(epochs=10))
if __name__=='__main__':formal(sys.argv[1])
