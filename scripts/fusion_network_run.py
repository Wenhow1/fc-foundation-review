import argparse,hashlib,itertools,json,os
from pathlib import Path
import numpy as np
import torch
from fcfoundation.training import atomic_checkpoint,seed_all,data_digest
from fusion_common import NODES,read,save,sha,digest,quadrant_assignment
from fusion_network import FusionNet
from fusion_spatial_masks import SpatialMasks,mild_pairs

DIRECTIONS=list(itertools.permutations(NODES,2))
CONDITIONS=('A','B','AB')


def matrix(row,n,tri):
    fc=torch.eye(n)
    ij=tuple(tri)
    vals=torch.as_tensor(np.array(row,copy=True))
    fc[ij]=vals;fc[ij[::-1]]=vals
    return fc


def schedule(keys,indices,epoch):
    q={}
    for c in ('A01','A02'):
        members=[i for i in indices if keys[i][0]==c]
        order=sorted(members,key=lambda i:hashlib.sha256('|'.join(('11','fit',*keys[i],str(epoch))).encode()).digest())
        q.update({i:j%4 for j,i in enumerate(order)})
    return q


class Data:
    def __init__(self,base,out):
        self.base=base;self.out=out
        pf=base/'fusion_linear_b678ce9';self.pf=pf
        assert read(pf/'results.json')['overall']['delta_pp']>0
        assert sha(pf/'results.json')==read(out/'execution.json')['linear_sha256']
        receipt=read(pf/'input_receipt.json')
        assert sha(pf/'split.private.json')==receipt['split_sha256']
        splits=read(pf/'split.private.json')
        self.keys=list(map(tuple,splits['keys']))
        self.fit=splits['fit'];self.tune=splits['tune'];self.all=list(range(1593))
        self.tune_q={int(k):v for k,v in splits['quadrants'].items()}
        self.x={n:np.load(pf/f'rest1_{n}.private.npy',mmap_mode='r') for n in NODES}
        self.y={n:np.load(out/f'train_rest2_{n}.private.npy',mmap_mode='r') for n in NODES}
        self.geo=SpatialMasks(pf/'geometry.npz')
        self.geo.main_gate()

    def mu(self,fit,c,n):
        idx=[i for i in fit if n!=416 or self.keys[i][0]==c]
        return self.x[n][idx].mean(0,dtype=np.float64)

    def overlap(self,c,n,k,device):
        return torch.as_tensor(self.geo.arrays[f'overlap_{c}_{n}_{k}'],device=device,dtype=torch.float32)

    def masks(self,c,n,selection,mild):
        return self.geo.mild(c,n,selection) if mild else self.geo.main(c,n,selection)

    def view(self,model,c,n,fc,visible,k):
        v=torch.zeros(n,n,dtype=torch.bool)
        ii,jj=self.geo.tri[n];v[ii,jj]=torch.from_numpy(visible);v[jj,ii]=v[ii,jj]
        return model.encode_view(fc,v,self.overlap(c,n,k,model.identity.device))


def prepare(base,out):
    pf=base/'fusion_linear_b678ce9'
    assert sha(pf/'geometry.npz')==read(pf/'gate.json')['geometry_sha256']
    receipt=read(pf/'input_receipt.json')
    for name,h in receipt['cache_hash'].items():
        assert sha(pf/name)==h
    f=read(base/'line_a_20261116/freeze.json')
    people=torch.load(base/'line_a_20261116/train_rest2.private.pt',mmap=True,weights_only=False)
    assert data_digest(people)==f['input_sha256']['paired_rest2']
    keys=[r['subject_key'] for r in people];s=read(pf/'split.private.json')
    assert digest(keys)==digest(s['keys']) and len(keys)==1593
    assert len(set(s['fit'])|set(s['tune']))==1593 and not set(s['fit'])&set(s['tune'])
    for n in NODES:
        x=np.lib.format.open_memmap(out/f'train_rest2_{n}.private.npy','w+',np.float32,(1593,n*(n-1)//2))
        ij=np.triu_indices(n,1)
        for i,r in enumerate(people):
            v,=[z['fc'] for z in r['views'] if len(z['fc'])==n];x[i]=v.numpy()[ij]
        np.testing.assert_array_equal(x[s['tune']],np.load(pf/f'rest2_{n}.private.npy',mmap_mode='r'))
        x.flush()
    save(out/'execution.json',{'protocol':'b678ce96d0574d0470c53c23afd1b98576b2f69b','linear_sha256':sha(pf/'results.json'),
        'split_sha256':receipt['split_sha256'],'geometry_sha256':sha(pf/'geometry.npz'),'rest2_sha256':data_digest(people),
        'candidate_fit':1433,'selection':160,'final_fit':1593,'evaluation':72,'coordinates_as_features':False,
        'architecture':'shared 2-layer width-32 GPS; one 4-head width-32 FF64 block-message layer; additive block identity; fixed 112-slot parameter bank (19 noncortical slots aligned); symmetric decoder',
        'source':{k:sha(Path(__file__).with_name(k)) for k in ('fusion_network.py','fusion_network_run.py','fusion_spatial_masks.py')}})


def gate(data,model,k,mild):
    # Independent per-source input building; target truth never enters this interface.
    for c in ('A01','A02'):
        i=next(i for i in data.fit if data.keys[i][0]==c)
        selection=mild_pairs(data.keys[i],'gate','fixed') if mild else 0
        for n in NODES:
            v,s=data.masks(c,n,selection,mild)
            fc=matrix(data.x[n][i],n,data.geo.tri[n]);ov=data.overlap(c,n,k,model.identity.device)
            ij=data.geo.tri[n];take=tuple(torch.from_numpy(t[s][:64]).to(model.identity.device) for t in ij)
            def forward(image):
                view=data.view(model,c,n,image,v,k)
                h,_=model.recover([view],ov)
                return view[0],model.decode(h,take)
            baseline=forward(fc)
            for val in (-.4,.8,None):
                new=fc.clone();x,y=[t[~v] for t in ij];orig=new[x,y].clone()
                replaced=orig.flip(0) if val is None else torch.full_like(orig,val)
                new[x,y]=new[y,x]=replaced
                for actual,wanted in zip(forward(new),baseline):
                    torch.testing.assert_close(actual,wanted,atol=1e-6 if model.identity.is_cuda else 0,rtol=0)
        # A-only takes no B input, AB accepts B-REST1, neither receives B-REST2.
        src,dst=116,246
        def infer(inputs,allowed):
            views=[data.view(model,c,n,inputs[n],data.masks(c,n,selection,mild)[0],k) for n in allowed]
            h,_=model.recover(views,data.overlap(c,dst,k,model.identity.device))
            return model.decode(h,tuple(torch.tensor(x[:64],device=h.device) for x in data.geo.tri[dst]))
        inputs={n:matrix(data.x[n][i],n,data.geo.tri[n]) for n in (src,dst)}
        for allowed in ((src,),(src,dst)):
            baseline=infer(inputs,allowed)
            changed=dict(inputs,target=inputs[dst].flip(0))
            if dst not in allowed:changed[dst]=inputs[dst].flip(0)
            assert torch.equal(baseline,infer(changed,allowed))


def fit(data,k,mild,final,device):
    dest=data.out/(('final_mild' if mild else 'final_main') if final else f'K{k}')
    dest.mkdir(exist_ok=True)
    seed_all(11);model=FusionNet().to(device)
    with torch.no_grad():gate(data,model,k,mild)
    fit=data.all if final else data.fit
    conditions=list(itertools.product(DIRECTIONS,CONDITIONS))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[];freeze=sha(data.out/'execution.json')
    if (dest/'last.pt').exists():
        st=torch.load(dest/'last.pt',map_location=device,weights_only=False)
        assert (st['k'],st['mild'],st['freeze'])==(k,mild,freeze)
        model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);history=st['history']
    for epoch in range(len(history)+1,11):
        order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(11+epoch)).tolist()
        q=schedule(data.keys,fit,epoch)
        losses=[]
        for step,j in enumerate(order):
            i=fit[j];key=data.keys[i];c=key[0]
            (a,b),condition=conditions[(step+(epoch-1)*len(fit))%60]
            sel=mild_pairs(key,'fit',epoch) if mild else q[i]
            views=[]
            for n in ({'A':(a,),'B':(b,),'AB':(a,b)}[condition]):
                visible,_=data.masks(c,n,sel,mild)
                fc=matrix(data.x[n][i],n,data.geo.tri[n])
                views.append(data.view(model,c,n,fc,visible,k))
            _,score=data.masks(c,b,sel,mild)
            ij=tuple(torch.as_tensor(x[score],device=device) for x in data.geo.tri[b])
            h,_=model.recover(views,data.overlap(c,b,k,device))
            pred=model.decode(h,ij)
            target=torch.as_tensor(data.y[b][i,score],device=device)
            loss=(pred-target).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(loss.item())
            if step%250==249: save(dest/'progress.json',{'epoch':epoch,'step':step+1})
        history.append({'epoch':epoch,'updates':len(fit),'train_mse':float(np.mean(losses)),'order':digest(order)})
        st={'epoch':epoch,'k':k,'mild':mild,'freeze':freeze,'model':model.state_dict(),'optimizer':opt.state_dict(),'history':history}
        if epoch in (5,10):atomic_checkpoint(dest/f'epoch_{epoch:03d}.pt',st)
        atomic_checkpoint(dest/'last.pt',st)
        save(dest/'progress.json',{'epoch':epoch,'step':len(fit)})
    return model.eval()


@torch.inference_mode()
def evaluate(data,model,k,rows,qs,mild,full):
    # rows yield cohort and only the registered REST1/2 scans for the current phase.
    fit=data.all if full else data.fit
    means={(c,n):data.mu(fit,c,n) for c in ('A01','A02') for n in NODES}
    errors=[];strata=[];coverage=[]
    for index,(key,x,y) in enumerate(rows):
        c=key[0];sel=mild_pairs(key,'validation','fixed') if mild else qs[index]
        views={};over={};score={};visible={};tri={};truth={};base={};flags={}
        for n in NODES:
            visible[n],score[n]=data.masks(c,n,sel,mild);fc=matrix(x[n],n,data.geo.tri[n])
            views[n]=data.view(model,c,n,fc,visible[n],k);over[n]=data.overlap(c,n,k,model.identity.device)
            tri[n]=tuple(torch.as_tensor(v,device=model.identity.device) for v in data.geo.tri[n])
            truth[n]=np.asarray(y[n],dtype=float);base[n]=means[c,n]
            loc=data.geo.arrays[f'row_{c}_{n}'];names=data.geo.arrays['structure']
            cereb=np.char.find(names,'CEREBELLUM')>=0;brain=names=='CIFTI_STRUCTURE_BRAIN_STEM'
            cortex=np.char.find(names,'CORTEX_')>=0
            flags[n]=[np.isin(data.geo.tri[n][0]+1,ids)|np.isin(data.geo.tri[n][1]+1,ids) for ids in
                      [np.unique(loc[t]) for t in (cortex,~(cereb|brain|cortex),cereb,brain)]]
            coverage.append((index,n,int(score[n].sum()),int((~visible[n]).sum()),int((~views[n][1]).sum().item()),n-len(np.unique(np.concatenate([v[visible[n]] for v in data.geo.tri[n]])))))
        per=[];per_strata=[]
        for a,b in DIRECTIONS:
            masks=[score[b]]+([visible[b]] if full and not mild else [])
            one=[];st=[]
            errs=[(base[b]-truth[b])**2]
            for mode in ('A','B','AB'):
                src=[views[n] for n in {'A':(a,),'B':(b,),'AB':(a,b)}[mode]]
                h,cov=model.recover(src,over[b]);pred=model.decode(h,tri[b]).cpu().numpy()
                errs.append((pred-truth[b])**2)
                if full and mode=='A':
                    no_source=(cov.cpu().numpy()==0)
                    unsup=no_source[data.geo.tri[b][0]]|no_source[data.geo.tri[b][1]]
                    # Anatomical absence irrespective of visibility is also reported below via overlaps.
                    available=(over[a].sum(0)>0).to(over[b].dtype)
                    absent=(over[b]@available==0).cpu().numpy()
                    absent_edge=absent[data.geo.tri[b][0]]|absent[data.geo.tri[b][1]]
            for mask in masks:one.append([float(e[mask].mean()) for e in errs])
            if full:
                for flag in [*flags[b],unsup,absent_edge]:
                    mask=score[b]&flag;st.append([float(mask.sum()),*[float(e[mask].sum()) for e in errs]])
            per.append(one);per_strata.append(st)
        errors.append(per);strata.append(per_strata)
    return np.array(errors),np.array(strata),np.array(coverage)


def run(base,out,mode,k,device):
    if mode=='prepare':return prepare(base,out)
    seed_all(11);data=Data(base,out)
    if mode=='candidate':
        model=fit(data,k,False,False,device)
        rows=((data.keys[i],{n:data.x[n][i] for n in NODES},{n:data.y[n][i] for n in NODES}) for i in data.tune)
        z,_,_=evaluate(data,model,k,rows,[data.tune_q[i] for i in data.tune],False,False)
        m=z.mean(axis=(0,1))[0];E=100*(1-m/m[0])
        save(out/f'K{k}/selection.json',{'A':E[1],'AB':E[3],'criterion':float((E[1]+E[3])/2)})
    elif mode=='lock':
        scores={k:read(out/f'K{k}/selection.json')['criterion'] for k in (48,80,112)}
        selected=min(k for k,v in scores.items() if max(scores.values())-v<=.10)
        save(out/'K_lock.json',{'scores':scores,'selected':selected,'epoch':10,'tolerance_pp':.10})
    elif mode in ('main','mild'):
        k=read(out/'K_lock.json')['selected'];fit(data,k,mode=='mild',True,device)
    else:
        k=read(out/'K_lock.json')['selected']
        for arm in ('main','mild'):assert (out/f'final_{arm}/epoch_010.pt').exists()
        cache=torch.load(base/'stage4_ofat_20261111/fc.private.pt',mmap=True,weights_only=False)
        val,second=cache['validation'],cache['second']
        prior=read(base/'line_a_20261116/freeze.json')['input_sha256']
        assert data_digest(val)==prior['validation_rest1'] and data_digest(second)==prior['validation_rest2']
        keys=[tuple(r['subject_key']) for r in val];assert len(set(keys))==72 and not set(keys)&set(data.keys)
        assert keys==[tuple(r['subject_key']) for r in second]
        q=quadrant_assignment(keys,range(72))
        for arm in ('main','mild'):
            ck=torch.load(out/f'final_{arm}/epoch_010.pt',map_location=device,weights_only=False)
            model=FusionNet().to(device);model.load_state_dict(ck['model']);model.eval()
            tri=lambda row:{len(v['fc']):v['fc'].numpy()[data.geo.tri[len(v['fc'])]] for v in row['views']}
            rows=((key,tri(a),tri(b)) for key,a,b in zip(keys,val,second))
            z,st,coverage=evaluate(data,model,k,rows,[q[str(i)] for i in range(72)],arm=='mild',True)
            np.savez(out/f'{arm}_eval.private.npz',errors=z,strata=st,coverage=coverage)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('mode',choices=('prepare','candidate','lock','main','mild','eval'))
    p.add_argument('--k',type=int,choices=(48,80,112));p.add_argument('--device',default='cpu')
    args=p.parse_args();run(args.base,args.out,args.mode,args.k,args.device)
