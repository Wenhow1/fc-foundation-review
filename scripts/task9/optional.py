"""Weekend last tier: supervised public-ROI head, or training-fold CC200 imputation."""
import sys,math,os,json
from pathlib import Path
import torch,numpy as np
from torch import nn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent
T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
import dev20_h1 as h
import dev20_features as f
tag,mode=sys.argv[1:3];device='cpu' if mode=='smoke' else 'cuda'
f.setup_runtime(cpu_only=mode=='smoke')
if mode!='smoke':
 torch.cuda.set_per_process_memory_fraction((int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20/torch.cuda.get_device_properties(0).total_memory)
dest=D/'jobs'/tag/mode;dest.mkdir(parents=True,exist_ok=True)
job=T/'train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1/development'
exec('def boot('+(D/'evaluate.py').read_text().split('def boot(',1)[1].split('with torch.inference_mode():',1)[0])
def checkpoint(p,model,opt,hist):
 tmp=p.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),hist=hist),tmp);tmp.replace(p)
def measure():
 if mode=='measure':
    torch.cuda.synchronize();h.write(dest/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved()));sys.exit()
def run(t):
 ats=('AAL116','CC200') if t=='asd' else ('AAL116sphere','Power264')
 _,r=h.roster(job,t,False);src,_=f.approved_rows(job,t);rows=[(a,s) for a,s in zip(r,src) if set(ats)<=set(a['atlases'])]
 y=np.array([a['y'] for a,s in rows]);fold=np.array([a['fold'] for a,s in rows]);keys=np.array([a['key'] for a,s in rows])
 if mode=='smoke':
    ix=np.concatenate([np.flatnonzero((y==c)&(fold==k))[:3] for c in (0,1) for k in range(5)]);rows=[rows[i] for i in ix];y,fold,keys=y[ix],fold[ix],keys[ix]
 out=np.zeros(len(y));ref=np.zeros(len(y));errs=[];logs=[]
 if tag=='fusion':
    banks=[torch.from_numpy(np.stack([np.load(f.feature_path(job,s,a)) for r,s in rows])) for a in ats]
    mask=torch.tensor(np.stack([np.load(job/'coverage'/(rows[0][1]['dataset']+'__'+a+'.npy')) for a in ats]),device=device)
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.ModuleList([nn.Linear(1024,32) for a in ats]);self.mix=nn.Parameter(torch.zeros(2,116));self.head=nn.Linear(116*32,2)
        def forward(self,i):
            v=torch.stack([m(x[i].to(device)) for m,x in zip(self.proj,banks)]);w=self.mix.exp()*mask;w=w/w.sum(0).clamp_min(1e-6)
            return self.head((v*w[:,None,:,None]).sum(0).flatten(1))
 else:
    w=torch.from_numpy(np.load(T.parents[1]/'ops/task31/direct.npz')['ABIDE-I/CC200|ABIDE-I/AAL116']).float().to(device);assert w.shape==(200,116)
    def pair(i):
        x,z=[torch.from_numpy(np.load(D.parent/'task7-h/features'/(h.digest(keys[i].encode())+'-'+a+'.npz'))['native']).to(device) for a in ats]
        return w@x,z
 for k in (range(1) if mode!='train' else range(5)):
    tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k);a,b=h.inner_partition(tr,y,keys)[0];chosen=2
    if tag=='fusion':
        for stage,fit,valid in [('inner',a,b),('refit',tr,[])]:
            torch.manual_seed(11);m=Head().to(device);opt=torch.optim.AdamW(m.parameters(),lr=1e-4);weights=torch.tensor(len(fit)/(2*np.bincount(y[fit])),device=device,dtype=torch.float)
            p=dest/f'{t}-{k}-{stage}-last.pt';hist=[]
            if p.exists():
                st=torch.load(p,map_location=device,weights_only=False);m.load_state_dict(st['model']);opt.load_state_dict(st['opt']);hist=st['hist']
            def predict(ids):
                with torch.no_grad():return np.concatenate([m(i).softmax(1)[:,1].cpu().numpy() for i in np.array_split(ids,math.ceil(len(ids)/16))])
            end=2 if mode=='smoke' else 12 if stage=='inner' else chosen
            for ep in range(len(hist)+1,end+1):
                if mode=='smoke' and hist:
                    st=torch.load(p,map_location=device,weights_only=False);m.load_state_dict(st['model']);opt.load_state_dict(st['opt'])
                ix=np.random.default_rng(11+ep).permutation(fit)
                for i in range(0,len(ix),16):
                    batch=ix[i:i+16];opt.zero_grad();loss=nn.functional.cross_entropy(m(batch),torch.tensor(y[batch],device=device),weight=weights);loss.backward();opt.step();measure()
                row=dict(epoch=ep,train=h.metrics(y[fit],predict(fit),.5))
                if len(valid):row['valid']=h.metrics(y[valid],predict(valid),.5)
                hist.append(row);chosen=min(hist,key=lambda z:z.get('valid',z['train'])['loss'])['epoch'];checkpoint(p,m,opt,hist)
                for label in (['best'] if ep==chosen else [])+([str(ep)] if ep%5==0 or ep==end else []):
                    q=p.with_name(p.stem+'-'+label+'.pt');q.unlink(missing_ok=True);os.link(p,q)
                if mode=='train' and stage=='inner' and ep-chosen>=3:break
            logs.append(hist)
            if stage=='inner':chosen=min(hist,key=lambda z:z['valid']['loss'])['epoch']
            else:out[te]=predict(te)
    else:
        sx=sz=sxz=sxx=0.
        for i in tr:
            x,z=pair(i);sx=sx+x;sz=sz+z;sxz=sxz+x*z;sxx=sxx+x*x
        gain=(sxz-sx*sz/len(tr))/(sxx-sx*sx/len(tr)+1);bias=(sz-gain*sx)/len(tr);measure()
        true=[];est=[]
        for i in range(len(y)):
            x,z=pair(i);true.append(z.cpu().numpy().ravel());zhat=gain*x+bias;est.append(zhat.cpu().numpy().ravel())
            if fold[i]==k:errs.append(float((z-zhat).square().mean()))
        X=np.array(true);Z=np.array(est);o={c:np.zeros(len(y)) for c in h.CS}
        for j,(a,b) in enumerate(h.inner_partition(tr,y,keys)+[(tr,te)]):
            mu=X[a].mean(0);train=X[a]-mu;scale=np.sqrt((train**2).sum(1).mean());train/=scale
            for c in (h.CS if j<3 else [max(h.CS,key=lambda c:roc_auc_score(y[tr],o[c][tr]))]):
                m=LogisticRegression(class_weight='balanced',C=c,max_iter=1000).fit(train,y[a]);p=m.predict_proba((X[b]-mu)/scale)[:,1]
                logs.append(dict(fold=k,split=j,C=c,train=h.metrics(y[a],m.predict_proba(train)[:,1],.5),valid=h.metrics(y[b],p,.5)))
                if j<3:o[c][b]=p
                else:ref[b]=p;out[b]=m.predict_proba((Z[b]-mu)/scale)[:,1]
 if mode=='train':
    if tag=='fusion':
        ctl=h.read(D.parent/'task7-h'/(t+'.private.json'));assert ctl['keys']==keys.tolist();ref=np.array(ctl['prob']['native/'+ats[1]])
    h.write(dest/(t+'.json'),dict(paired=boot(y,fold,np.repeat('all',len(y)),[out,ref]),estimated_mse=float(np.mean(errs)) if errs else None))
    h.write(dest/(t+'.private.json'),dict(keys=keys.tolist(),y=y.tolist(),fold=fold.tolist(),p=out.tolist(),reference=ref.tolist(),history=logs))
for t in (('ucla','asd') if tag=='fusion' and mode=='train' else ('asd',)):run(t)
h.write(dest/'done.json',dict(mode=mode,seed=11))
