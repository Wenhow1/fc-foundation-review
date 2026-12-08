"""Stream matched native node features, then persist only aggregate kernel inputs privately."""
from pathlib import Path
import json,os
import numpy as np
import torch
import engine as e
import experiment as study
from stable_gps import configure_encoder
from inputs import SelfPairReadout
B=e.FC/'runs/any_atlas';B.mkdir(mode=0o700,exist_ok=True)
def load_model(seed):
    p=e.FC/'runs'/('task32/S2' if seed==11 else f'task33/V4_{seed}')/'epoch_020.pt'
    marker=e.read(e.FC/'runs/task33_downstream/private'/f'V4_{seed}'/'asd/features.json')
    assert e.sha(p)==marker['sha256']
    ck=torch.load(p,map_location='cpu',weights_only=False);cfg=ck['config']
    assert ck['step']==82260 and cfg['seed']==seed and cfg['qk_norm'] and cfg['cosine'] and not cfg['shuffle_all']
    m=e.build_model(cfg);configure_encoder(m.encoder,qk_norm=True);m.load_state_dict(ck['model']);m.encoder.decoder=SelfPairReadout()
    return cfg,m.eval()
def matrix(cell,k):
    sets={12:['CAB12'],17:['Yeo17_strict'],116:['Schaefer100','TianS1'],254:['Schaefer200','TianS4'],488:e.SCALES['V4']}
    mat=torch.cat([e.membership(cell,s,False) for s in sets[k]],1);assert mat.shape[1]==k
    total=mat.sum(0);return (mat/torch.where(total>0,total,1)).T.contiguous(),total==0
def save(path,array):
    tmp=path.with_suffix('.tmp.npy');np.save(tmp,array);os.replace(tmp,path)
@torch.inference_mode()
def generate(seed,task):
    torch.set_num_threads(1)
    d=B/f's{seed}'/task;d.mkdir(parents=True,exist_ok=True)
    rows,folds=study.cohort(task);atlases=study.atlases(task);n=len(rows);v=len(atlases)
    meta=dict(atlases=atlases,keys=[r['key'] for r in rows],y=[r['y'] for r in rows],sites=[r['site'] for r in rows],folds=folds)
    if (d/'roster.json').exists():assert json.loads((d/'roster.json').read_text())==meta
    else:e.dump(d/'roster.json',meta)
    if (d/'ready.json').exists():return
    cfg,m=load_model(seed);hs={}
    at=int((d/'count').read_text()) if (d/'count').exists() else 0
    for i in range(at,n):
        for j,(a,(fc,xyz,cell)) in enumerate(study.views(rows[i],atlases).items()):
            assert a==atlases[j]
            g=e.graph(cfg,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
            h=m(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),512)
            # One native array per atlas. Avoid materializing every pooled array on disk.
            for name,values in [(a,h.numpy())]+([('raw',fc.numpy()[np.triu_indices(len(fc),1)])] if j==0 else []):
                if name not in hs:
                    hs[name]=np.lib.format.open_memmap(d/(name+'.tmp.npy'),mode='r+' if at else 'w+',dtype='float32',shape=(n,*values.shape))
                hs[name][i]=values
        if (i+1)%25==0 or i+1==n:
            for z in hs.values():z.flush()
            tmp=d/'count.tmp';tmp.write_text(str(i+1));tmp.replace(d/'count')
    hs={a:np.load(d/(a+'.tmp.npy'),mmap_mode='r') for a in atlases+['raw']}
    for method in ['raw','flat','mean',12,17,116,254,488]:
        path=d/f'gram-{method}.npy'
        if path.exists():continue
        if method in ('raw','flat'):
            x=hs['raw' if method=='raw' else atlases[0]].reshape(n,-1)
            gram=np.zeros((n,n))
            for start in range(0,x.shape[1],512):
                u=np.array(x[:,start:start+512],dtype=float);gram+=u@u.T
        else:
            # Columns are ordered by region and channel. Gram sums are invariant to chunk order.
            gram=np.zeros((n*v,n*v));emptyvec=None
            for ch in range(0,512,8):
                xx=[];ee=[]
                for j,a in enumerate(atlases):
                    z=np.array(hs[a][:,:,ch:ch+8],copy=True)
                    if method=='mean':f=z.mean(1)
                    else:
                        f=np.empty((n,method,8),dtype='float32');flags=np.empty((n,method),dtype=bool)
                        for ds in sorted(set(r['ds'] for r in rows)):
                            ids=np.array([i for i,r in enumerate(rows) if r['ds']==ds])
                            w,empty=matrix(ds+'/'+a,method)
                            f[ids]=w.numpy()@z[ids];flags[ids]=empty.numpy()
                        ee.append(flags)
                    xx.append(f.reshape(n,-1))
                u=np.asarray(np.concatenate(xx),dtype=float);gram+=u@u.T
                if ee and emptyvec is None:emptyvec=np.asarray(np.concatenate(ee),dtype=float)
            if emptyvec is not None:gram+=emptyvec@emptyvec.T
        assert np.isfinite(gram).all();save(path,gram)
    e.dump(d/'ready.json',{'n':n,'views':v})
    for a in atlases+['raw']:(d/(a+'.tmp.npy')).unlink()
if __name__=='__main__':
    import sys
    generate(int(sys.argv[1]),sys.argv[2])
