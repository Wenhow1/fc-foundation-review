"""One serial CPU baseline job, private validation errors stay on server."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from v2_pretrain_preflight import ensure,root,read,sha,atomic_json
P=Path('private')
def masks():
    r=read(Path('cpu_receipt.json'));p=P/'validation_masks.bin';i=P/'validation_masks_index.json'
    assert sha(p)==r['mask_archive_sha256'] and sha(i)==r['mask_index_sha256']
    b=np.memmap(p,'u1',mode='r')
    return {(ds,s,a):np.unpackbits(b[o:o+l],bitorder='little',count=n*n).reshape(n,n).astype(bool) for ds,s,a,n,o,l in read(i)}
def vector(r,a):
    with np.load(root/r['cache']) as f:
        x=f['fc_'+a];return x[np.triu_indices(len(x),1)]
def run():
    rows=ensure();ms=masks();cells=defaultdict(lambda:defaultdict(list))
    for r in rows:
        assert sha(root/r['cache'])==r['sha256']
        for a in r['atlases']:cells[r['dataset'],a][r['split']].append(r)
    ref={};out={}
    for (ds,a),part in sorted(cells.items()):
        train,val=part['train'],part['validation'];x=np.stack([vector(r,a) for r in train]).astype('float64')
        mu=x.mean(0);basis=None
        if len(x)>=128:
            x-=mu;g=x@x.T;ev,u=eigh(g,subset_by_index=[len(x)-64,len(x)-1])
            if ev[0]>np.finfo(float).eps*len(x)*ev[-1]:
                basis=(x.T@u)/np.sqrt(ev);np.testing.assert_allclose(basis.T@basis,np.eye(64),atol=1e-7)
        del x
        cell=[]
        for r in val:
            m=ms[ds,r['id'],a];hide=m[np.triu_indices(len(m),1)]
            v=vector(r,a).astype(float);den=float(np.mean((v[hide]-mu[hide])**2));pp=None
            if basis is not None:
                des=basis[~hide];coef=np.linalg.solve(des.T@des,des.T@(v[~hide]-mu[~hide]));pp=float(np.mean((mu[hide]+basis[hide]@coef-v[hide])**2))
            ref['|'.join([ds,r['id'],a])]=[den,pp];cell.append((den,pp))
        den=np.mean([v[0] for v in cell]);out[ds+'/'+a]=dict(train=len(train),validation=len(val),mean_MSE=float(den),PCA_E=None if basis is None or den<=0 else 100*(1-float(np.mean([v[1] for v in cell]))/den))
    assert len(ref)==661 and len(out)==25
    atomic_json(P/'v2_baselines.private.json',ref);atomic_json(Path('baselines.json'),out)
if __name__=='__main__':run()
