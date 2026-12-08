"""No diagnosis or clinical roster is loaded. Only known FC sources and atlas metadata."""
import csv,hashlib,json,re,sys
from pathlib import Path
import numpy as np
B=Path('/data2/project-user/neurostorm_2d/fc_foundation');D=B/'sealed1125'
cache=B/'coordinate_v2_task17/revision-6ibr87eg'
ds=sys.argv[1];assert ds in ('COBRE','SZ_UCLA','ADHD-200')
I=[v for v in json.loads((cache/'index.private.json').read_text()) if v['dataset']==ds and 'AAL116sphere' in v['atlases']]
II=sorted(Path('/data/data_repo/FC_dataset/ABIDE2/processed/fmri/processed_corr_mat').glob('AAL_sub-*.npy'))
assert len(I)==len({v['id'] for v in I})=={"COBRE":135,"SZ_UCLA":171,"ADHD-200":321}[ds] and len(II)==len({p.stem for p in II})==210
def groupmean(arrays):
    total=np.zeros((116,116));count=np.zeros((116,116),int)
    for a in arrays:
        assert a.shape==(116,116) and np.allclose(a,a.T,atol=1e-5,equal_nan=True)
        valid=np.isfinite(a);assert np.abs(a[valid]).max()<=1.00001
        total+=np.where(valid,a,0);count+=valid
    assert count.min()>0
    return total/count,int(count.min())
def source():
    for r in I:
        p=cache/r['cache'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with np.load(p) as z:
            f=z['fc_AAL116sphere'].astype(float);valid=z['valid_AAL116sphere'];f[~valid,:]=np.nan;f[:,~valid]=np.nan
            yield f
a,ca=groupmean(source());b,cb=groupmean(np.load(p,allow_pickle=False) for p in II)
idx=np.triu_indices(116,1);corr=float(np.corrcoef(a[idx],b[idx])[0,1]);sim=np.empty((116,116))
for i,j in np.ndindex(sim.shape):
    keep=np.ones(116,bool);keep[[i,j]]=False
    sim[i,j]=np.corrcoef(b[i,keep],a[j,keep])[0,1]
assert np.isfinite(sim).all()
correct=(sim.argmax(1)==np.arange(116))&((sim==sim.max(1,keepdims=True)).sum(1)==1)
labels=[r['label'] for r in csv.DictReader((D/'code/ABIDE_AAL116.tsv').open(),delimiter='\t')]
left=np.array([i for i,s in enumerate(labels) if s.endswith('_L') and s[:-2]+'_R' in labels])
right=np.array([labels.index(labels[i][:-2]+'_R') for i in left])
h=b[left,right].mean();others=np.ones(len(idx[0]),bool);others&=~np.isin(idx[0]*116+idx[1],np.minimum(left,right)*116+np.maximum(left,right));other=b[idx][others].mean()
rng=np.random.default_rng(11);perm=np.array([b[left,rng.permutation(right)].mean() for _ in range(10000)])
out=dict(dataset=ds,reference_homologous_mean=float(a[left,right].mean()),reference_other_mean=float(a[idx][others].mean()),reference_n=len(I),target_n=len(II),reference_min_edge_n=ca,target_min_edge_n=cb,upper_r=corr,identity=int(correct.sum()),same_row_median=float(np.median(sim.diagonal())),homologous_pairs=len(left),homologous_mean=float(h),other_mean=float(other),permutation_p=float((1+sum(perm>=h))/10001),nonidentity_rows_1based=(np.flatnonzero(~correct)+1).tolist())
print(json.dumps(out))
