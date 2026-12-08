"""Direct intersection, independent of the frozen quadrant classification."""
import itertools,json,sys
from collections import defaultdict
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from geometry_gate import ROOT,read,write,table,masks,overlap_witness,sha

def volume_rows(cell,base):
    alias={'ABIDE-I/AAL116':'ABIDE_AAL116','ABIDE-I/CC200':'ABIDE_CC200','YaleNeuroConnect/Shen268':'A09_Shen268','YaleNeuroConnect/Shen368':'A09_Shen368'}[cell]
    p=Path('configs/coordinates')/(alias+'.tsv')
    if not p.exists():p=Path('reports/task16_atlas_order/reference')/p.name
    df=pd.read_csv(p,sep='\t');img=nib.as_closest_canonical(nib.load(df.support_path[0]))
    step=np.diag(img.affine)[:3];np.testing.assert_allclose(img.affine[:3,:3],np.diag(step),atol=1e-6)
    data=np.asarray(img.dataobj,dtype=int);lut=np.zeros(data.max()+1,int);lut[df.label_key]=df.fc_row
    return lut[data],img.affine[:3,3],step,len(df)

def voxels(a,b):
    grids=[];indices=[[],[]]
    for k in range(3):
        bounds=[x[1][k]+(np.arange(x[0].shape[k]+1)-.5)*x[2][k] for x in (a,b)]
        edges=np.unique(np.concatenate(bounds));edges=edges[(edges>=max(z[0] for z in bounds))&(edges<=min(z[-1] for z in bounds))]
        mid=(edges[:-1]+edges[1:])/2;grids.append(np.diff(edges))
        for ix,z in zip(indices,bounds):ix.append(np.searchsorted(z,mid,side='right')-1)
    out=np.zeros((a[3]+1,b[3]+1));area=grids[1][:,None]*grids[2]
    for i,w in enumerate(grids[0]):
        v=[x[0][ix[0][i],ix[1][:,None],ix[2]] for x,ix in zip((a,b),indices)]
        np.add.at(out,(v[0],v[1]),w*area)
    return out[1:,1:]

def balls(x,y):
    off=np.indices((21,21,21)).reshape(3,-1).T-10;off=off[(off**2).sum(1)<=100]
    z=np.zeros((len(x),len(y)))
    for i,j in zip(*np.where(cdist(x,y)<20)):
        delta=x[i]-y[j]
        z[i,j]=np.count_nonzero(((off+delta)**2).sum(1)<=100)
    return z

def main(base,out):
    prev=Path('reports/fusion_v2');assert sha(prev/'support.json')==read(prev/'freeze.json')['support_sha256']
    bits={k:np.array(v,bool) for k,v in read(prev/'support.json').items()}
    groups=defaultdict(list)
    for k in bits:groups[k.split('/')[0]].append(k)
    index=read(ROOT/'matrices/index.json');fine=read(ROOT/'fine_scale/matrices/index.json');rows=[];errs=[];oset={}
    geo=np.load('reports/fusion_linear_preflight/geometry.npz')
    def membership(cell):
        mats=[]
        for folder,idx,keys in [(ROOT/'matrices',index,['Yeo7_strict','Yeo17_strict','CAB12']),(ROOT/'fine_scale/matrices',fine,['Schaefer100'])]:
            p=folder/idx[cell]['file'];assert sha(p)==idx[cell]['sha256']
            with np.load(p) as f:mats.extend(f[k] for k in keys)
        return np.concatenate(mats,1)
    for ds,cells in groups.items():
        for a,b in itertools.combinations(cells,2):
            if ds.startswith('HCP-'):
                cohort='A01' if ds=='HCP-YA' else 'A02'
                u,v=[geo[f'row_{cohort}_{len(bits[k])}'].astype(int) for k in (a,b)]
                w=np.zeros((len(bits[a])+1,len(bits[b])+1));np.add.at(w,(u,v),geo['support_measure']);w=w[1:,1:]
            elif ds in ('ABIDE-I','YaleNeuroConnect'):w=voxels(volume_rows(a,base),volume_rows(b,base))
            else:
                coords=[pd.read_csv('configs/coordinates/ADHD_'+k.split('/')[1]+'.tsv',sep='\t')[['x_mm','y_mm','z_mm']].to_numpy() for k in (a,b)]
                w=balls(*coords)
            for i,j,m in [(a,b,w),(b,a,w.T)]:
                s=m.sum(1,keepdims=True);oset[i,j]=np.divide(m,s,out=np.zeros_like(m),where=s>0)
        for a in cells:
            for q in range(4):
                va,sc=masks(bits[a],q);has=np.zeros(len(va),bool);tri=np.triu_indices(len(va),1)
                for b in set(cells)-{a}:
                    vb,_=masks(bits[b],q);o=oset[a,b]
                    has|=(o@(vb.astype(float)@membership(b))).max(1)>0
                    witness=overlap_witness(o>0,vb,sc)
                    if witness:errs.append(dict(target=a,source=b,quadrant=q,**witness))
                rows.append(dict(cell=a,quadrant=q,visible_fraction=va[tri].mean(),score_fraction=sc[tri].mean(),other_feature_supported=has.mean(),source_count=len(cells)-1))
    out.mkdir(exist_ok=True,parents=True);table(out/'coverage.tsv',rows)
    np.savez_compressed(out/'direct.npz',**{'|'.join(k):v for k,v in oset.items()})
    write(out/'gate1.json',dict(directions=len(oset),direction_masks=4*len(oset),failed=len(errs),witnesses=errs,passed=not errs))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
