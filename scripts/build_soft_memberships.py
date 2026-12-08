"""Full-support soft fractions and comparable hard assignments for nine atlas row ledgers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from multiscale_views import Volume, atlas_support, get_ledgers, references, sha, yeo_domain, xyz_at


def power_reference(root):
    hard=pd.read_csv('reports/multiscale_views/ABIDE_Power264.tsv',sep='\t')
    systems=hard[hard.scale=='Power2011'].set_index('fc_row').candidate_id
    with np.load(root/'Power264_5mm_MNI2mm.npz') as pack:
        ids=np.zeros(tuple(pack['shape']),np.int16)
        nearest=np.full(ids.shape,np.inf)
        table=pd.read_csv('configs/coordinates/ABIDE_Power264.tsv',sep='\t')
        for r in table.itertuples():
            ijk=pack[f'roi_{r.fc_row:03}']
            index=tuple(ijk.T)
            dist=np.linalg.norm(xyz_at(pack['affine'],ijk)-[r.x_mm,r.y_mm,r.z_mm],axis=1)
            keep=dist<nearest[index]
            keys=tuple(ijk[keep].T)
            ids[keys]=max(0,int(systems[r.fc_row]))
            nearest[keys]=dist[keep]
        return Volume(ids,pack['affine'])


def main(root,out):
    for line in Path('reports/multiscale_views/reference_sha256.txt').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert sha(root/name)==h
    with np.load(root/'geometry.npz',allow_pickle=False) as data:
        geom={k:data[k] for k in data.files if k in ('vertex','structure','voxel_ijk','volume_affine','xyz_mni_mm','support_measure') or k.startswith('row_')}
    tables=get_ledgers(geom)
    nets,_,native,anatomy=references(root,geom,tables)
    power=power_reference(root)
    scales={'Yeo7_strict':7,'Yeo17_strict':17,'Yeo7_liberal':7,'Yeo17_liberal':17,'CAB12':12,'Block115':115,'Power13':13}
    out.mkdir(parents=True,exist_ok=True)
    coverage=[]
    for atlas,df in tables.items():
        dest=out/atlas;dest.mkdir(exist_ok=True)
        hard=pd.read_csv(f'reports/multiscale_views/{atlas}.tsv',sep='\t')
        xyz,roi,weights=atlas_support(atlas,df,root,geom)
        order=np.argsort(roi,kind='stable')
        offsets=np.searchsorted(roi[order],np.arange(1,len(df)+2))
        native_hcp=atlas.startswith('HCP')
        deep=anatomy.sample(xyz) if not native_hcp else geom['row_A01_379']
        power_ids=power.sample(xyz)
        for scale,k in scales.items():
            original={'Block115':'Block96','Power13':'Power2011'}.get(scale,scale)
            old=hard[hard.scale==original].set_index('fc_row')
            matrix=np.zeros((len(df),k))
            for i,row in enumerate(df.itertuples()):
                ix=order[offsets[i]:offsets[i+1]]
                assert len(ix)==row.voxels+row.vertices
                w=weights[ix]; pts=xyz[ix]
                if scale.startswith('Yeo'):
                    domain=yeo_domain(row,anatomy.sample(pts))
                    if domain is None:continue
                    ids=nets[scale,domain].sample(pts)
                elif scale=='CAB12':
                    if native_hcp:ids=native[scale][ix]
                    elif (scale,row.tissue) in nets:ids=nets[scale,row.tissue].sample(pts)
                    else:continue
                elif scale=='Block115':
                    cortical=native['Block96'][ix] if native_hcp else nets['Block96','cortex'].sample(pts)
                    d=deep[ix]
                    ids=np.where(d>=361,d-264,cortical)
                else:
                    ids=power_ids[ix]
                assert ids.min()>=0 and ids.max()<=k and w.sum()>0
                matrix[i]=np.bincount(ids,weights=w,minlength=k+1)[1:]/w.sum()
            total=matrix.sum(1); peak=matrix.max(1)
            assert np.isfinite(matrix).all() and (matrix>=0).all() and np.all(total<=1+1e-12)
            flagged=df.fc_row.isin([5,10]).to_numpy() if atlas=='ABIDE_Power264' else np.zeros(len(df),bool)
            soft=peak>=.2-1e-12
            reliable=(total>=.5-1e-12)&(peak>=.7*total-1e-12)&~flagged
            if scale in ('Yeo7_strict','Yeo17_strict','Yeo7_liberal','Yeo17_liberal','CAB12'):
                np.testing.assert_allclose(total,old.coverage,atol=6e-7)
                assert np.array_equal(reliable,old.status.eq('reliable').to_numpy())
            # Serialize on an integer decimal grid; allocate residual to unassigned.
            matrix=np.floor(np.minimum(matrix,1.)*10**12+1e-5)/10**12
            total=matrix.sum(1)
            if atlas=='HCP_Glasser379' and scale=='Block115':
                np.testing.assert_array_equal(matrix[360:,96:],np.eye(19))
            prefix=df[['fc_row','label']].reset_index(drop=True)
            frame=pd.concat([prefix,pd.DataFrame(matrix,columns=[f'K{i+1:03}' for i in range(k)])],axis=1)
            frame['unassigned']=(1-total).clip(0,1);frame['row_verified']=~flagged
            frame.to_csv(dest/(scale+'.tsv'),sep='\t',index=False,float_format='%.16g')
            coverage.append(dict(atlas=atlas,scale=scale,N=len(df),K=k,soft_ge020=int(soft.sum()),soft_fraction=soft.mean(),
                                 soft_verified=int((soft&~flagged).sum()),hard_same_support=int(reliable.sum()),
                                 prior_hard=int(old.status.eq('reliable').sum()) if len(old) else None))
    pd.DataFrame(coverage).to_csv(out/'coverage.tsv',sep='\t',index=False,na_rep='NA',float_format='%.8g')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('references',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();main(args.references,args.output)
