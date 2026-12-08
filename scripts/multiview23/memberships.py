"""Build atlas-only real and matched-random matrices on confirmed or explicitly labelled grids."""
import argparse
import hashlib
import json
import itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from multiscale_views import Volume, atlas_support, get_ledgers, references, sha, yeo_domain, xyz_at

SCALES={'Yeo7_strict':7,'Yeo17_strict':17,'CAB12':12,'Block96':96}
COORD=Path('configs/coordinates')
def rows_from_volume(table, vol):
    xyz,keys=vol.points()
    for row in table.itertuples():
        points=xyz[keys==row.label_key]
        assert len(points)==row.voxels
        yield row,points,np.ones(len(points)),None

def spheres(atlas,radius,tables):
    table=pd.read_csv(COORD/f'ADHD_{atlas}.tsv',sep='\t')
    meta=tables['ABIDE_'+atlas.replace('sphere','')]
    # Isotropic reference integration, 1 mm centered on the exact author coordinate.
    grid=np.arange(-int(np.floor(radius)),int(np.floor(radius))+1,dtype=float)
    offsets=np.stack(np.meshgrid(grid,grid,grid,indexing='ij'),-1).reshape(-1,3)
    offsets=offsets[(offsets**2).sum(1)<=radius**2]
    for i,row in enumerate(table.itertuples()):
        points=np.array([row.x_mm,row.y_mm,row.z_mm])+offsets
        yield next(meta.iloc[i:i+1].itertuples()),points,np.ones(len(points)),None

def main(ref,sources,own,header_file,out,fine_volume=None):
    for line in Path('reports/multiscale_views/reference_sha256.txt').read_text().splitlines():
        h,name=line.split(maxsplit=1);assert sha(ref/name)==h
    head=json.loads(header_file.read_text())
    with np.load(ref/'geometry.npz') as z:
        geom={k:z[k] for k in z.files if k in ('vertex','structure','voxel_ijk','volume_affine','xyz_mni_mm','support_measure') or k.startswith('row_')}
    tables=get_ledgers(geom)
    if fine_volume:
        from cbig100 import VOL
        source=json.loads((out.parent/'source.json').read_text())['files'][VOL]
        assert sha(fine_volume)==source['sha256']
        target=Volume.load(fine_volume)
        scales={'Schaefer100':100}
    else:
        nets,_,native,anat=references(ref,geom,tables)
        scales=SCALES
    out.mkdir(exist_ok=True,parents=True)
    inventory={};coverage=[]; memo={}
    cells=json.loads(Path('reports/scale_sweep_v1/validation_baselines.json').read_text())
    sphere_cells=[k for k in cells if k.split("/")[0] in ("ADHD-200","ADNI2","COBRE","SZ_UCLA")]
    sensitivity={}
    for cell,mm in [(c,None) for c in sorted(cells)]+[(c,m) for c in sphere_cells if not fine_volume for m in (2,3,4)]:
        ds,atlas=cell.split('/');status='registered';identity=cell
        if ds.startswith('HCP-') or ds=='ABIDE-I':
            key=('HCP_' if ds.startswith('HCP-') else 'ABIDE_')+atlas
            identity=key; table=tables[key]
            xyz,roi,all_weights=atlas_support(key,table,ref,geom)
            def generate():
                for row in table.itertuples():
                    ix=np.flatnonzero(roi==row.fc_row)
                    yield row,xyz[ix],all_weights[ix],ix if key.startswith('HCP_') else None
        elif atlas in ('iPA391','Shen268','Shen368'):
            tablefile=(COORD/'A09_Shen268.tsv' if atlas=='Shen268' else Path('reports/task16_atlas_order/reference')/(('A07_' if atlas=='iPA391' else 'A09_')+atlas+'.tsv'))
            table=pd.read_csv(tablefile,sep='\t')
            vol=Volume.load(sources/Path(table.support_path.iloc[0]).name)
            def generate():yield from rows_from_volume(table,vol)
        elif ds=='OWN-A24':
            table=pd.read_csv(COORD/'OWN-A24_AAL116.tsv',sep='\t')
            def generate():
                for row in table.itertuples():
                    mask=own/row.mask_file;assert sha(mask)==row.mask_sha256
                    pts,_=Volume.load(mask).points();assert len(pts)==row.voxels
                    assert np.max(np.abs(pts.mean(0)-[row.x_mm,row.y_mm,row.z_mm]))<1e-5
                    meta=tables['ABIDE_AAL116'].iloc[int(row.reference_best_row)-1]
                    yield meta,pts,np.ones(len(pts)),None
        elif ds=='MS-A12':
            status='registered AAL reference support; author mask unverified'
            table=pd.read_csv(COORD/'MS-A12_AAL116_ruleB.tsv',sep='\t')
            xyz,keys=Volume.load(ref/'aal.nii.gz').points()
            def generate():
                for row in table.itertuples():
                    if not row.coordinate_valid:
                        yield None,np.empty((0,3)),np.empty(0),None
                        continue
                    meta=tables['ABIDE_AAL116'].iloc[int(row.reference_row)-1]
                    assert meta.label_key==row.label_key
                    pts=xyz[keys==row.label_key]
                    yield meta,pts,np.ones(len(pts)),None
        else:
            recorded=ds=='ADHD-200'
            if recorded:
                group=head[ds]['grids']
                assert len(group)==1 and head[ds]['matched_people']==head[ds]['eligible']==543
                np.testing.assert_allclose(np.linalg.norm(np.array(group[0][0]['affine'])[:3,:3],axis=0),4)
            voxel=mm or 4
            identity=f'sphere-{atlas}-{voxel}mm'
            status='4 mm measured, continuous center' if recorded else '10 mm common analysis radius, continuous center'
            table=pd.read_csv(COORD/f'ADHD_{atlas}.tsv',sep='\t')
            def generate():yield from spheres(atlas,2.5*voxel,tables)
        n=len(table)
        if identity not in memo:
            weights={s:np.zeros((n,k)) for s,k in scales.items()}
            for i,(r,pts,w,ix) in enumerate(generate()):
                if not len(pts):continue
                for scale,k in scales.items():
                    if scale=='Schaefer100':
                        ids=target.sample(pts)
                        if ix is not None:ids=np.where(geom['vertex'][ix]>=0,ids,0)
                    elif scale.startswith('Yeo'):
                        a=anat.sample(pts);domain=yeo_domain(r,a)
                        if domain is None and r.tissue=='subcortex' and np.isin(a,[363,364,369,373,374,378]).mean()>.5:domain='striatum'
                        if domain is None:continue
                        ids=nets[scale,domain].sample(pts)
                    elif ix is not None:ids=native[scale][ix]
                    elif scale=='Block96':
                        ids=nets[scale,'cortex'].sample(pts)
                    else:
                        if (scale,r.tissue) not in nets:continue
                        ids=nets[scale,r.tissue].sample(pts)
                    weights[scale][i]=np.bincount(ids,weights=w,minlength=k+1)[1:]/w.sum()
            bundle={}
            for scale,m in weights.items():
                assert m.shape==(n,scales[scale]) and np.isfinite(m).all() and np.min(m)>=0 and np.max(m.sum(1))<=1+1e-12
                if fine_volume and not identity.startswith("sphere-"):
                    bundle[scale]=m.astype(np.float32)
                    continue
                permutation_key=identity.rsplit('-',1)[0] if identity.startswith('sphere-') else identity
                salt=int.from_bytes(hashlib.sha256((permutation_key+'|'+scale).encode()).digest()[:4],'little')
                perm=np.random.default_rng(np.random.SeedSequence([11,salt])).permutation(n)
                bundle[scale]=m.astype(np.float32);bundle[scale+'_perm']=perm.astype(np.int32)
                shuffled=bundle[scale][perm];bundle[scale+'_random']=shuffled
                np.testing.assert_allclose(shuffled.sum(0,dtype=float),bundle[scale].sum(0,dtype=float),rtol=0,atol=1e-10)
            name=identity.replace('/','_')+'.npz';np.savez_compressed(out/name,**bundle)
            memo[identity]=(name,weights,sha(out/name))
        name,weights,digest=memo[identity]
        if mm is not None:
            sensitivity[cell,mm]=weights
            continue
        inventory[cell]=dict(status=status,file=name,sha256=digest)
        for scale,m in weights.items():
            coverage.append(dict(cell=cell,scale=scale,n=n,nonzero=int((m.sum(1)>0).sum()),fraction=float((m.sum(1)>0).mean()),mean_max=float(m.max(1).mean()),support=status))
    if fine_volume:
        assert len(inventory)==len(coverage)==26 and all("file" in e for e in inventory.values())
        (out/"index.json").write_text(json.dumps(inventory,indent=2)+"\n")
        pd.DataFrame(coverage).to_csv(out/"coverage.tsv",sep="\t",index=False)
        return
    pairs=[]
    for cell in sphere_cells:
        for left,right in [(2,3),(3,4),(2,4)]:
            for scale in SCALES:
                a,b=[sensitivity[cell,m][scale] for m in (left,right)]
                def winner(x):return np.where(x.max(1)>0,x.argmax(1)+1,0)
                delta=np.abs(a-b)
                pairs.append(dict(cell=cell,scale=scale,voxel_mm_a=left,voxel_mm_b=right,n=len(a),
                                  changed=int((winner(a)!=winner(b)).sum()),changed_fraction=float((winner(a)!=winner(b)).mean()),
                                  mean_L1=float(delta.sum(1).mean()),mean_abs_per_column=float(delta.mean()),
                                  mean_TV_including_unassigned=float(.5*(delta.sum(1)+np.abs(a.sum(1)-b.sum(1))).mean())))
    pd.DataFrame(pairs).to_csv(out/'radius_sensitivity.tsv',sep='\t',index=False)
    (out/'index.json').write_text(json.dumps(inventory,indent=2)+'\n')
    pd.DataFrame(coverage).to_csv(out/'coverage.tsv',sep='\t',index=False)
if __name__=='__main__':
    import sys
    main(*map(Path,sys.argv[1:]))
