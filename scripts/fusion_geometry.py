"""Build the reusable HCP support ledger from public templates and archived row maps."""
import csv, hashlib, json, sys
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra,connected_components

FAMILIES={116:'Schaefer116',246:'BN246',349:'Gordon349',379:'Glasser379',416:'Schaefer416'}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def write_table(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    imgs={len(nib.load(p).header.get_axis(0).label[0])-1:p for p in root.rglob('*.dlabel.nii')}
    anchor=nib.load(imgs[379])
    axis=anchor.header.get_axis(1)
    xyz=np.empty((len(axis),3));weights=np.empty(len(axis))
    left=axis.name=='CIFTI_STRUCTURE_CORTEX_LEFT'
    right=axis.name=='CIFTI_STRUCTURE_CORTEX_RIGHT'
    vol=~(left|right)
    xyz[vol]=nib.affines.apply_affine(axis.affine,axis.voxel[vol])
    weights[vol]=abs(np.linalg.det(axis.affine[:3,:3]))
    arrays={'vertex':axis.vertex,'voxel_ijk':axis.voxel,'structure':axis.name,'volume_affine':axis.affine}
    surfaces={}
    sources={}
    for h,valid in [('L',left),('R',right)]:
        p=root/(h+'.gii');g=nib.load(p); coord,tri=g.agg_data()
        sources[p.name]=sha(p)
        coord=coord.astype(float);tri=tri.astype(int)
        face_area=np.linalg.norm(np.cross(coord[tri[:,1]]-coord[tri[:,0]],coord[tri[:,2]]-coord[tri[:,0]]),axis=1)/2
        area=np.bincount(tri.ravel(),weights=np.repeat(face_area/3,3),minlength=len(coord))
        ids=axis.vertex[valid];assert np.all(np.diff(ids)>0)
        xyz[valid]=coord[ids];weights[valid]=area[ids]
        edges=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
        u,v=edges.T;length=np.linalg.norm(coord[u]-coord[v],axis=1)
        graph=coo_matrix((np.r_[length,length],(np.r_[u,v],np.r_[v,u])),shape=(len(coord),len(coord))).tocsr()[ids,:][:,ids]
        surfaces[h]=graph
    assert (weights>0).all() and np.isfinite(xyz).all()
    q=((right|(vol&(xyz[:,0]>=0))).astype(int)*2+(xyz[:,1]>=0)).astype('i1')
    arrays.update(xyz_mni_mm=xyz,support_measure=weights,quadrant=q)
    fs=np.asarray(anchor.dataobj)[0].astype(int)
    for K in (48,80,112):
        blocks=np.empty(len(axis),dtype=int)
        offset=0
        for h,valid,n in [('L',left,(K-18)//2),('R',right,(K-19)//2)]:
            graph=surfaces[h];ncomp,cc=connected_components(graph)
            dist=np.full(graph.shape[0],np.inf);nearest=np.zeros(len(dist),int)
            seeds=[]
            for _ in range(n):
                idx=int(np.argmax(dist));seeds.append(idx)
                dd=dijkstra(graph,indices=idx)
                # For equal distances the seed with the smaller original vertex wins.
                closer=(dd<dist)|((dd==dist)&np.isfinite(dd)&(idx<nearest))
                nearest[closer]=idx;dist=np.minimum(dist,dd)
            assert np.isfinite(dist).all() and len(set(cc[seeds]))==ncomp
            ids={v:offset+i for i,v in enumerate(seeds)}
            blocks[valid]=[ids[v] for v in nearest];offset+=n
        blocks[vol]=offset+fs[vol]-361
        assert set(blocks)==set(range(K))
        arrays[f'blocks_{K}']=blocks.astype('i2')
    ledger=[];edges_stats=[]
    for n,family in FAMILIES.items():
        p=imgs[n];sources[str(p.relative_to(root))]=sha(p);im=nib.load(p)
        b=im.header.get_axis(1);assert b==axis
        labels=np.asarray(im.dataobj)[0].astype(int)
        lut=im.header.get_axis(0).label[0]
        for cohort in ('A01','A02'):
            p=root/'derived'/family/(cohort+'_fc_row_to_atlas.tsv');sources[str(p.relative_to(root))]=sha(p)
            rows=list(csv.DictReader(p.open(),delimiter='\t'));idx=np.zeros(len(axis),dtype='i2');assert len(rows)==n
            for i,r in enumerate(rows,1):
                key=int(r['atlas_label_key']);assert i==int(r['fc_row_1based']) and r['geometry_matches_example']=='True'
                assert lut[key][0]==r['fc_label']
                select=labels==key;assert select.any() and not np.any(idx[select])
                idx[select]=i
                counts=[int(np.sum(select&t)) for t in (left,right,vol)]
                assert sum(v>0 for v in counts)==1
                coords=np.average(xyz[select],axis=0,weights=weights[select])
                ledger.append(dict(cohort=cohort,atlas=family,row=i,label=r['fc_label'],key=key,
                    left_vertices=counts[0],right_vertices=counts[1],voxels=counts[2],
                    support_measure=weights[select].sum(),x_mm=coords[0],y_mm=coords[1],z_mm=coords[2],
                    centroid_source='S1200 midthickness area' if not counts[2] else 'CIFTI voxel centers'))
            assert np.array_equal(idx>0,labels!=0)
            token=f'{cohort}_{n}'; arrays['row_'+token]=idx
            for K in (48,80,112):
                maps=np.zeros((n+1,K))
                np.add.at(maps,(idx,arrays[f'blocks_{K}']),weights)
                arrays[f'overlap_{token}_{K}']=maps[1:]
            for region in range(4):
                hidden=np.bincount(idx[q==region],minlength=n+1)[1:]
                total=np.bincount(idx,minlength=n+1)[1:]
                visible=hidden==0;internal=hidden==total
                iu,ju=np.triu_indices(n,1)
                vis=visible[iu]&visible[ju];score=internal[iu]|internal[ju]
                # Independent oracle: enumerate spatial supports for both endpoints of each visible edge.
                invaded=set(idx[q==region])-{0}
                assert not (set(iu[vis]+1)|set(ju[vis]+1)) & invaded
                assert not (vis&score).any() and score.any() and vis.any()
                arrays[f'visible_{token}_{region}']=vis
                arrays[f'score_{token}_{region}']=score
                tissue={t:np.unique(idx[sel & (idx>0)]) for t,sel in [('surface',left|right),('cerebellum',np.char.find(axis.name,'CEREBELLUM')>=0),('brainstem',axis.name=='CIFTI_STRUCTURE_BRAIN_STEM'),('deep',vol & (np.char.find(axis.name,'CEREBELLUM')<0) & (axis.name!='CIFTI_STRUCTURE_BRAIN_STEM'))]}
                edges_stats.append(dict(cohort=cohort,atlas=n,quadrant=region,visible=int(vis.sum()),masked=int((~vis).sum()),scored=int(score.sum()),**{t:int((score&(np.isin(iu+1,ids)|np.isin(ju+1,ids))).sum()) for t,ids in tissue.items()}))
    np.savez_compressed(out/'geometry.npz',**arrays)
    write_table(out/'roi_ledger.tsv',ledger);write_table(out/'mask_counts.tsv',edges_stats)
    (out/'geometry_sources.json').write_text(json.dumps({'sources':sources,'geometry_sha256':sha(out/'geometry.npz'),
        'surface_source':'ColeLab/ColeAnticevicNetPartition@e4ea9fd709ead8616843924b717c6abce62ea05c S1200.{L,R}.midthickness_MSMAll.32k_fs_LR.surf.gii',
        'atlas_source':'HCP Tijhuis 2022 exact CIFTI dlabels; cohort-specific FC row maps from frozen atlas registry'},indent=2)+'\n')
if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
