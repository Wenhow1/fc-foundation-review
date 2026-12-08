"""Compare native surface means, volume means and CBIG graph medoids; templates only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist


def read(path, delimiter='\t'):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def volume_medoid(ijk, published):
    # MATLAB find() visits x fastest; ijk is already in that order.
    steps = cdist(ijk, ijk, 'cityblock')
    graph = np.where(steps==1, 1., 0.)
    graph[(steps==2)&(cdist(ijk,ijk,'chebyshev')==1)] = np.sqrt(2)
    parts,grp = connected_components(csr_matrix(graph), directed=False)
    while parts>1:
        small=np.argmin(np.bincount(grp))
        a,b=np.where(grp==small)[0],np.where(grp!=small)[0]
        ds=cdist(ijk[a],ijk[b])
        u,v=np.where(ds==ds.min())
        graph[a[u],b[v]]=graph[b[v],a[u]]=ds.min()
        parts,grp=connected_components(csr_matrix(graph), directed=False)
    costs=shortest_path(csr_matrix(graph),directed=False).sum(1)
    tied=np.flatnonzero(np.isclose(costs,costs.min(),atol=1e-8,rtol=0))
    match=np.any(np.all(ijk[tied]==published,axis=1))
    return ijk[tied[0]],len(tied),bool(match)


def run(volume,reference,dlabel,left,right,out):
    config=Path(__file__).resolve().parents[1]/'configs/coordinates'
    exceptions=read(config/'layout_review/remaining_distances_over_5mm.tsv')
    selected={int(r['fc_row']):r['label'] for r in exceptions if r['cohort']=='A01' and r['atlas']=='Schaefer416'}
    assert len(selected)==44 and selected=={int(r['fc_row']):r['label'] for r in exceptions if r['cohort']=='A02' and r['atlas']=='Schaefer416'}
    labeled=nib.load(dlabel);axis=labeled.header.get_axis(1)
    lut=labeled.header.get_axis(0).label[0]; labels=np.asarray(labeled.dataobj)[0]
    atlas=nib.load(volume); vol=np.asarray(atlas.dataobj); inv=np.linalg.inv(atlas.affine)
    refs={int(r['ROI Label']):r for r in read(reference,',')}
    adopted={c:read(config/(c+'_Schaefer416.tsv')) for c in ('A01','A02')}
    geometry={}
    for hemi,p in [('L',left),('R',right)]:
        vertices,tri=nib.load(p).agg_data();vertices=vertices.astype(float)
        area=np.linalg.norm(np.cross(vertices[tri[:,1]]-vertices[tri[:,0]],vertices[tri[:,2]]-vertices[tri[:,0]]),axis=1)/2
        geometry[hemi]=vertices,np.bincount(tri.ravel(),weights=np.repeat(area/3,3),minlength=len(vertices))
    results=[]
    for row,label in sorted(selected.items()):
        key=row-16;ref=refs[key]
        assert ref['ROI Name']==label==lut[row][0]
        c=np.array([float(ref[k]) for k in 'RAS'])
        hits=np.flatnonzero(vol.ravel(order='F')==key)
        ijk=np.column_stack(np.unravel_index(hits,vol.shape,order='F'))
        v=nib.affines.apply_affine(atlas.affine,ijk.mean(0))
        hemi=label.split('_')[1][0]; vertices,weights=geometry[hemi]
        idx=axis.vertex[labels==row]
        assert (idx>=0).all() and np.all(axis.name[labels==row]=='CIFTI_STRUCTURE_CORTEX_'+('LEFT' if hemi=='L' else 'RIGHT'))
        s=np.average(vertices[idx],axis=0,weights=weights[idx])
        for rows in adopted.values():
            a=rows[row-1];assert int(a['label_key'])==row and a['label']==label
            np.testing.assert_allclose(s,[float(a[k+'_mm']) for k in 'xyz'],atol=1e-9,rtol=0)
        pos=nib.affines.apply_affine(inv,c);np.testing.assert_allclose(pos,np.rint(pos),rtol=0,atol=1e-7)
        m,ties,match=volume_medoid(ijk,np.rint(pos).astype(int));med=nib.affines.apply_affine(atlas.affine,m)
        sc,sv,vc=[np.linalg.norm(a-b) for a,b in [(s,c),(s,v),(v,c)]]
        assert sc>5
        result=dict(fc_row=row,cbig_key=key,label=label,hemisphere=hemi,n_voxels=len(ijk),n_vertices=len(idx))
        for name,point in [('surface',s),('volume_mean',v),('CBIG',c),('volume_medoid_first',med)]:
            result.update({name+'_'+k:val for k,val in zip('xyz',point)})
        result.update(surface_CBIG_mm=sc,surface_volume_mean_mm=sv,volume_mean_CBIG_mm=vc,
                      medoid_ties=ties,CBIG_is_minimizer=int(match),
                      category=('unreproduced_reference' if not match else 'within_5_with_matched_means' if sv<=5 else 'residual_over_5_with_matched_means'))
        results.append(result)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'centroids_44.tsv').open('w') as f:
        w=csv.DictWriter(f,list(results[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(results)
    (out/'sources.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (volume,reference,dlabel,left,right)},indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('volume','reference','dlabel','left','right','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
