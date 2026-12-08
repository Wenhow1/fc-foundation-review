"""Geometry-only audit. Select on loss of source nodes and supported volume, before A."""
import csv,hashlib,itertools,json,os,sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import sparse,ndimage
b=Path('/root/autodl-tmp/fc/runs/arch25');d=b/'task5';out=d/'a0';src=Path('/dev/shm/fc-a0-assets')
ref=b/'slots45/d45ref';repo=b/'slots45/repo';os.chdir(repo)
sys.path[:0]=[str(repo/'scripts'/v) for v in ('multiscale26','multiview23','')]
from build import support,OLD
from multiscale_views import Volume,get_ledgers,CAB,sha
def write(name,rows):
    p=out/name;tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    tmp.replace(p)
def dense(vol):
    ids=np.unique(vol.data);ids=ids[ids>0]
    vol.data=np.where(vol.data>0,np.searchsorted(ids,vol.data)+1,0).astype('int16')
    return vol,len(ids)
vols={};groups={};inventory=[]
def add(name,domain,p,vol=None):
    if vol is None:vol=Volume.load(p)
    v,k=dense(vol);vols[name]=v;groups[name]=domain
    inventory.append(dict(name=name,domain=domain,regions=k,mm='/'.join(f'{i:g}' for i in nib.affines.voxel_sizes(v.affine)),file=p.name,sha256=sha(p)))
def filtered(v,ids):return Volume(np.where(np.isin(v.data,ids),v.data,0),v.affine)
for p in sorted(src.glob('Sch*.nii.gz')):add(p.name.split('.')[0],'cortex',p)
for n,p in [('Yeo7',src/'Yeo7.nii.gz'),('Yeo17',ref/'Human/Yeo-17_space-MNI152NLin6_res-1x1x1.nii.gz'),('Gordon333',src/'gordon.nii'),('Glasser360',src/'Glasser.nii.gz'),('HOc',src/'HOc.nii.gz')]:add(n,'cortex',p)
for p in sorted(src.glob('Tian*.nii.gz'))+sorted(src.glob('Choi*.nii.gz')):add(p.name.split('.')[0],'sub',p)
ho=b/'slots116/ref/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz';hv=Volume.load(ho)
add('HOsub','sub',ho,filtered(hv,[4,5,6,7,9,10,11,15,16,17,18,19,20,21]))
add('HOstem','stem',ho,filtered(hv,[8]))
cab=nib.load(ref/CAB);axis=cab.header.get_axis(1);cm=np.char.startswith(axis.name.astype(str),'CIFTI_STRUCTURE_CEREBELLUM_')
cb=np.zeros(axis.volume_shape,np.int16);cb[tuple(axis.voxel[cm].T)]=np.asarray(cab.dataobj)[0,cm]
add('CABcb','cerebellum',ref/CAB,Volume(cb,axis.affine))
for n in ('Buck7','Buck17','SUIT','MDTB'):add(n,'cerebellum',src/(n+'.nii'))
for n,p in [('AAL116',ref/'aal.nii.gz'),('CC200',ref/'CC200.nii.gz'),('Shen268',ref/'shen268.nii.gz'),('AAL3',src/'AAL3.nii.gz')]:add(n,'whole',p)
bn=src/'BN246.nii.gz'
if bn.exists() and hashlib.md5(bn.read_bytes()).hexdigest()=='bf977f4c190e298b85b950101b1fe3be':add('BN246','whole',bn)
for p in sorted(src.glob('BASC*.nii.gz'))+sorted(src.glob('MIST*.nii.gz')):add(p.name.split('.')[0],'whole',p)
p=src/'dif64.nii.gz';im=nib.load(p);arr=np.asarray(im.dataobj)
add('DiFuMo64','whole',p,Volume(np.where(arr.max(-1)>0,arr.argmax(-1)+1,0),im.affine));del arr
with np.load(ref/'geometry.npz') as z:geom=dict(z)
tables=get_ledgers(geom)
cells=sorted(json.loads((OLD/'matrices/index.json').read_text()))
def samples(cell):return support(cell,geom,tables,ref,ref,b/'slots116/ref/own')
def sample(name,pts,ix):
    v=vols[name].sample(pts)
    if ix is not None:
        if groups[name]=='cortex':v[geom['vertex'][ix]<0]=0
        if groups[name] in ('sub','cerebellum','stem'):v[geom['vertex'][ix]>=0]=0
    return v
names=list(vols);grouped={g:[n for n in names if groups[n]==g] for g in set(groups.values())}
component=grouped['cortex']+grouped['sub']+grouped['cerebellum']+grouped['stem']
assert len(component)<63
bits={k:1<<i for i,k in enumerate(component)}
rows=[];locations=[];percell={};ri=[];ci=[];values=[];patterns={}
for cell in cells:
    print('measure',cell,flush=True)
    start=len(locations);cover=[]
    for i,(r,pts,w,ix) in enumerate(samples(cell),1):
        tissue=str(getattr(r,'tissue','unknown'));label=str(getattr(r,'label','unresolved'))
        if tissue not in ('cortex','subcortex','cerebellum','brainstem'):tissue='unknown'
        if len(pts) and np.average(hv.sample(pts)==8,weights=w)>=.5:tissue='brainstem'
        locations.append((cell,i,label,tissue,len(pts)))
        sig=np.zeros(len(pts),np.uint64);frac=[]
        for n in names:
            a=sample(n,pts,ix)>0 if len(pts) else np.zeros(0,bool)
            frac.append(float(w[a].sum()/w.sum()) if len(pts) else 0.)
            if n in bits:sig[a]|=np.uint64(bits[n])
        cover.append(frac)
        if len(pts):
            codes,inv=np.unique(sig,return_inverse=True)
            weights=np.bincount(inv,weights=w)/w.sum()
            for code,v in zip(codes,weights):
                j=patterns.setdefault(int(code),len(patterns))
                ri.append(len(locations)-1);ci.append(j);values.append(v)
    percell[cell]=(start,len(locations))
    for n,vec in zip(names,np.array(cover).T):
        zero=[locations[start+i] for i in np.flatnonzero(vec==0)]
        r=dict(target=n,cell=cell,mean=float(vec.mean()),zero=len(zero),roi=len(vec),zero_rows='|'.join(f'{x[1]}:{x[2]}' for x in zero))
        for t in ('cortex','subcortex','cerebellum','brainstem','unknown'):r[t]=sum(x[3]==t for x in zero)
        rows.append(r)
write('inventory.csv',inventory);write('candidate_cells.csv',rows)
codes=np.array(list(patterns),dtype='uint64')
mat=sparse.csr_matrix((values,(ri,ci)),shape=(len(locations),len(codes)))
def metrics(vec):
    result=[vec[a:z] for a,z in percell.values()]
    return sum(np.count_nonzero(x==0) for x in result),sum((x==0).any() for x in result),float(np.mean([x.mean() for x in result]))
candidates=[]
for c,s,k,stem in itertools.product(grouped['cortex'],grouped['sub'],grouped['cerebellum'],['','HOstem']):
    parts=tuple(i for i in [c,s,k,stem] if i);mask=sum(bits[i] for i in parts)
    frac=mat@((codes&np.uint64(mask))!=0)
    zero,miss,avg=metrics(frac);reg=sum(next(r['regions'] for r in inventory if r['name']==n) for n in parts)
    candidates.append(dict(target='+'.join(parts),zero=zero,cells_with_zero=miss,mean=avg,regions=reg))
# Prefer fewer cells with any lost row, fewer total lost rows, then greater coverage.
candidates.sort(key=lambda r:(r['cells_with_zero'],r['zero'],-r['mean'],r['target']))
write('combinations.csv',candidates)
write('candidate_means.csv',[dict(target=n,mean=np.mean([r['mean'] for r in rows if r['target']==n]),zero=sum(r['zero'] for r in rows if r['target']==n)) for n in names])
np.savez(out/'support_geometry.npz',cells=np.array(cells),rows=np.array(locations,dtype=str))
selected=[];seen=set()
for r in candidates:
    k=r['target'];sig=(r['zero'],round(r['mean'],12),r['cells_with_zero'])
    if sig in seen:continue
    selected.append(k);seen.add(sig)
    if len(selected)==4:break
(out/'shortlist.json').write_text(json.dumps(selected))
# On the FSL 2-mm template, restrict new assignments to GM-dominant voxels.
# Analyze priors are in the FSL standard grid; use the supplied MNI NIfTI affine.
refvol=vols['Sch100']; shape=refvol.data.shape
def prior(name):
    img=nib.load(src/(name+'.img'));v=np.asarray(img.dataobj,dtype=float).squeeze();assert np.allclose(img.affine,refvol.affine)
    assert v.shape==shape and np.allclose(img.header.get_zooms()[:3],(2,2,2))
    return v
gm,wm,csf=[prior(n) for n in ['gray','white','csf']]
assert gm.max()>0
scale=255 if gm.max()>1 else 1
gray=(gm>=.5*scale)&(gm>wm)&(gm>csf)
ijk=np.indices(shape).reshape(3,-1).T;xyz=nib.affines.apply_affine(refvol.affine,ijk)
def merge(parts,pts,ix=None):
    # Later segments take precedence on overlap; labels of unassigned points stay 0.
    y=np.zeros(len(pts),np.int32);offset=0
    for n in parts:
        vv=sample(n,pts,ix);nz=vv>0;y[nz]=offset+vv[nz];offset+=int(vols[n].data.max())
    return y,offset
details=[];front=[]
for rank,key in enumerate(selected,1):
    parts=key.split('+')
    lab,nreg=merge(parts,xyz);grid=lab.reshape(shape)
    gmseeds=gray&(grid>0)
    nearest=ndimage.distance_transform_edt(~gmseeds,sampling=(2,2,2),return_distances=False,return_indices=True)
    added=Volume(np.where(gray,grid[tuple(nearest)],0).astype('int16'),refvol.affine)
    vals=[[],[]]
    for cell in cells:
        matrices=[[],[]]
        for i,(r,pts,w,ix) in enumerate(samples(cell),1):
            v,_=merge(parts,pts,ix);fill=v.copy()
            if len(pts):
                z=fill==0;fill[z]=added.sample(pts[z])
            for j,a in enumerate((v,fill)):
                matrices[j].append(np.bincount(a,weights=w,minlength=nreg+1)[1:]/w.sum() if len(w) else np.zeros(nreg))
        for j,m in enumerate(matrices):
            a=np.stack(m);fra=a.sum(1);assert fra.max()<1.000001
            zeros=np.flatnonzero(fra==0);start=percell[cell][0]
            lost=[locations[start+i] for i in zeros]
            rr=dict(rank=rank,target=key,fill=j,cell=cell,regions=nreg,mean=fra.mean(),zero=len(lost),empty_slots=int((a.sum(0)==0).sum()),zero_rows='|'.join(f'{x[1]}:{x[2]}' for x in lost))
            for t in ('cortex','subcortex','cerebellum','brainstem','unknown'):rr[t]=sum(x[3]==t for x in lost)
            details.append(rr);vals[j].extend(fra)
            folder=out/f'front{rank}-{j}'
            folder.mkdir(exist_ok=True);np.save(folder/(cell.replace('/','__')+'.npy'),a)
    for j,ve in enumerate(vals):
        zero,miss,avg=metrics(np.asarray(ve))
        if j==0:
            ranked=next(r for r in candidates if r['target']==key)
            assert zero==ranked['zero'] and abs(avg-ranked['mean'])<1e-9
        front.append(dict(target=key,rank=rank,fill=j,zero=zero,cells_with_zero=miss,mean=avg,regions=nreg))
write('front_cells.csv',details);write('front.csv',front)
# Select exactly one variant per ranked geometry. Filled wins only if geometry improves.
chosen={}
for rank,key in enumerate(selected,1):
    variants=[r for r in front if r['rank']==rank]
    v=min(variants,key=lambda r:(r['cells_with_zero'],r['zero'],-r['mean'],r['fill']))
    chosen[f"A0-{rank}"]=f"front{rank}-{v['fill']}"
(out/'done.json').write_text(json.dumps(dict(selected=chosen,cells=26,candidates=len(names),combinations=len(candidates))))
