"""Compute aggregate reference from task-9 ABIDE-I candidates with matching full PCP BOLD."""
import ctypes as C, csv, hashlib, json, struct, sys
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import nibabel as nib
import numpy as np
from audit_abide_raw_pair import projectors
BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation')
CACHE=BASE/'corpus_v2_reader_20261117/cache'
OUT=Path('work')
def index():
    b=(CACHE/'index.private.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==json.loads(Path('verification.json').read_text())['cache_index_sha256']
    rows=json.loads(b);assert len(rows)==3790 and sum(len(r['atlases']) for r in rows)==13987
    return rows
@lru_cache(None)
def loader():
    lib=C.CDLL('libdeflate.so.0');lib.libdeflate_alloc_decompressor.restype=C.c_void_p
    dec=lib.libdeflate_alloc_decompressor()
    assert dec
    f=lib.libdeflate_gzip_decompress;f.argtypes=[C.c_void_p,C.c_char_p,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)]
    return f,dec
@lru_cache(8)
def maps(shape,aff):
    lab=BASE/'coordinates_templates_20261117/MMP_in_MNI_corr.nii.gz'
    gs=projectors(shape,aff,lab,Path('power_2011.csv'))
    return [(np.ravel_multi_index(np.unravel_index(p.indices,shape),shape,order='F'),p) for p in gs]
def one(path,verify):
    img=nib.load(path);p=img.dataobj; assert p.order=='F' and len(img.shape)==4
    src=path.read_bytes();size=struct.unpack('<I',src[-4:])[0]
    assert size==p.offset+np.prod(img.shape)*p.dtype.itemsize
    buf=np.empty(size,np.uint8);written=C.c_size_t();f,dec=loader()
    assert f(dec,src,len(src),buf.ctypes.data,size,C.byref(written))==0 and written.value==size
    a=np.ndarray((int(np.prod(img.shape[:3])),img.shape[-1]),dtype=p.dtype,buffer=buf,order='F',offset=p.offset)
    res=[]
    for idx,proj in maps(img.shape[:3],img.affine.astype('float64').tobytes()):
        # Positive constant scale and uniform offset cancel in each ROI Pearson correlation.
        ts=np.add.reduceat(a[idx,:]*proj.data[:,None],proj.indptr[:-1],axis=0)
        if verify:
            chk=proj@np.asarray(p[...,:4]).reshape(-1,4)
            np.testing.assert_allclose(ts[:,:4]*p.slope+p.inter,chk,atol=2e-5,rtol=2e-5)
        ts-=ts.mean(1,keepdims=True);n=np.linalg.norm(ts,axis=1)
        ok=np.isfinite(n)&(n>1e-10)
        ts=np.divide(ts,n[:,None],out=np.zeros_like(ts),where=ok[:,None]);res.append((ts@ts.T,np.logical_and.outer(ok,ok)))
    return res
def chunk(args):
    k,paths=args;dest=OUT/f'chunk{k:03}.npz'
    if dest.exists():return
    total=[np.zeros((n,n)) for n in (360,264)];cnt=[np.zeros_like(x,dtype=np.int32) for x in total]
    for pos,p in enumerate(paths):
        vals=one(p,pos==k==0)
        for j,(fc,ok) in enumerate(vals):total[j]+=np.where(ok,fc,0);cnt[j]+=ok
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,g=total[0],p=total[1],gc=cnt[0],pc=cnt[1])
    tmp.replace(dest)
def main():
    OUT.mkdir(exist_ok=True)
    ids={int(r['id']) for r in index() if r['dataset']=='ABIDE-I'}
    assert len(ids)==917
    folders=[Path('/data/data_repo/FC_dataset/ABIDE/raw/cpac/filt_global/func_preproc'),BASE/'glasser379_data_20261116/coverage/restored_bold']
    files={}
    for folder in folders:
        for p in folder.glob('*_func_preproc.nii.gz'):
            i=int(p.name.split('_func_preproc')[0].rsplit('_',1)[1])
            if i in ids:
                if i in files:assert p.name==files[i].name
                files[i]=p
    paths=[files[i] for i in sorted(files)];assert paths
    (OUT/'bold_ref_meta.json').write_text(json.dumps({'eligible':len(ids),'matched':len(paths),'restored':sum(f.parent==folders[1] for f in paths),'roster_path_fingerprint':hashlib.sha256('\n'.join(map(str,paths)).encode()).hexdigest()}))
    print('Matched',len(paths),flush=True)
    groups=[(i//8,paths[i:i+8]) for i in range(0,len(paths),8)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(chunk,groups):pass
    sums={}
    for k,_ in groups:
        with np.load(OUT/f'chunk{k:03}.npz') as z:
            for key in z.files:sums[key]=sums.get(key,0)+z[key]
    np.savez(OUT/'bold_group.npz',**sums)
if __name__=='__main__':main()
