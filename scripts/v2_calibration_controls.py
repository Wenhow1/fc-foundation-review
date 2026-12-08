"""Controls only; no reads of external target matrices or target results."""
import csv,hashlib,io,json,subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from v2_row_audit import corr,values
from v2_row_reference import BASE,CACHE,index
OUT=Path('aggregate');OUT.mkdir(exist_ok=True)
OLD=BASE/'v2_rows_20261118/work'
LED=BASE/'corpus_v2_reader_20261117/configs/coordinates'
def table(p):
    return list(csv.DictReader(p.open(),delimiter='\t'))
def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def geo(prefix,a):
    rows=table(LED/f'{prefix}_{a}.tsv');assert [int(r['fc_row']) for r in rows]==list(range(1,len(rows)+1))
    return [r['label'] for r in rows],np.array([[float(r[f'{c}_mm']) for c in 'xyz'] for r in rows])
def align(x,src,dst):
    assert len(set(src))==len(src) and set(src)==set(dst) and len(src)==len(dst)
    ix=[src.index(k) for k in dst];return x[np.ix_(ix,ix)]
def measure(x,y,coords):
    v=corr(x,y);rows=[dict(row=i+1,**values(v,i)) for i in range(len(v))]
    return metrics(rows,coords),rows
def metrics(rows,coords):
    n=len(rows);ranks=[int(r['own_rank']) for r in rows if r['own_rank'] not in ('',None)]
    hit=lambda r:r['hit'] in (True,'True')
    ds=[]
    for i,r in enumerate(rows):
        assert i+1==int(r['row'])
        r['distance_mm']=None
        if r['best'] and r['tied'] not in (True,'True'):
            r['distance_mm']=float(np.linalg.norm(coords[i]-coords[int(r['best'])-1]))
            if not hit(r) and np.isfinite(r['distance_mm']):ds.append(r['distance_mm'])
    h=sum(map(hit,rows));d=np.array(ds);far=int(sum(d>15));un=n-h-len(ds)
    q=lambda z,p:float(np.quantile(z,p)) if len(z) else None
    return dict(rows=n,median_r=q([float(r['same_r']) for r in rows if r['same_r'] not in (None,'')],.5),hits=h,top1=h/n,rank_n=len(ranks),rank_median=q(ranks,.5),rank_p90=q(ranks,.9),rank_max=max(ranks) if ranks else None,
                rank1=sum(i==1 for i in ranks),rank2_5=sum(2<=i<=5 for i in ranks),rank6_10=sum(6<=i<=10 for i in ranks),rank11_20=sum(11<=i<=20 for i in ranks),rank21plus=sum(i>20 for i in ranks),
                rank_missing=n-len(ranks),top5_fraction=sum(i<=5 for i in ranks)/n,mismatch=n-h,dist_n=len(ds),dist_median=q(ds,.5),dist_p90=q(ds,.9),dist_max=q(ds,1),adjacent_mismatch_frac=(1-far/len(ds) if ds else None),
                far_or_unknown_frac=(far+un)/n,unknown_best_dist=un)
def meanhcp(rows):
    atl=['Schaefer116','Glasser379','BN246'];name={'HCP-YA':'A01','HCP-Aging':'A02'}
    sums={};ct=Counter()
    for r in rows:
        if r['dataset'] not in name:continue
        aa=[a for a in atl if a in r['atlases']]
        if not aa:continue
        p=CACHE/r['cache']; assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with np.load(p) as z:
            for a in aa:
                k=(name[r['dataset']],a);x=z['fc_'+a]
                if k not in sums:sums[k]=np.zeros_like(x,dtype=float)
                sums[k]+=x;ct[k]+=1
    assert all(ct[t,a]==n for t,n in [('A01',1088),('A02',580)] for a in atl)
    return {k:v/ct[k] for k,v in sums.items()}
def pcp(rows):
    train={int(r['id']) for r in rows if r['dataset']=='ABIDE-I' and {'AAL116','CC200'}<=set(r['atlases'])}
    old=BASE/'wm_maps_subcortical_20261117/private/ref'
    keys=sorted(p.name.split('_filt_')[0] for p in old.glob('*_filt_global.1D') if int(p.name.split('_filt_')[0].rsplit('_',1)[1]) in train)
    assert len(keys)==19
    raw=Path('pcp.private');raw.mkdir(exist_ok=True)
    def get(job):
        k,a,s=job;tag={'AAL116':'aal','CC200':'cc200'}[a]
        dest=raw/f'{k}_{tag}_{s}.1D'
        url=f'https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/cpac/{s}/rois_{tag}/{k}_rois_{tag}.1D'
        if not dest.exists():
            temp=dest.with_suffix('.tmp')
            subprocess.run(['curl','--fail','--silent','--show-error','--retry','3','--max-time','100',url,'-o',str(temp)],check=True);temp.replace(dest)
        content=dest.read_bytes()
        if a=='AAL116':assert content==(old/f'{k}_{s}.1D').read_bytes()
        head=np.array([int(k.lstrip('#')) for k in content.splitlines()[0].decode().split()])
        order=np.argsort(head);expected=[int(r['label_key']) for r in table(LED/f'ABIDE_{a}.tsv')]
        assert np.array_equal(head[order],expected)
        data=np.loadtxt(io.BytesIO(content)).T[order];return job,data,hashlib.sha256(content).hexdigest()
    variants=['filt_global','filt_noglobal'];jobs=[(k,a,s) for k in keys for a in ['AAL116','CC200'] for s in variants]
    data={};hashes={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for job,x,h in pool.map(get,jobs):data[job]=x;hashes['/'.join(job)]=h
    Path('pcp.private/manifest.json').write_text(json.dumps(hashes,sort_keys=True))
    ret={}
    for a in ['AAL116','CC200']:
        sums=[0,0];cnt=0
        for k in keys:
            ts=[data[k,a,s] for s in variants];assert ts[0].shape==ts[1].shape
            good=np.logical_and.reduce([np.isfinite(t).all(1)&(np.nanstd(t,axis=1)>1e-10) for t in ts])
            ok=np.outer(good,good);cnt=cnt+ok.astype(int)
            for j,t in enumerate(ts):
                zz=np.zeros(ok.shape);zz[np.ix_(good,good)]=np.corrcoef(t[good]);sums[j]=sums[j]+zz
        ret[a]=[np.divide(t,cnt,out=np.full(cnt.shape,np.nan),where=cnt>=len(keys)/2) for t in sums]
    return ret
def main():
    rows=index();pos=[];neg=[];detail=[]
    def record(name,x,y,coords,nq,nr):
        z,rr=measure(x,y,coords);pos.append(dict(control=name,nq=nq,nr=nr,**z))
        detail.extend(dict(control=name,**r) for r in rr)
    for a,(x,y) in pcp(rows).items():record(f'PCP_GSR_{a}',x,y,geo('ABIDE',a)[1],19,19)
    h=meanhcp(rows)
    for a in ['Schaefer116','Glasser379','BN246']:
        l,_=geo('A01',a);r,xyz=geo('A02',a)
        record(f'YA_to_Aging_{a}',align(h['A01',a],l,r),h['A02',a],xyz,1088,580)
    with np.load(OLD/'bold_group.npz') as b:
        cnt=b['gc'];assert json.loads((OLD/'bold_ref_meta.json').read_text())['matched']==787
        ref=np.divide(b['g'],cnt,out=np.full(cnt.shape,np.nan),where=cnt>=787/2)
    dst,xyz=geo('ABIDE','Glasser360')
    for tag,n in [('A01',1088),('A02',580)]:
        lab,_=geo(tag,'Glasser379');record(f'{tag}_to_ABIDE_Glasser360',align(h[tag,'Glasser379'][:360,:360],lab[:360],dst),ref,xyz,n,787)
    # Only the passed ABIDE-I half-split is read for the artificial permutations.
    with np.load(OLD/'group_means.npz') as g:x,y=g['ABIDE-I/AAL116/0'],g['ABIDE-I/AAL116/1']
    _,xyz=geo('ABIDE','AAL116');record('ABIDE_AAL_half_baseline',x,y,xyz,459,458)
    for frac in (.05,.2):
        for seed in range(11,75):
            rng=np.random.default_rng(seed);n=len(x);k=round(frac*n);sel=np.sort(rng.choice(n,k,replace=False))
            while True:
                pp=rng.permutation(sel)
                if all(pp!=sel):break
            ix=np.arange(n);ix[sel]=pp
            z,rr=measure(x[np.ix_(ix,ix)],y,xyz)
            neg.append(dict(fraction=frac,seed=seed,planted=k,detected=sum(not rr[i]['hit'] for i in sel),correct_destination=sum(rr[i]['best']==ix[i]+1 for i in sel),unmoved_wrong=sum(not rr[i]['hit'] for i in set(range(n))-set(sel)),**z))
    write(OUT/'positive.tsv',pos);write(OUT/'permutations.tsv',neg);write(OUT/'positive_rows.tsv',detail)
if __name__=='__main__':main()
