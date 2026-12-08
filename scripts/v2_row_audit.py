"""Read-only group FC fingerprints. Only atlas-level row summaries leave the server."""
import csv, hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from v2_row_reference import index,CACHE,OUT
D=Path('aggregate');D.mkdir(exist_ok=True)
N={'AAL116':116,'CC200':200,'Power264':264,'Glasser360':360}
def dump(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def means():
    rows=index();out={};cnt=Counter();half=Counter()
    for r in sorted(rows,key=lambda r:(r['dataset'],r['id'].zfill(15))):
        name=r['dataset'];ats=[a for a in r['atlases'] if a in N]
        if not ats:continue
        p=CACHE/r['cache'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        with np.load(p) as z:
            for a in ats:
                v=z['fc_'+a];assert v.shape==(N[a],N[a]) and np.isfinite(v).all()
                keys=[f'{name}/{a}']
                if name=='ABIDE-I' or name=='ADHD-200':
                    keys.append(keys[0]+f'/{half[name,a]%2}');half[name,a]+=1
                for k in keys:
                    if k not in out:out[k]=np.zeros(v.shape,np.float64)
                    out[k]+=v;cnt[k]+=1
    np.savez(OUT/'group_means.npz',**{k:v/cnt[k] for k,v in out.items()})
    (OUT/'counts.json').write_text(json.dumps(cnt))
def corr(x,y,skip=()):
    x=x.copy();y=y.copy();n=len(x);np.fill_diagonal(x,np.nan);np.fill_diagonal(y,np.nan)
    for a in (x,y):a[:,list(skip)]=np.nan
    v=np.isfinite(x).astype(float);w=np.isfinite(y).astype(float)
    x=np.nan_to_num(x);y=np.nan_to_num(y);cnt=v@w.T;den=np.maximum(cnt,1)
    sx=x@w.T;sy=v@y.T
    vx=(x*x)@w.T-sx*sx/den;vy=v@(y*y).T-sy*sy/den
    ok=(cnt>=np.ceil(.8*n))&(vx>1e-12)&(vy>1e-12)
    return np.divide(x@y.T-sx*sy/den,np.sqrt(np.maximum(vx,0)*np.maximum(vy,0)),out=np.full(x.shape,np.nan),where=ok)
def values(a,i):
    v=a[i];idx=np.flatnonzero(np.isfinite(v));order=idx[np.argsort(-v[idx],kind='stable')]
    if not len(order):return dict(same_r=None,best=None,best_r=None,second=None,second_r=None,margin=None,own_rank=None,hit=False,tied=False)
    j=order[0];k=order[1] if len(order)>1 else None
    tie=k is not None and v[j]-v[k]<=1e-10
    return dict(same_r=v[i] if np.isfinite(v[i]) else None,best=int(j+1),best_r=v[j],second=None if k is None else int(k+1),
                second_r=None if k is None else v[k],margin=None if k is None else v[j]-v[k],own_rank=1+int(np.sum(v>v[i]+1e-10)) if np.isfinite(v[i]) else None,hit=bool(j==i and not tie),tied=bool(tie))
def run():
    g=np.load(OUT/'group_means.npz');b=np.load(OUT/'bold_group.npz');c=json.loads((OUT/'counts.json').read_text())
    meta=json.loads((OUT/'bold_ref_meta.json').read_text())
    refs={};refn={};support=[]
    for a,key in [('Power264','p'),('Glasser360','g')]:
        nn=b[key+'c'];refs[a]=np.divide(b[key],nn,out=np.full(nn.shape,np.nan),where=nn>=meta['matched']/2)
        refn[a]=meta['matched']
        for i in range(len(nn)):support.append(dict(atlas=a,row=i+1,valid_people=int(nn[i,i]),reference_people=refn[a]))
    by=[];summary=[];extra=[]
    for name in sorted(k for k in g.files if k.count('/')==1):
        ds,a=name.split('/');ism=ds=='ABIDE-I';isbold=a in refs
        ref=refs[a] if isbold else g['ABIDE-I/'+a+('/1' if ism else '')]
        x=g[name+'/0'] if ism else g[name];nr=refn[a] if isbold else c['ABIDE-I/'+a+('/1' if ism else '')]
        v=corr(x,ref);rr=[dict(dataset=ds,atlas=a,row=i+1,**values(v,i)) for i in range(len(v))]
        by+=rr;med=float(np.nanmedian(v.diagonal()));frac=sum(r['hit'] for r in rr)/len(v)
        summary.append(dict(dataset=ds,atlas=a,available_people=c[name],query_people=c[name+('/0' if ism else '')],reference_people=nr,
                source='local_from_PCP_BOLD_filt_global' if isbold else 'official_PCP_ROI_filt_noglobal',median_same_r=med,top1_hits=sum(r['hit'] for r in rr),total_rows=len(v),top1_fraction=frac,
                decision='pass' if med>=.7 and frac>=.9 else 'hold',mismatch_rows=','.join(str(r['row']) for r in rr if not r['hit']) or 'none'))
        if ds=='ADHD-200' and a=='Power264':
            for sample,xx in [('all',x),('half0',g[name+'/0']),('half1',g[name+'/1'])]:
                for mode,skip in [('primary',()),('omit_5_10',(4,9))]:
                    vv=corr(xx,ref,skip)
                    for i,j in [(4,9),(9,4)]:
                        extra.append(dict(sample=sample,mode=mode,row=i+1,alternative_row=j+1,alternative_r=vv[i,j],**values(vv,i)))
    dump('summary.tsv',summary);dump('all_rows.tsv',by);dump('mismatches.tsv',[r for r in by if not r['hit']]);dump('adhd_power.tsv',extra);dump('reference_coverage.tsv',support)
    rows=index();counts=Counter((r['dataset'],a) for r in rows for a in r['atlases'])
    allow={(r['dataset'],r['atlas']) for r in summary if r['decision']=='pass'}|{k for k in counts if k[1] not in N}
    assert len(counts)==25 and len(summary)==15
    dump('admission.tsv',[dict(dataset=ds,atlas=a,views=nn,decision=('labels_verified' if a not in N else 'fingerprint_pass') if (ds,a) in allow else 'hold_coordinate_arm') for (ds,a),nn in sorted(counts.items())])
    meta.update(eligible_views=sum(counts[k] for k in allow),eligible_people=sum(any((r['dataset'],a) in allow for a in r['atlases']) for r in rows),index_views=13987,index_people=len(rows))
    (D/'receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='means':means()
    else:run()
