"""Read-only replay in new work folder; private sample receipt never leaves server."""
from pathlib import Path
import csv, json, re, hashlib,itertools
from collections import Counter,defaultdict
import numpy as np
import nibabel as nib
F=Path('/data2/project-user/neurostorm_2d/fc_foundation')
R=Path('/data/data_repo/FC_dataset/ADHD-200'); P=R/'fmri'; raw=P/'raw'
A={'Power264':'Power','AAL116':'AAL116','CC200':'CC200'}
S={'NI':'NeuroIMAGE','OHSU':'OHSU_preproc_filtfix','PKU':'Peking_preproc_filtfix'}
out=Path('aggregate');out.mkdir(exist_ok=True)
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tsv(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def save(n,rows):
    with (out/n).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def runkey(p):return re.search(r'session_\d+_rest_\d+',p.name)[0]
def diff(x,y):
    ok=np.isfinite(x)&np.isfinite(y);b=np.abs(x[ok]-y[ok]);tri=np.triu(ok,1)
    return dict(max_abs=float(b.max()),offdiag_max=float(np.max(np.abs(x[tri]-y[tri]))),edge_r=float(np.corrcoef(x[tri],y[tri])[0,1]),bad=int((~ok).sum()),equal=bool(np.array_equal(x,y)),row5_max=float(np.nanmax(np.abs(x[4]-y[4]))),row10_max=float(np.nanmax(np.abs(x[9]-y[9]))))
def calc(x):
    with np.errstate(divide='ignore',invalid='ignore'): c=np.corrcoef(x)
    np.fill_diagonal(c,0);return c
def main():
    sources=[];coord=[];coords={}
    for a,s in A.items():
        t=raw/(s+'VoxMNI.txt'); ledger=F/'corpus_v2_reader_20261117/configs/coordinates'/f'ABIDE_{a}.tsv'; labels=tsv(ledger)
        l=np.array([[float(r[k+'_mm']) for k in 'xyz'] for r in labels]);x=np.loadtxt(t);coords[a]=x;assert x.shape==l.shape
        for i,v in enumerate(x):
            eq=np.where(np.all(l==v,axis=1))[0];coord.append(dict(atlas=a,source_row=i+1,source_label='not_provided',x=v[0],y=v[1],z=v[2],ledger_same_row_label=labels[i]['label'],ledger_key=labels[i]['label_key'],ledger_x=l[i,0],ledger_y=l[i,1],ledger_z=l[i,2],distance_mm=np.linalg.norm(l[i]-v),exact_xyz_ledger_rows=';'.join(map(str,eq+1)) or 'none'))
        for f in [t,ledger,raw/f'calculate_TS_ADHD_{s}.py']:sources.append(dict(path=str(f),sha256=h(f)))
    f=P/'scripts/calculate_corr_ADHD_Power.py';sources.append(dict(path=str(f),sha256=h(f)));save('coordinates.tsv',coord)
    assert h(F/'corpus_v2_reader_20261117/cache/index.private.json')=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    ids={int(r['id']) for r in json.loads((F/'corpus_v2_reader_20261117/cache/index.private.json').read_text()) if r['dataset']=='ADHD-200'}
    assert len(ids)==543 and h(R/'meta/meta.csv')=='b160db1047b20613e581ca60e32918f6ac4b3848642ea5bc2102f73351089b70'
    meta={int(r['SCANDIR_ID']):r for r in csv.DictReader((R/'meta/meta.csv').open()) if int(r['SCANDIR_ID']) in ids}
    assert len(meta)==len(ids) and all('NYU' not in (r['SITE_NAME']+r['FILE_ID']).upper() for r in meta.values())
    def safe(p,i):
        assert i in ids and meta[i]['SITE_NAME']!='NYU' and p.resolve().is_relative_to(P.resolve()) and 'NYU' not in str(p.resolve()).upper()
        return p
    avail=defaultdict(Counter);selected=[];seen=Counter();replays=[];tsdev=[];private=[];sources_pp=set()
    def paths(i,a):
        r=meta[i];site=r['SITE_NAME']
        if site not in S:return []
        return sorted((raw/('Processed_ADHD_'+A[a])).glob(f'{S[site]}-{i:07d}_session_*_rest_*_power_TS.npy'))
    for site,quota in [('NI',6),('OHSU',7),('PKU',7)]:
        eligible=[]
        for i in sorted(ids):
            if meta[i]['SITE_NAME']!=site:continue
            ts=paths(i,'Power264');alias=meta[i]['FILE_ID'];merged=list((P/'processed').glob(alias+'_session*.npy'))
            assert len(merged)==1
            if any(runkey(t)==runkey(merged[0]) for t in ts):eligible.append(i)
        # Draw without any imaging-value inspection; independent deterministic site strata.
        selected+=list(map(int,np.random.default_rng(13).choice(eligible,quota,replace=False)))
    for i in ids:
        for a in A:
            pp=paths(i,a);avail[(meta[i]['SITE_NAME'],a)]['people']+=bool(pp);avail[(meta[i]['SITE_NAME'],a)]['runs']+=len(pp)
    save('availability.tsv',[dict(site=site,atlas=a,eligible=sum(r['SITE_NAME']==site for r in meta.values()),people=c['people'],runs=c['runs']) for (site,a),c in sorted(avail.items())])
    for i in selected:
        r=meta[i];site=r['SITE_NAME'];alias=r['FILE_ID'];assert r['SITE_NAME'] in S
        dst=safe(next((P/'processed').glob(alias+'_session*.npy')),i);target=np.load(dst);key=runkey(dst)
        per=paths(i,'Power264');arrays={runkey(p):np.load(safe(p,i)) for p in per};x=arrays[key]
        oldp=safe(P/'processed_corr_mat'/f'{alias}_{key}_power.npy',i);old=np.load(oldp)
        y=calc(x);ds=diff(y,target);ds0=diff(y,old);dso=diff(old,target)
        stack=np.stack([calc(z) for z in arrays.values()]);joined=calc(np.concatenate(list(arrays.values()),axis=1))
        dmean=diff(stack.mean(0),target);dcat=diff(joined,target)
        replays.append(dict(site=site,runs=len(arrays),diag_min=float(target.diagonal().min()),diag_max=float(target.diagonal().max()),**ds,rawcorr_diag1_abs= float(np.nanmax(np.abs(np.corrcoef(x)-target))),run_max=ds0['max_abs'],old_to_final=dso['max_abs'],mean_run_max=dmean['max_abs'],concat_max=dcat['max_abs']))
        private.append(dict(id=i,merged=str(dst),time_series=str(next(p for p in per if runkey(p)==key)),sha_fc=h(dst)))
        imgfile=safe(raw/S[site]/f'{i:07d}'/f'sfnwmrda{i:07d}_{key}.nii.gz',i);img=nib.load(imgfile);vol=np.asarray(img.dataobj)
        scr=imgfile.parent/'preproc.sh'
        if scr.exists():sources_pp.add((site,h(scr)))
        offsets=np.array([q for q in itertools.product(range(-2,3),repeat=3) if sum(j*j for j in q)<=6.25])
        for a,xyz in coords.items():
            centers=np.rint(nib.affines.apply_affine(np.linalg.inv(img.affine),xyz)).astype(int)
            ts=np.load(safe(next(p for p in paths(i,a) if runkey(p)==key),i));rr=np.zeros(ts.shape)
            for k,v in enumerate(centers):
                pts=v+offsets;pts=pts[((pts>=0)&(pts<np.array(vol.shape[:3]))).all(1)]
                tmp=vol[tuple(pts.T)].astype(float);tmp=tmp[np.any(tmp!=0,axis=1)]
                if len(tmp):rr[k]=tmp.mean(0)
            tsdev.append(dict(site=site,atlas=a,max_abs=float(np.nanmax(np.abs(rr-ts))),bad=int((~np.isfinite(rr-ts)).sum()),row5_max=float(np.nanmax(np.abs(rr[4]-ts[4]))),row10_max=float(np.nanmax(np.abs(rr[9]-ts[9]))),voxel_mm=list(map(float,img.header.get_zooms()[:3]))))
    Path('sample.private.json').write_text(json.dumps(private))
    Path('replay.private.json').write_text(json.dumps([replays,tsdev]))
    (out/'aggregate.json').write_text(json.dumps(dict(n=len(selected),selection='NI 6, OHSU 7, PKU 7; sorted eligible IDs per stratum; numpy default_rng(13) per site',sampling_sha=h(Path('sample.private.json')),site_counts=dict(Counter(r['site'] for r in replays)),runs_distribution=dict(Counter(r['runs'] for r in replays)),
    comparisons={k:[float(min(r[k] for r in replays)),float(np.median([r[k] for r in replays])),float(max(r[k] for r in replays))] for k in replays[0] if k not in ('site','runs')},
    exact=sum(r['equal'] for r in replays),tol_1e5=sum(r['bad']==0 and r['max_abs']<=1e-5 for r in replays),bold_replay={a:{'n':len(ls),'worst_abs':max(r['max_abs'] for r in ls),'bad':sum(r['bad'] for r in ls),'row5_worst_abs':max(r['row5_max'] for r in ls),'row10_worst_abs':max(r['row10_max'] for r in ls),'voxel_sizes':sorted(set(tuple(r['voxel_mm']) for r in ls))} for a in A for ls in [[r for r in tsdev if r['atlas']==a]]},preproc_script_hashes=sorted(sources_pp)),indent=2)+'\n')
    save('source_files.tsv',sources)
if __name__=='__main__':main()
