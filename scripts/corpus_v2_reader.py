"""Create and read private participant caches from the signed first-batch allowlist."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.io import loadmat

SIZES={'AAL116':116,'CC200':200,'Glasser360':360,'Power264':264,'BN246':246,
       'Glasser379':379,'Schaefer116':116,'Schaefer416':416,'Gordon349':349}
EDGES=np.linspace(-1,1,201)
ABS_EDGES=np.linspace(0,1,101)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tsv(p):
    with p.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))


@lru_cache(maxsize=5000)
def old_hcp_frames(path,person,atlas):
    folder=Path(path).parent.parent
    pattern='AAL' if atlas=='AAL116' else 'Power'
    src=folder/('corr_mat_aal' if atlas=='AAL116' else 'corr_mat_power')
    runs=sorted(src.glob(f'{pattern}_{person}_rfMRI_REST*.npy'))
    lengths=[]
    for run in runs:
        suffix=run.stem.split('_rfMRI_',1)[1]
        ts=folder/'ts_aal'/f'AAL_{person}_rfMRI_{suffix}_TS.npy'
        if not ts.is_file():return None
        shape=np.load(ts,mmap_mode='r',allow_pickle=False).shape
        if len(shape)!=2 or 116 not in shape:return None
        lengths.append(shape[1] if shape[0]==116 else shape[0])
    return min(lengths,default=None)


def timing(row):
    f=row['frames']; tr=row['TR_s'].split()
    try:trs=set(float(x) for x in tr[0].split('|'))
    except (ValueError,IndexError):trs=set()
    if len(trs)!=1 or not all(.4<=x<=4 for x in trs):
        return 'TR_unresolved_or_extreme',None,''
    n=int(f.split()[0].split('/')[0]) if f else None
    evidence=f.partition(' ')[2] or 'matched source'
    if n is None and row['dataset']=='HCP-YA':
        n=old_hcp_frames(row['path'],row['person_id'],row['atlas'])
        evidence='same-person same-run lower bound'
    if n is None:return 'duration_unresolved',None,''
    seconds=n*next(iter(trs))
    return ('short_under_180s' if seconds<180 else 'keep'),seconds,evidence


def admit(row):
    if row['dataset']=='ABIDE-I' and row['external_qc']=='public_functional_any_fail=True':
        return 'ABIDE_any_fail',None,''
    if row['dataset']=='ADNI2' and row['frames']=='8':
        return 'ADNI_8_frames',None,''
    return timing(row)


@lru_cache(maxsize=32)
def ledger(path):
    rows=tsv(Path(path)); n=len(rows)
    assert [int(r['fc_row']) for r in rows]==list(range(1,n+1))
    xyz=np.asarray([[float(r[k+'_mm']) for k in 'xyz'] for r in rows],np.float32)/100
    assert np.isfinite(xyz).all()
    return xyz,np.array([(r.get('label') or r['mask_file']) for r in rows])


@lru_cache(maxsize=4)
def bank(path):
    return np.load(path,allow_pickle=False,mmap_mode='r')


def coordinate_path(coord_root, table):
    table=Path(table)
    if table.is_absolute() or '..' in table.parts:
        raise ValueError(f'Expected a repository-relative coordinate table: {table}')
    return coord_root/table if len(table.parts)==1 else coord_root.parent.parent/table


@lru_cache(maxsize=32)
def valid_rows(path):
    return np.array([r.get('coordinate_valid','1')=='1' for r in tsv(path)],dtype=bool)


def fisher_pool_timeseries(row, n):
    paths=[Path(p) for p in json.loads(row['locator'])]
    assert paths and len(paths)==len(set(paths)) and str(paths[0])==row['path']
    total=np.zeros((n,n),np.float64)
    for p in paths:
        ts=np.load(p,allow_pickle=False)
        assert ts.ndim==2 and ts.shape[0]==n and np.isfinite(ts).all() and (np.ptp(ts,axis=1)>0).all()
        r=np.corrcoef(ts)
        if len(paths)==1:
            return r.astype(np.float32)
        total+=np.arctanh(np.clip(r,-1+1e-15,1-1e-15))
    return np.tanh(total/len(paths)).astype(np.float32)


def load_view(row,coord_root):
    atlas=row['atlas']
    path=Path(row['path'])
    prefix={'HCP-Aging':'A02','HCP-YA':'A01'}[row['dataset']] if row['source']=='Tijhuis' else 'ABIDE'
    coordinate_table=row.get('coordinate_table') or f'{prefix}_{atlas}.tsv'
    xyz,names=ledger(str(coordinate_path(coord_root,coordinate_table)))
    n=len(xyz)
    if atlas in SIZES:
        assert n==SIZES[atlas]
    if row['format']=='ROI timeseries':a=fisher_pool_timeseries(row,n)
    elif path.name.endswith('.pconn.nii'):
        im=nib.load(path)
        for dim in (0,1):np.testing.assert_array_equal(im.header.get_axis(dim).name,names)
        a=np.asarray(im.dataobj)
    elif path.suffix=='.mat':a=loadmat(path,variable_names=[row['locator']])[row['locator']]
    elif path.suffix=='.csv':a=np.loadtxt(path,delimiter=',')
    elif row['locator']:a=bank(str(path))[int(row['locator'])]
    else:a=np.load(path,allow_pickle=False)
    if row['format'].startswith('Fisher z'):
        assert np.isfinite(a).all()
        correlations=np.tanh(a.astype(np.float64))
        if correlations.shape==(n,n):
            fc=correlations.astype(np.float32)
        else:
            assert correlations.shape==(n*(n-1)//2,)
            pairs=np.triu_indices(n,1)
            fc=np.eye(n,dtype=np.float32)
            fc[pairs]=fc[pairs[::-1]]=correlations
    else:
        assert row['format'] in ('Pearson r','ROI timeseries')
        fc=np.array(a,dtype=np.float32,copy=True)
    assert fc.shape==(n,n) and np.isfinite(fc).all()
    assert np.max(np.abs(fc))<1.000011 and np.max(np.abs(fc-fc.T))<=1e-5
    fc=np.clip((fc+fc.T)*.5,-1,1);np.fill_diagonal(fc,1.)
    valid=valid_rows(coordinate_path(coord_root,coordinate_table)).copy()
    if atlas=='Power264' and (not row.get('coordinate_table') or row['dataset']=='ABIDE-I'):
        valid[[4,9]]=False
    return fc,xyz,valid


class PersonDataset:
    """One item per person; cache files keep every admitted view of that person."""
    def __init__(self,root,split=None):
        self.root=Path(root).resolve()
        rows=json.loads((self.root/'index.private.json').read_text())
        if split not in (None,'all','train','validation'):
            raise ValueError(f'Unknown partition: {split}')
        partitioned=bool(rows and 'split' in rows[0])
        if split is None:
            split='train' if partitioned else 'all'
        if split!='all' and not partitioned:
            raise ValueError('This cache has no participant partitions')
        self.index=rows if split=='all' else [r for r in rows if r['split']==split]

    def __len__(self):return len(self.index)

    def __getitem__(self,index):
        row=self.index[index]
        with np.load(self.root/row['cache'],allow_pickle=False) as f:
            return [(a,f['fc_'+a],f['xyz_'+a],f['valid_'+a]) for a in row['atlases']]


def build(source,coords,dest,receipt_path):
    receipt=json.loads(receipt_path.read_text())
    assert all(receipt['holdout_intersections'][k]==0 for k in ('ABIDE-II_210','ADHD_216','HCP_validation','HCP_test'))
    for name in ('views','people'):
        file=source/f'{name}.private.tsv'
        assert sha(file)==receipt['sha256']['corpus/'+file.name]
    people={(r['dataset'],r['person_id']) for r in tsv(source/'people.private.tsv')}
    rows=tsv(source/'views.private.tsv')
    assert len(people)==3913 and len(rows)==len({(r['dataset'],r['person_id'],r['atlas']) for r in rows})==14230
    assert people=={(r['dataset'],r['person_id']) for r in rows}
    rules=['ABIDE_any_fail','ADNI_8_frames','TR_unresolved_or_extreme','duration_unresolved','short_under_180s']
    kept=defaultdict(list);exclude=defaultdict(list)
    for r in rows:
        k=(r['dataset'],r['person_id']);reason,seconds,evidence=admit(r)
        if reason=='keep':kept[k].append((r,seconds,evidence))
        else:exclude[reason].append(k)
    remaining=Counter((r['dataset'],r['person_id']) for r in rows)
    attrition={}
    for rule in rules:
        before=len(+remaining);remaining.subtract(exclude[rule])
        attrition[rule]={'views_removed':len(exclude[rule]),'people_removed':before-len(+remaining)}
    assert set(+remaining)==set(kept)
    dest.mkdir(exist_ok=True,parents=True);(dest/'people').mkdir(exist_ok=True)
    index=[];hist={};evidence_counts=Counter()
    for j,(k,views) in enumerate(sorted(kept.items())):
        payload={};atlases=[];durations={}
        for r,seconds,evidence in views:
            a=r['atlas'];fc,xyz,valid=load_view(r,coords)
            payload.update({'fc_'+a:fc,'xyz_'+a:xyz,'valid_'+a:valid})
            atlases.append(a);durations[a]=[seconds,evidence];evidence_counts[evidence]+=1
            key='/'.join((k[0],a))
            if key not in hist:hist[key]={'r':np.zeros(200,np.int64),'abs_r':np.zeros(100,np.int64),'sum':0.,'sum_abs':0.,'n':0,'edges':0}
            h=hist[key];v=fc[np.triu_indices(len(fc),1)].astype(np.float64)
            h['r']+=np.histogram(v,EDGES)[0];h['abs_r']+=np.histogram(abs(v),ABS_EDGES)[0]
            h['sum']+=v.sum();h['sum_abs']+=abs(v).sum();h['n']+=1;h['edges']+=len(v)
        name=f'people/{j:05}.npz'
        tmp=dest/(name+'.tmp');path=dest/name
        with tmp.open('wb') as f:np.savez(f,**payload)
        tmp.replace(path)
        index.append({'dataset':k[0],'id':k[1],'atlases':atlases,'duration':durations,'cache':name,'sha256':sha(path)})
    (dest/'index.private.json').write_text(json.dumps(index))
    for h in hist.values():
        for col in ('r','abs_r'):
            assert h[col].sum()==h['edges'];h[col]=h[col].tolist()
        h['mean_r']=h.pop('sum')/h['edges'];h['mean_abs_r']=h.pop('sum_abs')/h['edges']
    info={'input_people':3913,'input_views':14230,'attrition':attrition,'people':len(index),'views':sum(x['n'] for x in hist.values()),
          'view_count_distribution':dict(sorted(Counter(len(x['atlases']) for x in index).items())),
          'evidence':dict(evidence_counts),'histograms':hist,'cache_index_sha256':sha(dest/'index.private.json')}
    (dest/'summary.json').write_text(json.dumps(info,indent=2))
    print({k:v for k,v in info.items() if k!='histograms'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','coords','dest','receipt'):p.add_argument(name,type=Path)
    a=p.parse_args();build(a.source,a.coords,a.dest,a.receipt)
