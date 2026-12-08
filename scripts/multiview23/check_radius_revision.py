"""Compare the actual released arrays to the pre-revision matrices, including paired permutations."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

SCALES=('Yeo7_strict','Yeo17_strict','CAB12','Block96','Schaefer100')
TARGET={d+'/'+a for d in ('ADNI2','COBRE','SZ_UCLA') for a in ('Power264','AAL116sphere')}
def read(p):return json.loads(p.read_text())
def check(previous,current):
    rows=[]
    for suffix,scales in [('matrices',SCALES[:4]),('fine_scale/matrices',SCALES[4:])]:
        old,new=[d/suffix for d in (previous,current)]
        i,j=[read(d/'index.json') for d in (old,new)]
        assert set(i)==set(j) and len(j)==26
        coverage={(x['cell'],x['scale']):x for x in csv.DictReader((new/'coverage.tsv').open(),delimiter='\t')}
        for cell,entry in j.items():
            path=new/entry['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
            with np.load(old/i[cell]['file'],allow_pickle=False) as o,np.load(path,allow_pickle=False) as n:
                for scale in scales:
                    a,b=o[scale],n[scale];assert a.shape==b.shape and np.isfinite(b).all() and (b>=0).all() and (b.sum(1)<=1.000001).all()
                    changed=cell in TARGET
                    if changed:
                        assert i[cell]['file'].endswith('-3mm.npz') and entry['file'].endswith('-4mm.npz')
                        assert not np.array_equal(a,b)
                        perm=n[scale+'_perm'];rand=n[scale+'_random']
                        assert np.array_equal(np.sort(perm),np.arange(len(b))) and np.array_equal(rand,b[perm])
                        if scale+'_perm' in o:assert np.array_equal(perm,o[scale+'_perm'])
                        else:
                            salt=int.from_bytes(hashlib.sha256(('sphere-'+cell.split('/')[1]+'|'+scale).encode()).digest()[:4],'little')
                            expected=np.random.default_rng(np.random.SeedSequence([11,salt])).permutation(len(b))
                            np.testing.assert_array_equal(perm,expected)
                        np.testing.assert_allclose(b.sum(0,dtype=float),rand.sum(0,dtype=float),rtol=0,atol=1e-10)
                        assert j['ADHD-200/'+cell.split('/')[1]]['sha256']==entry['sha256']
                    else:
                        for name in o.files:np.testing.assert_array_equal(o[name],n[name])
                    c=coverage[cell,scale]
                    count=int((b.sum(1)>0).sum())
                    assert int(c['nonzero'])==count and abs(float(c['fraction'])-count/len(b))<1e-10
                    assert abs(float(c['mean_max'])-b.max(1).mean(dtype=float))<1e-6
                    rows.append(dict(cell=cell,scale=scale,revised=changed,N=len(b),nonzero=count,fraction=count/len(b),
                                     old_mean_max=float(a.max(1).mean(dtype=float)),mean_max=float(b.max(1).mean(dtype=float)),
                                     mean_row_L1=float(np.abs(b-a).sum(1).mean(dtype=float))))
    assert len(rows)==130 and sum(r['revised'] for r in rows)==30
    with (current/'geometry_audit.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':
    root=Path('reports/multiview_v1');check(root,root/'radius10')
