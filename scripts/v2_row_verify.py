"""Independent check: scalar pairwise Pearson, ledger keys, summary reconstruction."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from v2_row_reference import OUT,BASE,index
D=Path('aggregate')
def table(n):return list(csv.DictReader((D/n).open(),delimiter='\t'))
def run():
    g=np.load(OUT/'group_means.npz');bb=np.load(OUT/'bold_group.npz')
    m=json.loads((OUT/'bold_ref_meta.json').read_text())['matched']
    by=table('all_rows.tsv'); summary=table('summary.tsv');rng=np.random.default_rng(111)
    assert len(summary)==15
    for z in summary:
        ds,a=z['dataset'],z['atlas'];key=f'{ds}/{a}';x=g[key+('/0' if ds=='ABIDE-I' else '')]
        if a in ('Glasser360','Power264'):
            k='g' if a=='Glasser360' else 'p';c=bb[k+'c'];ref=np.divide(bb[k],c,out=np.full(c.shape,np.nan),where=c>=m/2)
        else:ref=g['ABIDE-I/'+a+('/1' if ds=='ABIDE-I' else '')]
        rec=[r for r in by if r['dataset']==ds and r['atlas']==a];n=len(x)
        assert len(rec)==n
        same=[];hits=0
        for i,r in enumerate(rec):
            assert int(r['row'])==i+1
            good=lambda j:(np.arange(n)!=i)&(np.arange(n)!=j)&np.isfinite(ref[j])&np.isfinite(x[i])
            def pear(j):
                mask=good(j)
                if mask.sum()<np.ceil(.8*n) or np.var(x[i,mask])<1.e-15 or np.var(ref[j,mask])<1.e-15:return np.nan
                return np.corrcoef(x[i,mask],ref[j,mask])[0,1]
            val=pear(i);same.append(val)
            if np.isfinite(val):assert abs(float(r['same_r'])-val)<1e-9
            else:assert not r['same_r']
            if r['best']:
                j=int(r['best'])-1
                assert abs(float(r['best_r'])-pear(j))<1e-9
            hits+=int(r['hit']=='True')
        for i in set(rng.integers(n,size=2).tolist()+([4,9] if ds=='ADHD-200' else [])):
            r=rec[i];vv=np.array([pear(j) for j in range(n)])
            if np.isfinite(vv).any():assert int(r['best'])==np.nanargmax(vv)+1
        assert abs(np.nanmedian(same)-float(z['median_same_r']))<1.e-9 and hits==int(z['top1_hits'])
        assert (np.nanmedian(same)>=.7 and hits/n>=.9)==(z['decision']=='pass')
    ledger=BASE/'corpus_v2_reader_20261117/configs/coordinates'
    pw=list(csv.DictReader((ledger/'ABIDE_Power264.tsv').open(),delimiter='\t'));gl=list(csv.DictReader((ledger/'ABIDE_Glasser360.tsv').open(),delimiter='\t'))
    xyz=np.loadtxt('power_2011.csv',delimiter=',',skiprows=1)
    assert np.array_equal(xyz[:,0],np.arange(1,265)) and np.array_equal(xyz[:,1:],[[float(r[f'{k}_mm']) for k in 'xyz'] for r in pw])
    assert np.array_equal([int(v['label_key']) for v in gl],np.r_[1:181,201:381])
    ad=table('admission.tsv');assert len(ad)==25 and sum(int(r['views']) for r in ad)==13987
    assert {(r['dataset'],r['atlas'],int(r['row'])) for r in by if r['hit']=='False'}=={(r['dataset'],r['atlas'],int(r['row'])) for r in table('mismatches.tsv')}
    rc=json.loads((D/'receipt.json').read_text());rc['verification']='scalar same/best correlations for all rows, exhaustive ranks for sampled queries and ADHD rows 5/10; Power and MMP keys checked'
    rc['row_count']=len(by);rc['mismatch_count']=sum(r['hit']=='False' for r in by)
    rc['ref_template_sha256']=hashlib.sha256((BASE/'coordinates_templates_20261117/MMP_in_MNI_corr.nii.gz').read_bytes()).hexdigest()
    (D/'receipt.json').write_text(json.dumps(rc,indent=2)+'\n')
if __name__=='__main__':run()
