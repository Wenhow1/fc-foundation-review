from pathlib import Path
import json,csv,numpy as np,sys
from sklearn.metrics import roc_auc_score
root=Path('/root/autodl-tmp/fc/runs/task38')
def scores(a):
    d=root/a;h=json.loads((d/'epochs.json').read_text())['history']
    retrieval=list(csv.DictReader((d/'shared/reports/retrieval.tsv').open(),delimiter='\t'))
    probes={p.stem.split('.')[0]:dict(np.load(p)) for p in (d/'probes').glob('*.private.npz')}
    assert len(probes)==5 and len(h)==10
    return np.mean([float(r['top1']) for r in retrieval if r['model']=='ckpt1']),np.mean([r['hcp']['E'][1] for r in h[-3:]]),probes
def compare(a,b):
    at,ar,ap=scores(a);bt,br,bp=scores(b);ds={}
    for k,x in ap.items():
        y=bp[k];assert np.array_equal(x['keys'],y['keys']) and np.array_equal(x['y'],y['y']);label=x['y']
        def delta(i):return roc_auc_score(label[i],x['p'][i])-roc_auc_score(label[i],y['p'][i])
        rng=np.random.default_rng(24);ix=np.arange(len(label));bag=[]
        while len(bag)<2000:
            z=rng.choice(ix,len(ix),replace=True)
            if len(np.unique(label[z]))==2:bag.append(delta(z))
        ds[k]=[delta(ix),*np.percentile(bag,[2.5,97.5])]
    return dict(top1_gain=float(at-bt),REST2_pp=float(ar-br),AUROC=ds,mean_gain=float(np.mean([v[0] for v in ds.values()])),positive_CI=sum(int(v[1]>0) for v in ds.values()))
if __name__=='__main__':
    a,b=sys.argv[1:];r=compare(a,b)
    alignment=json.loads((root/a/('heldout_vs_'+b+'.json')).read_text())
    assert alignment['revision']==1
    r['heldout_alignment']=alignment
    r['seen_pair_top1_gain_descriptive']=r.pop('top1_gain')
    r['pass123']=bool(alignment['paired']['pooled'][1]>0 and r['mean_gain']>=0 and r['positive_CI']>=2 and r['REST2_pp']>=-.5)
    p=root/a/('comparison_'+b+'.json');p.write_text(json.dumps(r,indent=2))
