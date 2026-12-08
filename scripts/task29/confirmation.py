"""Same person-cluster ratio-of-means bootstrap as task 22, also for the seed-11 random control."""
from collections import defaultdict
import numpy as np
from pipeline import FC,RUN,PUB,directory,put,read
from pathlib import Path

def compare(base,alt,den):
    assert base.shape==alt.shape and base.ndim==2 and len(den)==len(base) and np.isfinite([base,alt]).all() and (den>0).all()
    ix=np.random.default_rng(11).integers(len(den),size=(10000,len(den)))
    delta=(base-alt).mean(1)
    ci=np.percentile(100*delta[ix].mean(1)/den[ix].mean(1),[2.5,97.5])
    return dict(n=len(den),base=(100*(1-base.mean(0)/den.mean())).tolist(),winner=(100*(1-alt.mean(0)/den.mean())).tolist(),
                delta_pp=100*delta.mean()/den.mean(),ci=ci.tolist())
def collect(arm):
    dat=FC/'data';d=dat/'task21_scale/v21';private=dat/'task18_preflight_673aac7/private'
    refs=read(private/'v2_baselines.private.json');refs.update(read(d/'new_baselines.private.json'))
    groups=defaultdict(lambda:defaultdict(list));den=[]
    for r in read(d/'index.private.json'):
        if r['split']!='validation':continue
        for a in r['atlases']+(['AAL116sphere'] if 'additional' in r else []):
            ds,p=r['dataset'],r['id'];b,_=refs['|'.join([ds,p,a])]
            for group in ['all','HCP' if ds.startswith('HCP-') else 'non-HCP',ds+'/'+a]:groups[group][ds,p].append(len(den))
            den.append(b)
    den=np.array(den);assert len(den)==672 and len(groups['all'])==217
    hden=np.load(dat/'gps_baseline_v1_gpu_20261117/hcp_errors.private.npy')[:,:,0,:].mean(1)
    rows=[];results={}
    for e in (10,15,20):
        def arrays(d):
            sub=d/f'e{e:02}'
            return np.load(sub/f'e{e}.private.npy').mean(1),np.load(sub/'internal.private.npy')
        winner=[arrays(directory('confirm',arm,s)) for s in (11,12,13)]
        c5=[arrays(FC/'runs/task22'/f'C5_{s}') for s in (11,12,13)]
        for name,other,alt in [('C5',c5,winner),('C5_seeds12_13',c5[1:],winner[1:]),
                              ('random11',[arrays(directory('confirm',arm,11,True))],winner[:1])]:
            h0,v0=[np.stack(x,axis=-1) for x in zip(*other)];h1,v1=[np.stack(x,axis=-1) for x in zip(*alt)]
            metrics={f'REST{i+1}':compare(h0[:,i],h1[:,i],hden[:,i]) for i in range(2)}
            for g,people in groups.items():
                def person(x):return np.array([x[ix].mean(axis=0) for ix in people.values()])
                metrics[g]=compare(person(v0),person(v1),person(den))
            results[f'{e}/{name}']=metrics
            for g,v in metrics.items():rows.append([e,name,g,v['n'],v['delta_pp'],*v['ci']])
    flags={path.name:read(path/'epochs.json')['flags'] for path in (RUN/'confirm').iterdir() if (path/'epochs.json').is_file()}
    out=PUB/'confirm';put(out/'paired.tsv','epoch\tcomparator\tgroup\tn\tdelta_pp\tlo\thi\n'+''.join('\t'.join(map(str,r))+'\n' for r in rows))
    main=results['20/C5']['REST2']
    independent=results['20/C5_seeds12_13']['REST2']
    lines=[f"# 三种子确认 · {arm} · 修订一","",
           "|第 20 轮 72 人 REST2 对 C5|差值（百分点）|按人配对 95% 区间|",
           "|---|---:|---|"]
    for label,m in [('种子 11、12、13',main),('仅种子 12、13（未参与选组）',independent)]:
        lines.append(f"|{label}|{m['delta_pp']:+.3f}|[{m['ci'][0]:+.3f}, {m['ci'][1]:+.3f}]|")
    lines.extend(["","种子 11 参与筛选。第 10、15、20 轮 REST1/REST2、217 人总体及 26 格的两种种子口径、种子 11 的随机归属对照均见 paired.tsv。",f"异常标志 {flags}。"])
    put(out/'final.md','\n'.join(lines)+'\n')
    put(out/'final.json',dict(winner=arm,amendment=1,flags=flags,metrics=results))
