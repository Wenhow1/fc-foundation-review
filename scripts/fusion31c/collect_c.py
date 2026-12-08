"""School CPU collects matched-person bootstrap means from whichever host completed each epoch."""
from guard import D,A,j,remote,sync
from aggregate import reduce
from pathlib import Path
import numpy as np
import time,json
arms=('F0c','F1c','F1Gc','F1GRc')
r=Path('runs/task31c');pub=r/'reports';pub.mkdir(parents=True,exist_ok=True)
def gather():
    states=j(D/'local.json',{})['jobs']
    for a in arms:
        d=r/a;reduce(r,a)
        if states.get(a,{}).get('phase')=='autodl':
            remote(f'cd {A} && envs/fc310/bin/python ops/school_move/aggregate.py {A}/{r} {a}')
            for name in [d/'epochs.json',*[r/'cluster_aggregates'/f'{a}_{ep}.npz' for ep in (8,9,10)]]:
                if remote(f'test -s {A}/{name} && echo y || true').strip():
                    sync(f'{A}/{name}',name.with_suffix('.fetch'),False);name.with_suffix('.fetch').replace(name)
    hs={a:j(r/a/'epochs.json',[]) for a in arms}
    if any(len(h)!=10 for h in hs.values()):return False
    vals={};scores={};flags={}
    for a,h in hs.items():
        bag=[dict(np.load(r/'cluster_aggregates'/f'{a}_{ep}.npz')) for ep in (8,9,10)]
        vals[a]={k:np.mean([b[k] for b in bag],0) if '/REST' in k else v for k,v in bag[-1].items()}
        scores[a]={k:100*(1-v[0,0]/v[0,1]) for k,v in vals[a].items()}
        flags[a]=[i+1 for i in range(1,len(h)) if h[i-1]['REST'][1]-h[i]['REST'][1]>5]
    diffs={}
    for a,b in [('F1Gc','F0c'),('F1Gc','F1GRc'),('F1c','F0c'),('F1Gc','F1c')]:
        diffs[a+'-'+b]={}
        for k,x in vals[a].items():
            y=vals[b][k];np.testing.assert_allclose(x[:,1],y[:,1],atol=1e-12,rtol=0)
            delta=100*(y[:,0]-x[:,0])/x[:,1]
            diffs[a+'-'+b][k]=[float(delta[0]),*np.percentile(delta[1:],[2.5,97.5]).tolist()]
    passed=not flags['F1Gc'] and all(diffs['F1Gc-'+b]['all/REST2'][0]>=1 for b in ('F0c','F1GRc'))
    result=dict(scores=scores,paired=diffs,flags=flags,passed=passed,epochs=hs)
    (pub/'final.json').write_text(json.dumps(result,indent=2))
    lines=['# 任务 31 续一 · 单种子初筛','','|比较|8–10 轮 REST2 差（百分点）|95% 区间|','|---|---:|---|']
    for k,d in diffs.items():
        p,l,u=d['all/REST2'];lines.append(f'|{k}|{p:+.3f}|[{l:+.3f}, {u:+.3f}]|')
    lines+=['',f'预设判定通过：{passed}。异常轮次：{flags}。','','|轮|本人门控|错配门控|','|---:|---:|---:|','|初始|0|0|']
    for i in range(10):lines.append(f"|{i+1}|{hs['F1Gc'][i]['gate']:.6f}|{hs['F1GRc'][i]['gate']:.6f}|")
    (pub/'README.md').write_text('\n'.join(lines)+'\n')
    return True
while True:
    try:
        if gather():break
    except Exception as err:print(time.time(),repr(err),flush=True)
    time.sleep(60)
