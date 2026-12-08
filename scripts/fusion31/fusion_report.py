import json
import numpy as np
from engine import dump,read
def report(run):
    values={};scores={};flags={}
    for arm in ('F0','F1','F1R'):
        d=run/arm;h=np.mean([np.load(d/f'h{i}.private.npy') for i in (8,9,10)],0)
        arr={}
        for key,z in [('all',h.mean(1))]+[(str(i),h[:,i]) for i in range(5)]:
            atlas=['BN246','Glasser379','Gordon349','Schaefer116','Schaefer416']
            for j in range(2):arr[('all' if key=='all' else atlas[int(key)])+f'/REST{j+1}']=z[:,j,:]
        groups={}
        for i,c,n,m,b in read(d/'i10.private.json'):
            for key in ['v21/all',c,'v21/multi' if n>1 else 'v21/single']:
                groups.setdefault(key,{}).setdefault(i,[]).append([m,b])
        arr.update({k:np.array([np.mean(g[i],0) for i in sorted(g)]) for k,g in groups.items()})
        values[arm]=arr;scores[arm]={k:float(100*(1-v[:,0].mean()/v[:,1].mean())) for k,v in arr.items()}
        flags[arm]=bool((np.diff([z['REST'][1] for z in read(d/'epochs.json')])< -5).any())
    pairs={}
    for other in ['F0','F1R']:
        pairs[other]={}
        for k,a in values['F1'].items():
            z=values[other][k];np.testing.assert_array_equal(z[:,1],a[:,1])
            ix=np.random.default_rng(11).integers(len(a),size=(10000,len(a)))
            diff=z[:,0]-a[:,0];p=100*diff.mean()/a[:,1].mean()
            ci=np.percentile(100*diff[ix].mean(1)/a[:,1][ix].mean(1),[2.5,97.5])
            pairs[other][k]=[float(p),*ci.tolist()]
    passed=not any(flags.values()) and all(pairs[o]['all/REST2'][0]>=1 for o in pairs)
    dump(run/'reports/fusion_v2/final.json',dict(scores=scores,paired=pairs,flags=flags,recommend_confirm=passed))
    pub=run/'reports/fusion_v2'
    lines=['# 多图谱融合 · 第一次初筛','','|72 人 REST2，第 8–10 轮平均|差（百分点）|配对 95% 区间|','|---|---:|---|']
    for other in pairs:
        p,l,h=pairs[other]['all/REST2'];lines.append(f'|F1 − {other}|{p:+.3f}|[{l:+.3f}, {h:+.3f}]|')
    lines+=['',f'相邻轮异常：{flags}。'+('达到预设标准，建议人工审阅后再安排 C5 三种子确认。' if passed else '未同时满足两项 ≥1 个百分点及无异常的预设条件；下一步可分图谱查看来源覆盖与匹配供者对照。'),'','全部逐格和单／多图谱分层在 final.json。']
    (pub/'README.md').write_text('\n'.join(lines)+'\n')
