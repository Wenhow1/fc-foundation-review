"""Pure preregistered decisions; archive exact inputs and predicates, not just the winning name."""
def summary(hist, last_only=False):
    history=hist['history']; assert len(history)==10
    last=history[-1];v=last['v21']; cells={k:z['E'] for k,z in v.items() if k.startswith('cell/')}
    assert len(cells)==26
    return dict(mean=sum(x['hcp']['E'][1] for x in history[-3:])/3,final=last['hcp']['E'][1],overall=v['all']['E'],cells=cells,flags=hist['flags'],last_only=last_only)
def contrast(a,b,method='complex',field='mean'):
    assert set(a['cells'])==set(b['cells']) and len(b['cells'])==26
    delta=a[field]-b[field]; overall=a['overall']-b['overall']
    better=sum(a['cells'][k]>b['cells'][k] for k in a['cells'])
    hcp=(delta>0 if method=='gate' else delta>=1)
    internal=(better>=19 and overall>0 and (method=='gate' or delta>=-.5))
    return dict(field=field,REST2=[a[field],b[field]],delta_pp=delta,cells_improved=better,overall_delta_pp=overall,hcp_pass=hcp,internal_pass=internal,passed=hcp or internal)
def choose(values,amend1=False):
    base=values['V0']
    if amend1:
        gates={a:contrast(v,base,'gate','final') for a,v in values.items() if a!='V0' and not v['flags']}
        gate=dict(passed=any(v['passed'] for v in gates.values()),comparisons=gates)
    else:
        gate=contrast(values['V1'],base,'gate','final' if base['last_only'] else 'mean')
    out={};eligible=[]
    for arm,subsets in [('V1',[]),('V2',['V1']),('V3',['V1']),('V4',['V1','V2','V3'])]:
        comparisons={s:contrast(values[arm],values[s]) for s in subsets if not amend1 or not values[s]['flags']}
        ok=gate['passed'] and not values[arm]['flags'] and all(z['passed'] for z in comparisons.values())
        if ok:eligible.append(arm)
        out[arm]=dict(comparisons=comparisons,eligible=ok,flags=values[arm]['flags'])
    return dict(arms=out,winner=max(eligible,key=lambda k:values[k]['mean']) if eligible else None,values=values,**{'normal_gate' if amend1 else 'v1_gate':gate})
def as_text(d):
    g=d['v1_gate'];lines=['# C5 多视角筛选','',f"确认组：{d['winner'] or '无'}。V1 对 V0 的 {g['field']} REST2 差为 {g['delta_pp']:+.4f} 个百分点，改善 {g['cells_improved']}/26 格，总体差 {g['overall_delta_pp']:+.4f}，门槛通过={g['passed']}。",'','|比较|REST2差（百分点）|改善格数|217人总体差|两条规则（REST2 / 逐格）|','|---|---:|---:|---:|---|']
    for a,v in d['arms'].items():
        for b,x in v['comparisons'].items():
            lines.append(f"|{a}−{b}|{x['delta_pp']:+.4f}|{x['cells_improved']}/26|{x['overall_delta_pp']:+.4f}|{x['hcp_pass']} / {x['internal_pass']}|")
    lines+=['','|臂|8–10轮 REST2|第10轮 REST2|总体|异常|合格|','|---|---:|---:|---:|---|---|']
    for a,v in d['values'].items():
        avg='—' if v['last_only'] else f"{v['mean']:.4f}"
        lines.append(f"|{a}|{avg}|{v['final']:.4f}|{v['overall']:.4f}|{v['flags']}|{d['arms'].get(a,{}).get('eligible','基线')}|")
    return '\n'.join(lines)+'\n'
