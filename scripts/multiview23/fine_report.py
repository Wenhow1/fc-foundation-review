"""Descriptive comparisons tied to the frozen per-person denominator and same seed."""
import json

def paired(m1,alternative,baseline):
    """Each argument has one REST2 masked-edge mean squared error per person."""
    import numpy as np
    assert m1.shape==alternative.shape==baseline.shape==(72,)
    assert np.isfinite([m1,alternative,baseline]).all() and (baseline>0).all()
    draws=np.random.default_rng(11).integers(0,72,size=(10000,72))
    gain=m1-alternative
    point=100*gain.mean()/baseline.mean()
    interval=np.percentile(100*gain[draws].mean(1)/baseline[draws].mean(1),[2.5,97.5])
    return dict(delta_pp=float(point),ci95=interval.tolist())

def collect(run,prior,scale,denominator_path):
    import numpy as np
    def read(p):return json.loads(p.read_text())
    base=read(scale/'aggregate/C0_epochs.json')['history'][-1]
    assert base['epoch']==10
    labels={'all':'all','group/HCP':'HCP','group/non-HCP':'non-HCP'}
    internal={labels.get(k,k.removeprefix('cell/')):v['E'] for k,v in base['v21'].items() if k in labels or k.startswith('cell/')}
    records={'C0':dict(REST1=base['hcp']['E'][0],REST2=base['hcp']['E'][1],v21=internal)}
    denominator=np.load(denominator_path,allow_pickle=False)[:,:,0,:].mean(1)
    assert denominator.shape==(72,2)
    errors={}
    for arm in ('M1','M2','M5','M6'):
        output=prior if arm in ('M1','M2') else run
        result=read(output/'aggregate'/(arm+'_epochs.json'));hist=result['history']
        assert len(hist)==10 and hist[-1]['epoch']==10
        e=hist[-1]
        z=np.load(output/arm/'e10.private.npy',allow_pickle=False)
        assert z.shape==(72,5,2)
        actual=z.mean(1)
        np.testing.assert_allclose(100*(1-actual.mean(0)/denominator.mean(0)),[e['REST1'],e['REST2']],atol=1e-8,rtol=0)
        errors[arm]=actual[:,1]
        records[arm]=dict(REST1=e['REST1'],REST2=e['REST2'],v21={k:v['E'] for k,v in e['v21'].items()},flags=result['flags'],
            parameters=result['parameters'],peak_MiB=max(row['telemetry']['sampled_peak_MiB'] for row in hist),minutes_per_epoch=np.mean([row['epoch_seconds'] for row in hist]))
    comparisons={}
    for arm in ('M5','M6'):
        value=paired(errors['M1'],errors[arm],denominator[:,1])
        assert abs(value['delta_pp']-(records[arm]['REST2']-records['M1']['REST2']))<1e-8
        comparisons[arm]=value
    return dict(records=records,comparisons=comparisons,protocol='d89c611',geometry_revision='b98c841',training_seed=11,bootstrap_unit='person',bootstrap_draws=10000,bootstrap_seed=11)

def markdown(result):
    rows=['# 更换或去除最细尺度 · 种子 11 描述性比较','','|臂|72 人 REST1 (%)|72 人 REST2 (%)|217 人总体 (%)|HCP (%)|非 HCP (%)|','|---|---:|---:|---:|---:|---:|']
    for arm,r in result['records'].items():
        rows.append(f"|{arm}|{r['REST1']:.2f}|{r['REST2']:.2f}|{r['v21']['all']:.2f}|{r['v21']['HCP']:.2f}|{r['v21']['non-HCP']:.2f}|")
    for arm,desc in [('M5','用 Schaefer100 替换 96 块'),('M6','移除最细尺度')]:
        x=result['comparisons'][arm];lo,hi=x['ci95']
        if arm=='M5':
            verdict='本次种子下结果相近。' if lo>=-1 and hi<=1 else '区间仍容许超过 1 个百分点的差异。'
        else:verdict='本次种子下去除最细尺度后明显变差。' if hi< -1 else '未达到预定的明显变差幅度。'
        rows+=['',f"**{desc}。** {arm}−M1 的 REST2 差为 {x['delta_pp']:+.2f} 个百分点，按人配对的 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。{verdict}"]
    rows+=['','区间只反映验证人员抽样。M2 为 M1 的随机对照，两补充臂只作解释。各格结果、异常标志与算力记录见[聚合数据](final.json)，学校最终轮与 best 校验见[备份回执](school_backups.json)。']
    return '\n'.join(rows)+'\n'
