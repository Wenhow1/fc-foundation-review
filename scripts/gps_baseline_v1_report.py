"""Validate private endpoint arrays on the server and export only aggregate results."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from gps_baseline_v1 import ARMS, BASE, read, sha
from gps_baseline_v1_probe import ARCH, ATLASES, cohort
from gps_baseline_v1_score import NAMES, PAIRS


def main():
    result = read(Path('hcp_result.json'))
    v = np.load('hcp_errors.private.npy')
    assert v.shape==(72,5,7,2) and np.isfinite(v).all()
    assert sha(Path('hcp_errors.private.npy'))==result['errors_sha256']
    expected = np.random.default_rng(11).integers(0,72,(10000,72))
    # Reproduce percentile intervals via bootstrap person multiplicities, including each denominator.
    counts = np.stack([np.bincount(row,minlength=72) for row in expected]) / 72
    sizes = list(result['atlas'])
    for j,table in enumerate([result['overall'],*result['atlas'].values()]):
        err = v.mean(1) if j==0 else v[:,j-1]
        boot = (counts @ err.reshape(72,-1)).reshape(-1,len(NAMES),2)
        values = err.mean(0)
        for k,name in enumerate(NAMES):
            np.testing.assert_allclose(table['E_percent'][name],100*(1-values[k]/values[0]),atol=1e-10)
        for left,right in PAIRS:
            a,b=NAMES.index(left),NAMES.index(right)
            percentiles = np.quantile(100*(boot[:,b]-boot[:,a])/boot[:,0],[.025,.975],axis=0)
            np.testing.assert_allclose(np.array(table['paired_pp'][left+'-'+right])[:,1:].T,percentiles,atol=1e-10)
    participants,roster,_ = cohort(ARCH)
    truth = np.array([p['y'] for p in participants])
    fold = np.array([p['fold'] for p in participants])
    abide = {}
    null = {}
    for atlas in ATLASES:
        folder = Path('probe')/atlas
        abide[atlas]={}
        null[atlas]={}
        for name in ['raw_10','A0_0',*(a+'_10' for a in ARMS)]:
            ref = read(folder/name/'real.json')
            assert ref['roster']==roster
            pred = np.load(folder/name/'oof.private.npy')
            auc = [roc_auc_score(truth[fold==k],pred[fold==k]) for k in range(5)]
            np.testing.assert_array_equal(auc,ref['by_fold'])
            assert np.mean(auc)==ref['AUROC']
            abide[atlas][name]=ref
            if name.startswith('A0_'):
                data = read(folder/name/'permutation.private.json')
                stats = read(folder/name/'null.json')
                assert len(data)==stats['draws']==100 and np.mean(data)==stats['mean']
                np.testing.assert_array_equal(np.quantile(data,[.025,.975]),stats['q025_q975'])
                null[atlas][name]=stats
    freeze = read(Path('freeze.json'))
    out = Path('aggregate')
    out.mkdir(exist_ok=True)
    for name, data in [('hcp',result),('abide',abide),('permutations',null),('parameters',freeze['counts'])]:
        (out/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    review = {'freeze_sha256':sha(Path('freeze.json')), 'cpu_gpu_tests':[read(Path(f'gpu_check_{i}.json')) for i in range(2)],
              'independent_error_interval_check':True,'abide_auc_check':True,'null_summary_check':True,
              'protocol_commit':'343c444','sources':{f.name:sha(f) for f in Path('scripts').glob('gps_baseline_v1*.py')},
              'checkpoints':{a:{f.name:sha(f) for f in Path(a).glob('*.pt')} for a in ARMS}}
    (out/'verification.json').write_text(json.dumps(review,indent=2)+'\n')
    lines=['# GraphGPS 基线 v1 · 坐标作为位置输入的方式','',
           '1,668 人、五套图谱联合训练，各臂从冻结初始化训练 10 轮。选择仅使用 72 名开发验证者的整体 REST2。'
           f" A2−A3 的区间门槛{'通过' if result['gate_pass'] else '未通过'}，按预登记规则选 **{result['selected']}**。",'',
           '## 主表及逐图谱个体偏差解释率','',
           '表内每格按 REST1 / REST2 排列，单位为 %。群平均基线在定义上为零。','',
           '|图谱|PCA|A0|A1|A2|A3|A4|','|---|---:|---:|---:|---:|---:|---:|']
    tables = {'整体':result['overall'],**result['atlas']}
    for name,t in tables.items():
        lines.append('|'+name+'|'+ '|'.join(' / '.join(f'{z:.3f}' for z in t['E_percent'][a]) for a in NAMES[1:])+'|')
    for k,scan in enumerate(('REST1','REST2')):
        lines.extend(['',f'## {scan} 配对差及 95% 区间','',
                      '单位为百分点，对人同步重抽 10,000 次。','',
                      '|比较|'+'|'.join(tables)+'|','|---|'+'---:|'*len(tables)])
        for a,b in PAIRS:
            key=a+'-'+b
            lines.append('|'+key+'|'+'|'.join('{:+.3f} [{:+.3f}, {:+.3f}]'.format(*t['paired_pp'][key][k]) for t in tables.values())+'|')
    lines.extend(['','## ABIDE-I 冻结探针（参考）','','436 人原五折，各自按图谱行序展开，表为折均 AUROC。','',
                  '|图谱|训练图谱暴露|原始 Pearson r|A0 第 0 轮|A0|A1|A2|A3|A4|','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for atlas,t in abide.items():
        exposure='Glasser379 的皮层部分' if atlas=='Glasser360' else '未见过'
        lines.append('|'+atlas+'|'+exposure+'|'+'|'.join(f"{r['AUROC']:.4f}" for r in t.values())+'|')
    lines.extend(['','Power264 第 5、10 行位置待证，保留 FC，坐标通道置零。未训练编码器仍保留 FC 信息，真实标签能够训练下游逻辑回归；置换时训练和测试使用同组随机标签。','',
                  '|图谱|A0 第 0 轮置换均值 [2.5%, 97.5%]|A0 第 10 轮置换均值 [2.5%, 97.5%]|','|---|---:|---:|'])
    for atlas,t in null.items():
        lines.append('|'+atlas+'|'+'|'.join('{:.4f} [{:.4f}, {:.4f}]'.format(r['mean'],*r['q025_q975']) for r in t.values())+'|')
    lines.extend(['','## 参数与结构编码','','|臂|输入（统计/位置或联合）|GPS1 / GPS2|两层 LayerNorm|解码|总参数|','|---|---:|---:|---:|---:|---:|'])
    for a,t in freeze['counts'].items():
        c=t['components']
        inp=' / '.join(str(count) for key,count in c.items() if key.startswith('input'))
        lines.append(f"|{a}|{inp}|{c['GPS1']} / {c['GPS2']}|{c['LayerNorm1']} / {c['LayerNorm2']}|{c['decoder']}|{t['total']}|")
    lines.extend(['','A4 的下表为节点间 RWSE 方差（每张图先跨节点算总体方差，再跨人平均）。','',
                  '|步数|'+'|'.join(result['rwse_node_variance'])+'|','|---:|'+'---:|'*len(result['rwse_node_variance'])])
    for i in range(20):
        lines.append(f'|{i+1}|'+ '|'.join(f'{v[i]:.5e}' for v in result['rwse_node_variance'].values())+'|')
    lines.extend(['','PyG 官方示例在 20 步随机游走编码上使用 BatchNorm，用 56+8 维做图级读出；本实验 A2/A3 采用全局 xyz/100、A4 采用可见边 RWSE，均无跨人 BatchNorm，以 24+8 维重建被遮的 Pearson 边。区间限于开发验证样本、固定初始化及分折。','',
                  '[评分前方案与资源估算](../../docs/gps_baseline_v1_pe.md) · [HCP 数值](hcp.json) · [ABIDE 五折](abide.json) · [置换分布摘要](permutations.json) · [复核](verification.json)'])
    (out/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
