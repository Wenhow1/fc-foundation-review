"""Publish the public-region readout on the existing M1/external reporting axes."""
import csv

from external_results import interval, metric_cells, time_text

FAMILIES = {
    'C3ns-half': (4, '预训练 1 层，不含跨图谱对比'),
    'C3-half': (3, '预训练 1 层，含跨图谱对比'),
}
BASELINES = (
    ('原始 FC', '原始 Pearson + LR', '原始 Pearson'),
    ('切空间', '切空间（折内参考点）+ LR', '切空间'),
)
LABELS = {
    ('dev','asd'): 'ASD',
    ('dev','adhd'): 'ADHD 站内',
    ('dev','ucla'): 'UCLA',
    ('external','asd'): 'ASD UM_1 + YALE',
    ('external','adhd'): 'ADHD OHSU + NI',
    ('external','nyu'): 'ADHD NYU',
    ('external','ucla'): 'COBRE',
}
METRICS = ('auc','acc','ba','sen','spe')
ORDER = (1,0,2,3,4)
HEADERS = ['ACC@0.5','AUC','BA','SEN','SPE']
READOUT = {'b':'公共区 · 规则 (b)', 'R':'公共区 · R', 'native':'原生展开', 'baseline':'既有原生图谱基线'}
VERSION = {'dev':'五折', 'original':'原比例', 'balanced':'1:1'}


def collect(data, development, external):
    for (scope,task), label in LABELS.items():
        cohort = (development.get('tasks',{}).get(task) if scope=='dev' else
                  external.get('cohorts',{}).get(task,{}).get('n'))
        versions = ('dev',) if scope=='dev' else ('original','balanced')
        endpoint = f'{scope}-{task}'
        for version in versions:
            n = external.get('balanced',{}).get(task,{}).get('n') if version=='balanced' else cohort
            if scope=='dev':
                old = development.get('means',{})
            else:
                old = external.get('means',{})
            for model, dev_label, ext_label in BASELINES:
                r = old.get(dev_label if scope=='dev' else ext_label,{}).get(task,{})
                if version=='balanced':
                    r = r.get('balanced',{})
                yield dict(scope=scope,task=task,cohort=label,n=n,version=version,
                           model=model,family='',readout='baseline',level='group',tag='',registered=1,
                           k=r.get('k',0),mean=r.get('mean'),sd=r.get('sd'),metric_ci95=r.get('ci95'))
            for group,(total,model) in FAMILIES.items():
                native = old.get(group,{}).get(task,{})
                if version=='balanced':
                    native = native.get('balanced',{})
                yield dict(scope=scope,task=task,cohort=label,n=n,version=version,
                           model=model,family=group,readout='native',level='group',tag='',registered=total,
                           k=native.get('k',0),mean=native.get('mean'),sd=native.get('sd'),
                           metric_ci95=native.get('ci95'))
                for method in ('b','R'):
                    r = data['means'].get(group,{}).get(endpoint,{}).get(version,{}).get(method,{})
                    common=dict(scope=scope,task=task,cohort=label,n=n,version=version,
                                model=model,family=group,readout=method)
                    yield dict(common,level='group',tag='',registered=total,k=r.get('k',0),
                               mean=r.get('mean'),sd=r.get('sd'),delta=r.get('delta'),ci95=r.get('ci95'),
                               native_mean=r.get('native_mean'),metric_ci95=r.get('metric_ci95'))
                    for tag,results in data['runs'].items():
                        if not tag.startswith('C3ns-' if group=='C3ns-half' else 'C3-'):
                            continue
                        rec=results.get(endpoint,{})
                        m=rec.get('output',{}).get(version,{}).get(method)
                        if m:
                            yield dict(common,level='seed',tag=tag,registered=1,k=1,
                                       mean=m['metrics'],native_mean=m['ref'],delta=m['delta'],
                                       ci95=m['ci95'],metric_ci95=m.get('metric_ci95'),
                                       completed_at=rec['completed_at'])


def write_csv(rows,path):
    base = ['scope','task','cohort','n','version','model','family','readout','level',
            'tag','k','registered','status','completed_beijing']
    metric_fields=[METRICS[i] for i in ORDER]
    columns=[*base,*metric_fields,*(f'{k}_seed_sd' for k in metric_fields),
             *(f'{k}_native_same_seeds' for k in metric_fields),
             *(f'{k}_ci95_{side}' for k in metric_fields for side in ('lo','hi')),
             'delta_auc','delta_auc_lo','delta_auc_hi','delta_acc','delta_acc_lo','delta_acc_hi']
    with path.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=columns,lineterminator='\n')
        writer.writeheader()
        for r in rows:
            row={k:r.get(k) for k in base if k in r}
            row['status']='已验收' if r['k']==r['registered'] else '进行中'
            if r.get('completed_at'):
                row['completed_beijing']=time_text(r['completed_at'])
            for key,suffix in [('mean',''),('sd','_seed_sd'),('native_mean','_native_same_seeds')]:
                if r.get(key) is not None:
                    row.update({name+suffix:r[key][i] for i,name in enumerate(METRICS)})
            if r.get('metric_ci95'):
                row.update({f'{name}_ci95_{side}':r['metric_ci95'][i][j]
                            for i,name in enumerate(METRICS) for j,side in enumerate(('lo','hi'))})
            if r.get('delta') is not None:
                for i,metric in enumerate(('auc','acc')):
                    row[f'delta_{metric}']=r['delta'][i]
                    row[f'delta_{metric}_lo'],row[f'delta_{metric}_hi']=r['ci95'][i]
            writer.writerow(row)


def render(data, development, external, table, directory):
    rows=list(collect(data,development,external))
    write_csv(rows,directory/'公共区读出.csv')
    parts = [
        '主结果将冻结的原生节点按登记的体积重叠映射到填充版 AAL116，把 116×1,024 展平，'
        '接类别等权 L2 逻辑回归，阈值 0.5。规则 (b) 与原生主表逐人使用同一图谱优先级，'
        'ASD 用 CC200、缺失时回退 AAL116，ADHD 和 SZ 用 Power264。R 对每个公共区取有覆盖图谱的表示均值，'
        '每人只分类一次。两者使用同一批开发外五折，外部分类头只用全体开发人员拟合，C 由开发折选择。',
        '原始 FC 和切空间均复用既有原生图谱基线，未改成公共区。预训练比较为 C3ns-half 四个种子和 '
        'C3-half 三个种子，指标取种子均值 ± 样本 SD。原生展开为同人参照，差值按当前已验收的相同种子配对。'
        '95% 区间来自 2,000 次同人重抽；开发侧在折内按站点和诊断分层。外部 1:1 对多数类无放回下采样，'
        '每次保留全部少数类，按原外部主表共用 2,000 次抽样。外部测试只报告泛化。',
        '[汇总 CSV（配方与逐种子）](公共区读出.csv) · [开发原生主表](M1.md) · [现行外部表](外部测试.md) · '
        '[旧公共区定义](../../2026-12-03/region-count/protocol.md) · [任务单 21 复核](补漏与复核.md)',
    ]
    for pair,label in LABELS.items():
        found=[r for r in rows if (r['scope'],r['task'])==pair and r['level']=='group']
        n=found[0]['n']
        parts.append(f'## {label}（{"开发五折" if pair[0]=="dev" else "外部"}，{n or "—"} 人）')
        for section,methods in [('主表',('baseline','b')),('原生对照与 R',('native','R'))]:
            table_rows=[]
            for r in found:
                if r['readout'] not in methods:
                    continue
                model=r['model']+(f"（{r['family']}）" if r['family'] else '')
                values=(metric_cells(r['mean'],r.get('sd'),indices=ORDER)
                        if r['mean'] is not None else ['—']*5)
                k=f"{r['k']}/{r['registered']}"
                if r['k']<r['registered']:
                    k+=' · 进行中'
                diff = ([interval(r['delta'][0],r['ci95'][0]),
                         interval(100*r['delta'][1],[100*v for v in r['ci95'][1]],2)]
                        if r.get('delta') is not None else ['—','—'])
                table_rows.append([VERSION[r['version']],r['n'] or '—',model,READOUT[r['readout']],
                                   k,*values,*diff])
            parts.append(f'### {section}\n\n'+table(['口径','人数','配方 / 基线','读出','已出 / 登记',
                         *HEADERS,'ΔAUC [95% CI]','ΔACC 点 [95% CI]'],table_rows))
    states = {'checking':'核对名单和 E20','encoding':'CPU 提取并映射','fitting':'CPU 拟合及配对',
              'complete':'已验收','failed':'待核'}
    roster=sorted(tag for tag in data['status'])
    if roster:
        summary=[]
        for tag in roster:
            r=data['status'][tag]
            task=LABELS.get((r.get('phase'),r.get('task')),'—')
            detail=f"{r['atlas']} {r['done']}/{r['total']}" if 'done' in r else r.get('error','—')
            summary.append([tag,states.get(r['state'],r['state']),task,detail,
                            f"{len(data['runs'].get(tag,{}))}/7",time_text(r['time'])])
        parts.append('## 后台回执\n\n'+table(['种子','状态','队列位置','当前进度','已归档端点','北京时间'],summary))
    return '\n\n'.join(parts)
