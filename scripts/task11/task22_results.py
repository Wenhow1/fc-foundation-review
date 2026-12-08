"""Rolling aggregate report for Task 22."""
import csv
from datetime import datetime, timedelta, timezone
from statistics import mean, stdev

MODEL = 'C3ns-s11-half'
METRICS = ('AUC','ACC@0.5','BA','SEN','SPE')
TASKS = ('asd','adhd','ucla')
LABEL = {'asd':'ASD','adhd':'ADHD 站内','ucla':'UCLA'}


def moment(value):
    return datetime.fromtimestamp(value,timezone(timedelta(hours=8))).strftime('%m-%d %H:%M') if value else '—'


def fmt(value,digits=4):
    return f'{value:.{digits}f}' if value is not None else '—'


def metrics(values):
    return [f'{values[0]:.4f}',*(f'{v:.2%}' for v in values[1:])]


def interval(point, limits, scale=1.):
    p,a,b=point*scale,limits[0]*scale,limits[1]*scale
    d=4 if scale==1 else 2
    return f'{p:+.{d}f} [{a:+.{d}f}, {b:+.{d}f}]'


def save_svg(figure,path):
    from io import StringIO
    with StringIO() as svg:
        figure.savefig(svg,format='svg',metadata={'Date':None})
        lines = [line.rstrip() for line in svg.getvalue().splitlines()]
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def depth_figure(data, directory):
    from math import nan
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.rc_context({'svg.hashsalt':'fc-task22-rest2', 'svg.fonttype':'none'}):
        fig, ax = plt.subplots(figsize=(8, 4.3), layout='constrained')
        styles = (
            ('D1024-2L','#245785','-',''),
            ('D1024-1L','#2f7871','--',''),
            ('C2','#9c4f22','-','o'),
            ('C3ns-s11-half','#654a89','--','s'),
        )
        plotted = 0
        for tag,color,style,marker in styles:
            scores = data.get(f'{tag}-depth',{}).get('score',[])
            if not scores:
                continue
            ax.plot([r['epoch'] for r in scores], [r['rest'] if r['rest'] is not None else nan for r in scores],
                    label='C2-s11' if tag=='C2' else tag, color=color, linestyle=style, marker=marker)
            plotted += 1
        if plotted:
            ax.set(xlabel='Training epoch', ylabel='REST2 explained variance (%)',
                   xticks=(1,5,10,15,20), xlim=(.7,20.3))
            ax.grid(axis='y', color='#e2e5e9')
            ax.legend(frameon=False,ncols=2)
            save_svg(fig,directory/'task22-rest2-depth.svg')
        plt.close(fig)
    return bool(plotted)



def long_clean_figure(curve, directory):
    if not all(curve.get('rows',{}).get(t) for t in (MODEL,'C3ns-long-half')):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.rc_context({'svg.hashsalt':'fc-rest2-clean-length', 'svg.fonttype':'none'}):
        fig,ax=plt.subplots(figsize=(8.2,4.35),layout='constrained')
        for tag,color in ((MODEL,'#245785'),('C3ns-long-half','#9c4f22')):
            rows=curve['rows'][tag]
            ax.plot([r['steps'] for r in rows],[r['rest'] for r in rows],label=tag,
                    marker='o',linestyle='-',color=color)
        ax.set(xlabel='Optimizer updates',ylabel='REST2 explained variance (%)',
               xticks=(0,2330,4660,8010,12015,16020))
        ax.grid(axis='y',color='#e2e5e9')
        ax.legend(frameon=False)
        save_svg(fig,directory/'task22-long-clean-rest2.svg')
        plt.close(fig)

def status_labels(state):
    return {'started':'训练中','complete':'已保存 E20','queued':'候排','failed':'工程失败'}.get(state,state)


def lr_figure(rates,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not any(v['curve'] for v in rates.values()):
        return False
    with plt.rc_context({'svg.hashsalt':'fc-task22-pretrain-lr', 'svg.fonttype':'none'}):
        fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained',sharex=True)
        ordered = sorted(rates.values(),key=lambda row:row['rate'])
        colors = ('#2f7871','#245785','#9c4f22','#654a89')
        for key,axis,title in zip(('train','validation'),axes,('Training reconstruction','Fixed validation (n=191)')):
            for color,r in zip(colors,ordered):
                if not r['curve']:
                    continue
                axis.plot([x['epoch'] for x in r['curve']],[x[key] for x in r['curve']],
                          color=color,label=f"{r['rate']:g}",marker='.' if len(r['curve'])<3 else None)
            axis.set(xlabel='Epoch',ylabel='Reconstruction MSE',title=title,xticks=(1,5,10,15,20),xlim=(.7,20.3))
            axis.grid(axis='y',color='#e2e5e9')
        axes[0].legend(frameon=False,title='LR per person')
        save_svg(fig,directory/'task22-pretrain-lr.svg')
        plt.close(fig)
    return True


def render(block,table,directory):
    data,jobs=block['receipts'],block['jobs']
    fields=('section','model','scope','group','atlas','mode','metric','value','lower','upper','n','source')
    csv_rows=[]
    def add(section,metric,value,*,model='',scope='',group='',atlas='',mode='',lower=None,upper=None,n=None,source=''):
        csv_rows.append(dict(section=section,model=model,scope=scope,group=group,atlas=atlas,mode=mode,
                             metric=metric,value=value,lower=lower,upper=upper,n=n,source=source))
    def head(section,title,summary):
        chunks.extend((f'## {section} {title}',summary))
    def median(values):
        m,a,b=values[1],values[0],values[2]
        return f'{m:.4f} [{a:.4f}, {b:.4f}]'
    chunks=['[汇总 CSV](追问排查.csv) · [任务单 22](../../../../lclaude/tasks/2026-12-07_task22_teacher_followups.md)'
            ' · [评审 16](../../../../lclaude/reviews/2026-12-07_16_teacher_followups.md)'
            ' · [评审 17](../../../../lclaude/reviews/2026-12-07_17_downstream_bottleneck_and_literature.md)',
            '服务器回执根为 AutoDL `runs/task9/task22/`。下表的参照、分岔与长训放行均用开发侧、固定 191 人与 72 人 REST2。'
            '外部 FC 只做描述性来源核对。']
    section='7'
    split=data.get('split-progress',{})
    progress = ('三病全部完成。' if split.get('state')=='complete' else
                f"当前处理 {LABEL.get(split.get('task'),'输入核验')}。"
                if split.get('state') in ('binding','encoding','fitting') else
                '等待服务器回执。')
    if split.get('state')=='encoding':
        progress += f"当次 {split['atlas']} 已编码 {split['done']}/{split['total']}。"
    if split.get('state')=='failed':
        progress = f"运行失败，原因见服务器日志 task22/split.log（{split['reason']}）。"
    head('7','拆开公共区读出',progress)
    chunks.append('H0 是坐标、网络和轮廓三路投影拼接后的 1,024 维，在进入 GPS 前直接截取。'
                  '最终输出取自 GPS 后的外层 LayerNorm。'
                  '输出减 H0 包含 GPS 的局部卷积、全局注意力、前馈层和归一化共同造成的净变化。'
                  '两条支路都含跳连，拿这个差分不能单独归因给注意力或某一条支路。'
                  '对训练权重和同结构随机初始化（种子 11），均用原折、原图谱优先级与 H1。'
                  '每行 ΔAUC 相对同一初始化的完整输出。'
                  ' 环境里 GPSConv.forward 的局部和注意力残差在 gps_conv.py:144、163，前馈残差在 173。'
                  ' [H0 拼接和输出](../../../../scripts/task6/v2_model.py#L102)'
                  ' · [GPS 与外层归一化配置](../../../../src/fcfoundation/model.py#L62)'
                  ' · [J1 初始化方式](../../../../scripts/task7j/native.py#L46)')
    rows=[]
    for task in TASKS:
        r=data.get(f'{task}-split',{})
        if not r:
            continue
        residual=', '.join(str(v) for v in r['gps']['lines'])
        chunks.append(f"{LABEL[task]} 的训练权重完整输出逐人复算与主表概率最大差 {r['full_replay']:.3g}。"
                      f"运行环境的 GPSConv 残差位于 {r['gps']['file']} 第 {residual} 行。")
        for value in r['scores']:
            mode=value['representation']
            rows.append([LABEL[task],value['model'],mode,r['n'],*metrics(value['metrics']),
                         interval(value['delta_auc'],value['ci95'])])
            for metric,point in zip(METRICS,value['metrics']):
                add(section,metric,point,model=value['model'],group=task,mode=mode,n=r['n'],source=f'{task}-split.json')
            add(section,'ΔAUC',value['delta_auc'],model=value['model'],group=task,mode=mode,n=r['n'],
                lower=value['ci95'][0],upper=value['ci95'][1],source=f'{task}-split.json')
    if rows:
        chunks.append(table(['任务','权重','表示','人数',*METRICS,'ΔAUC [95% CI]'],rows))
    audit=data.get('abcd-fisher',{})
    section='1'
    head('1','ABCD 数值与修正',
         'CPU 的五项已齐，Z1/Z2 按下表排队。' if 'training-fc' in data else 'CPU 核验进行中。')
    if audit:
        chunks.append(f"固定种子抽 20 人，MAT 对角均为 +∞。非对角原始 Fisher z 最大绝对值 "
                      f"{audit['max_abs_offdiag_fisher_z']:.6f}，tanh 后范围 "
                      f"[{audit['pearson_range'][0]:+.6f}, {audit['pearson_range'][1]:+.6f}]。")
        for key,value in (('max_abs_fisher_z',audit['max_abs_offdiag_fisher_z']),
                          ('r_min',audit['pearson_range'][0]),('r_max',audit['pearson_range'][1])):
            add(section,key,value,n=audit['n'],source='abcd-fisher.json')
    if 'training-fc' in data:
        r=data['training-fc']
        names=('r','sd','demean_r','demean_sd','z_r','z_sd')
        rows=[]
        for x in r['summaries']:
            rows.append([x['group'],x['atlas'],x['n'],*(median(x[k]) for k in names)])
            for k in names:
                values=x[k]
                add(section,k,values[1],scope='预训练',group=x['group'],atlas=x['atlas'],
                    lower=values[0],upper=values[2],n=x['n'],source='training-fc.json')
        chunks.append(table(['训练库','图谱','人数','原均值','原 SD','去均值后均值','去均值后 SD',
                             'z-score 后均值','z-score 后 SD'],rows))
        rows=[]
        for x in r['spearman']:
            p=x['p_value']
            rows.append([x['field'],x['n'],f"{x['rho']:+.5f}",f'{p:.4g}' if p else '小于数值精度'])
            add(section,'Spearman rho',x['rho'],group=x['field'],n=x['n'],source='training-fc.json')
            add(section,'p_value',p,group=x['field'],n=x['n'],source='training-fc.json')
        chunks.append(table(['ABCD 逐人与全脑平均 r 的关联','人数','Spearman ρ','p'],rows))
        chunks.append('逐人去均值固定了均值，逐人 z-score 同时固定了均值与 SD。两项变换后的分布表用于核对计算和尺度，'
                      '剩余问题取决于边模式和模型表现。')
    if 'evaluation-fc' in data:
        rows=[]
        for x in data['evaluation-fc']:
            evidence=x['evidence']
            if evidence and not evidence.startswith('http'):
                evidence='../../../../'+evidence
            r=x['r']
            rows.append([x['scope'],x['group'],x['atlas'],x['n'],median(r),
                         x['gsr'] + (f' [出处]({evidence})' if evidence else '')])
            add(section,'全脑平均 Pearson r',r[1],scope=x['scope'],group=x['group'],atlas=x['atlas'],
                lower=r[0],upper=r[2],n=x['n'],source='evaluation-fc.json')
        chunks.append(table(['范围','库或站点','规则 b 图谱','人数','中位数 [Q1, Q3]','GSR 来源'],rows))
        chunks.append('COBRE 和 UCLA 的数值来自规则 b 的 Power264。历史 GSR 状态均未知，'
                      '由均值分布无法判定两库是否采用了相同去噪。YaleNeuroConnect 是预训练库，表中的 YALE 是 ABIDE-I 外部站点。'
                      'YaleNeuroConnect 作者记录了灰质、白质和脑脊液均值回归。'
                      ' [YaleNeuroConnect 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC12338928/)')
    def status(tag):
        x=jobs[tag]
        if x.get('mode')=='measure': return '显存实测'
        if x['state']=='complete': return '已保存 E20'
        if x['state']=='started': return '进行中'
        if x['state']=='failed': return '失败或停止'
        return '候排'
    rows=[]
    prefixes=('Z1-','Z2-')
    for tag,x in jobs.items():
        if (tag.startswith((*prefixes,'2L-')) and tag!='2L-half-continue') or tag in ('NM50-C3ns-half','PFold-C3ns-half','CoordLin-C3ns-half',
                                                      'C3ns-long-half-s12','ID-C3ns-lambda0.001-s12'):
            gate=data.get(f'{tag}-gate',{})
            rows.append([tag,'通过' if x['cpu_gate'] else '待短测',status(tag),x.get('epoch','—'),
                         x.get('gpu_mib','—'),moment(x.get('eta')),
                         '放行长训' if gate.get('promote') else '有读出' if gate else '—'])
            if gate:
                add(section,'REST2 %',gate['rest'],model=tag,n=72,source=f'{tag}-gate.json')
                add(section,'验证 MSE',gate['mse'],model=tag,n=191,source=f'{tag}-gate.json')
    chunks.append(table(['作业','CPU 短测','状态','已保存轮','登记 MiB','E20 预计（北京）','读出判据'],rows))
    arm_rows=[]
    for tag in jobs:
        if tag.startswith(('Z3-','Z5-')):
            continue
        gate=data.get(f'{tag}-gate',{})
        for anchor,x in gate.get('anchors',{}).items():
            add(section,'ΔREST2 点',x['rest_delta'],model=tag,scope=anchor,n=72,
                lower=x['rest_ci'][0],upper=x['rest_ci'][1],source=f'{tag}-gate.json')
            for task,r in x['tasks'].items():
                arm_rows.append([tag,anchor,LABEL[task],fmt(gate['mse'],6),fmt(gate['rest'],2),
                                 interval(x['rest_delta'],x['rest_ci'],1),*metrics(r['metrics']),
                                 interval(r['delta'][0],r['ci'][0])])
                for j,k in enumerate(METRICS):
                    add(section,k,r['metrics'][j],model=tag,scope=anchor,group=task,n=r['n'],source=f'{tag}-gate.json')
                    add(section,'Δ'+k,r['delta'][j],model=tag,scope=anchor,group=task,n=r['n'],
                        lower=r['ci'][j][0],upper=r['ci'][j][1],source=f'{tag}-gate.json')
    if arm_rows:
        chunks.append(table(['作业','参照','五折任务','验证 MSE','REST2 %','ΔREST2 [95% CI]',*METRICS,
                             'ΔAUC [95% CI]'],arm_rows))
    chunks.append('Z1 只对 ABCD 同时平移输入与目标的非对角边，保留对角。Z2 从同一 Shen268 初值复制轮廓层，'
                  '只有 ABCD 走独立层。两项均在 G1–G3 E20 后启动，约 5.8 epoch（4,660 步）。'
                  '放行长训须 REST2 ≥ Clean，或比等步 ABCD 提高且配对区间全在零以上，'
                  '并且两个参照下三病 ΔAUC 的区间上界均 ≥ 0。通过组接 20 epoch（16,020 步）。')
    section='6'
    head('6','公共区 H1/H2 过拟合','从已验收的折内和外折回执抽取 AUC 与损失。学习曲线逐病滚动。')
    parsed=[]
    boundary=[]
    for task in TASKS:
        rr=data.get(f'{task}-overfit',[])
        for r in rr:
            mode='外折' if r['split']==4 else f"内折 {r['split']}"
            for name,k in (('训练','train'),(mode,'eval')):
                a=r[k]
                split_mode=f"外折 {r['fold']} / {mode}"
                auc_key='auc' if 'auc' in a else 'AUC'
                add(section,'AUC',a[auc_key],model=r['head'],scope=name,group=task,atlas=r['atlas'],
                    mode=split_mode,n=a['n'],source=f'{task}-overfit.json')
                add(section,'loss',a['loss'],model=r['head'],scope=name,group=task,atlas=r['atlas'],
                    mode=split_mode,n=a['n'],source=f'{task}-overfit.json')
            for key in ('C','grid','best','stopped','dropout'):
                if key in r:
                    add(section,key,r[key],model=r['head'],scope=mode,group=task,atlas=r['atlas'],
                        mode=r['fold'],source=f'{task}-overfit.json')
            if r['split']==4:
                a,b=r['train'],r['eval']
                inner=[x['eval'] for x in rr if x['split']<4 and
                       (x['atlas'],x['head'],x['fold'])==(r['atlas'],r['head'],r['fold'])]
                assert len(inner)==3
                avg_auc=sum(x.get('auc',x.get('AUC')) for x in inner)/3
                avg_loss=sum(x['loss'] for x in inner)/3
                if r['head']=='H1':
                    boundary.append(r['grid'])
                parsed.append([LABEL[task],r['atlas'],r['head'],r['fold'],
                               fmt(a.get('auc',a.get('AUC'))),fmt(avg_auc),fmt(b.get('auc',b.get('AUC'))),
                               fmt(a['loss']),fmt(avg_loss),fmt(b['loss']),
                               f"{r['C']:g} {r['grid']}" if 'C' in r else f"{r['best']} / {r['stopped']}"])
    if parsed:
        chunks.append(table(['任务','图谱','头','外折','训练 AUC','内折 AUC','外折 AUC','训练损失','内折损失',
                             '外折损失','H1 C / H2 最佳与停止 epoch'],parsed))
    if boundary:
        chunks.append(f"H1 的 {len(boundary)} 个图谱×外折拟合里，C 在下界 {boundary.count('下界')} 次、"
                      f"上界 {boundary.count('上界')} 次、网格内部 {boundary.count('内部')} 次。")
    chunks.append('表中内折是三次验证的均值，逐内折见汇总 CSV。'
                  'H1 损失为未加权 log loss，H2 损失为类别等权 BCE。'
                  '这里的 AUC 是分类头日志中的折内分数。ADHD 主表另外按站内病例–对照配对汇总。')
    rows, contrasts, progress_rows = [], [], []
    for task in TASKS:
        receipt=data.get(f'{task}-labels',{})
        status=data.get(f'{task}-labels-progress',{})
        stage=status.get('state','waiting_for_split')
        progress_rows.append([LABEL[task],{
            'waiting_for_split':'等第 7 节完成','binding_tangent':'核对切空间时序',
            'fitting':f"拟合 {status.get('fraction',0):.0%}，重复 {status.get('replicate','—')}，"
                      f"外折 {status.get('fold','—')}",'complete':'完成',
            'failed':f"失败（{status.get('reason','见日志')}）"
        }.get(stage,stage)])
        for item in receipt.get('summaries',[]):
            frac=f"{item['fraction']:.0%}"
            n=receipt['n']
            for model,value in item['metrics'].items():
                cells=[]
                for i,metric in enumerate(METRICS[:2]):
                    point,lo,hi = (value[k][i] for k in ('mean','minimum','maximum'))
                    render_score = fmt if i==0 else lambda v:f'{v:.2%}'
                    cells.append(f'{render_score(point)} [{render_score(lo)}, {render_score(hi)}]')
                    add(section,metric,point,model=model,group=task,scope=frac,mode='5 次均值及范围',
                        lower=lo,upper=hi,n=n,source=f'{task}-labels.json')
                    for rep,scores in enumerate(value['replicates'],1):
                        add(section,metric,scores[i],model=model,group=task,scope=frac,mode=f'重复 {rep}',
                            n=n,source=f'{task}-labels.json')
                rows.append([LABEL[task],frac,model,item['repeats'],*cells])
            for anchor,value in item['paired'].items():
                contrasts.append([LABEL[task],frac,anchor,interval(value['delta'][0],value['ci95'][0]),
                                  interval(value['delta'][1],value['ci95'][1],100.)])
                for i,metric in enumerate(METRICS[:2]):
                    add(section,'Δ'+metric,value['delta'][i],model='C3ns-s11-half',group=task,scope=frac,mode=anchor,
                        lower=value['ci95'][i][0],upper=value['ci95'][i][1],n=n,source=f'{task}-labels.json')
    chunks.append('新标签比例是 10%、25%、50%、100%，四种表示共用同一分层抽样和五个外折。'
                  '切空间用 Ledoit–Wolf，每次仅用对应拟合人员估计参考点。'
                  '100% 五次使用同一份训练人员，复用同一次确定性拟合。'
                  '配对区间用 2,000 次同人自助抽样，每次对五个重复的指标差取均值。')
    chunks.append(table(['任务','新版标签比例进度'],progress_rows))
    if rows:
        chunks.append(table(['任务','比例','表示','重复次数','AUC 均值 [范围]','ACC 均值 [范围]'],rows))
        chunks.append(table(['任务','比例','预训练的参照','ΔAUC [95% CI]','ΔACC 点 [95% CI]'],contrasts))
    section='3'
    head('3','节点遮挡','已有数值滚动列在下表。' if 'node-mask' in data else 'CPU 正按固定遮挡回放。')
    chunks.append('验证 MSE 和 REST2 评估默认关闭节点遮挡，固定边遮挡一直启用。'
                  '训练的轮廓和网络项执行掩码置零，保留项不乘倒数；覆盖标记随网络保留位更新。'
                  '0.8 对照缩放两个训练时受遮挡的数值支路，保留轮廓对角、坐标、覆盖和消息边属性。'
                  '20% 评估遮挡对轮廓与网络分别逐元素抽样，五次按种子 11–15 共用人、图谱、固定边。'
                  ' [验证与训练入口](../../../../scripts/task6/v2_train.py#L75)'
                  ' · [正式输入](../../../../scripts/task6/v2_model.py#L25)'
                  ' · [稳定验证](../../../../scripts/task6/stable_guard.py#L8)'
                  ' · [默认 REST2](../../../../scripts/task6/design_rest2_72.py#L134)')
    rows=[]
    for r in data.get('node-mask',[]):
        rows.append([r['tag'],r['mode'],fmt(r['mse'],6),fmt(r['rest'],2)])
        add(section,'验证 MSE',r['mse'],model=r['tag'],mode=r['mode'],n=r['n'],source='node-mask.json')
        add(section,'REST2 %',r['rest'],model=r['tag'],mode=r['mode'],n=r['rest_n'],source='node-mask.json')
    for tag in ('NM50-C3ns-half','PFold-C3ns-half'):
        rec=jobs.get(tag,{}).get('reconstruction',{})
        if rec:
            rows.append([tag,'正式不遮节点',fmt(rec['mse'],6),fmt(rec['rest'],2)])
            add(section,'验证 MSE',rec['mse'],model=tag,mode='正式不遮节点',n=191,source=f'eval/{tag}/reconstruction.json')
            add(section,'REST2 %',rec['rest'],model=tag,mode='正式不遮节点',n=72,source=f'eval/{tag}/reconstruction.json')
    if rows: chunks.append(table(['模型','评估口径','固定 191 人 MSE','72 人 REST2 %'],rows))
    section='2'
    decision=data.get('depth-decision',{}).get('branch','hold')
    options={'hold':'C2 的后续分支等关键中间点，2L-half 按新版独立排在 Z1/Z2 后。',
             'long':'C2 E15→E20 仍上升。Z1/Z2 后先派 2L-half，E20 续训见第 11 节。',
             'restore':'C2 至 E10 已到顶。Z1/Z2 后先派 2L-half，再按门槛接三个单因素还原和 2L-lowLR。'}
    head('2','层数、配方与过平滑',options[decision])
    if decision=='hold':
        missing = [str(r['epoch']) for r in data.get('C2-depth',{}).get('score',[]) if r['rest'] is None]
        if missing:
            chunks.append('AutoDL 已校验 C2 的 E20，待补的中间权重为 E'+ '、E'.join(missing)+
                          '。服务器自动接收目录为 `task22/private/weights/`。'
                          '仅收与 E20 配方和训练历史一致的 `C2-E{轮次}.pt`。')
    chunks.append(table(['配置','D1024-2L','D1024-1L','C2-s11','C3ns-s11-half'],[
        ['训练人数 / 每步','4,113 / 1 人所有视图','同左','3,717 / 16 人各两视图','同 C2'],
        ['宽度 / 层数','1024 / 2','1024 / 1','1024 / 2','1024 / 1'],
        ['训练长度','20 epoch（82,260 步）','20 epoch（82,260 步）',
         '20 epoch（4,660 步）','20 epoch（4,660 步）'],
        ['峰值学习率','0.00025','0.00025（登记配置）','0.0016','0.0008'],
        ['预热 / 降温','1,668 步，余弦至第 82,260 步','同左','233 步，余弦至第 4,660 步','同 C2'],
        ['轮廓 / 坐标','2(N−1) 值与掩码，3→16 线性','同左','N 值支路，3→16 + GELU','同 C2'],
        ['节点遮挡 / SimSiam','0 / 关','同左','两支路各 20% / 关','同 C2'],
        ['边解码器','3072→1024→1，GELU 与 tanh','同左','3072→1024→1，GELU 与 tanh','同 C2'],
    ]))
    chunks.append('旧 D 的 217 人验证和新配方的 191 人验证分别报告。REST2 使用签名的同一 72 人、固定隐藏边与历史训练均值误差参照。'
                  ' [旧 D 结构](../../../../scripts/d1127/design.py#L18)'
                  ' · [旧学习率与更新](../../../../scripts/nov24_grid/train_grid.py#L82)'
                  ' · [现行学习率](../../../../scripts/task6/v2_train.py#L335)'
                  ' · [现行半学习率](../../../../scripts/task9/train14.py)'
                  ' · [REST2 分母](层数口径核对.md)')
    if depth_figure(data,directory):
        chunks.append('![同一 72 人 REST2 随训练 epoch 变化](task22-rest2-depth.svg)')
    chunks.append('2L-half 用每人 5e−5 跑 20 epoch（4,660 步）。旧 2L-long 已由第 11 节续训替代。'
                  '其他原 §2.2 单因素还原仍依第 2 节判据。')
    rows=[]
    for tag in ('D1024-2L','D1024-1L','C2','C3ns-s11-half'):
        r = data.get(f'{tag}-depth',{})
        for row in r.get('score',[]):
            rows.append([tag,row['epoch'],r['val_n'],fmt(row['mse'],6),fmt(row['rest'],3)])
            add(section,'验证 MSE',row['mse'],model=tag,mode=row['epoch'],n=r['val_n'],source=f'{tag}-depth.json')
            add(section,'REST2 %',row['rest'],model=tag,mode=row['epoch'],n=72,source=f'{tag}-depth.json')
    if rows: chunks.append(table(['模型','轮次','验证人数','验证 MSE','同口径 REST2 %'],rows))
    rows=[]
    for tag in ('D1024-2L','C2','C3ns-s11-half'):
        for panel,entries in data.get(f'{tag}-smooth',{}).get('panels',{}).items():
            for row in entries:
                entropy=row['entropy']
                rows.append([tag,panel,row['layer'],row['n'],fmt(row['cosine']),fmt(row['cross_people_sd']),
                             ' / '.join(fmt(e,3) for e in entropy) or '—'])
                for k,v in [('余弦',row['cosine']),('跨人 SD',row['cross_people_sd']),
                            *((f'头 {i+1} 熵',e) for i,e in enumerate(entropy))]:
                    add(section,k,v,model=tag,scope=panel,mode=row['layer'],n=row['n'],source=f'{tag}-smooth.json')
    if rows:
        chunks.append(table(['模型','完整 FC','位置','人数','平均脑区间余弦','区内跨人 SD','各头归一化熵'],rows))
    chunks.append('投影输出本身无注意力权重，位置 0 只报告余弦和跨人 SD。后续各层的熵按该层实际头权重计算。')
    section='4'
    head('4','公共区读出','仅使用开发五折，按规则 b 与公共区 H1 配对。')
    rows=[]
    for task in TASKS:
        for method in ('PCA64','228','max','mean'):
            r=data.get(f'{task}-{method}')
            if not r: continue
            rows.append([LABEL[task],method,r['n'],*metrics(r['metrics']),interval(r['delta'][0],r['ci'][0]),
                         interval(r['delta'][1],r['ci'][1],100.)])
            for i,k in enumerate(METRICS):
                add(section,k,r['metrics'][i],group=task,mode=method,n=r['n'],source=f'{task}-{method}.json')
                add(section,'Δ'+k,r['delta'][i],group=task,mode=method,n=r['n'],lower=r['ci'][i][0],
                    upper=r['ci'][i][1],source=f'{task}-{method}.json')
    if rows:
        chunks.append(table(['开发集','读出','人数',*METRICS,'ΔAUC [95% CI]','ΔACC 点 [95% CI]'],rows))
    chunks.append('PCA64 每区各拟合一套 PCA，内折和外折都只在该次拟合使用的训练人员上估计。'
                  '最大值和均值只在覆盖区上计算。')
    head('5','认人对比','仅登记同人两次扫描作正例、C3ns-s11-half 主干和权重 0.001，等文皓确认。')
    section='10'
    new_smoke=data.get('heads10-smoke',{})
    head('10','分类头先压缩再展开','CPU 已登记为第 6 节三病完成后的接续批次。')
    if new_smoke.get('state')=='complete':
        chunks.append('已用 UCLA 外训练侧 24 人完成共享 PCA、线性 SVM、RBF SVM、共享线性头与共享 MLP 的工程短测。'
                      '神经头跨 epoch 保存及恢复已验证。本短测使用的外折人数为 0。')
    chunks.append('公共区规则 (b) 的人、内外折和图谱沿用 H1。共享 PCA 只用当前拟合人群的覆盖区，'
                  '保持未覆盖区为零。四档宽度为 8/16/32/64。SVM 测全宽及 PCA32，γ 网格为 '
                  '0.01/0.1/1/10/100，C 沿用 H1。共享头四种结构分别报告，Dropout 取 0.2，'
                  '内折耐心 8 epoch、最多 100 epoch。'
                  ' [折内及模型实现](../../../../scripts/task22/heads10.py)')
    chunks.append(table(['共享压缩头','k=8 参数','k=16 参数'],[
        ['线性头',9129,18257],['隐藏宽度 16 的 MLP',23081,46129],
    ]))
    progress_rows,rows=[],[]
    for task in TASKS:
        r=data.get(f'{task}-heads10',{})
        phase = r.get('state','waiting_for_section6')
        stage = {'waiting_for_section6':'等第 6 节','reading_features':'读取表示',
                 'fitting_linear':'PCA / SVM','fitting_shared':'共享压缩头',
                 'one_encoder_complete':'一类编码器已出','complete':'完成',
                 'failed':f"失败（{r.get('reason','见日志')}）"}
        progress_rows.append([LABEL[task],stage.get(phase,phase),r.get('model','—'),r.get('atlas','—'),
                              r.get('fold','—'),len(r.get('scores',[]))])
        for value in r.get('scores',[]):
            method=value['variant']
            parameters=value['parameters']
            lo,hi=min(parameters),max(parameters)
            counts=f'{lo:,}' if lo==hi else f'{lo:,}–{hi:,}'
            if method.startswith('rbf-'):
                counts+='（支持向量系数 + 截距）'
            rows.append([LABEL[task],value['model'],method,counts,*metrics(value['metrics']),
                         interval(value['delta_auc'],value['ci95'])])
            for k,v in zip(METRICS,value['metrics']):
                add(section,k,v,model=value['model'],group=task,mode=method,n=r['n'],source=f'{task}-heads10.json')
            add(section,'ΔAUC',value['delta_auc'],model=value['model'],group=task,mode=method,
                lower=value['ci95'][0],upper=value['ci95'][1],n=r['n'],source=f'{task}-heads10.json')
            add(section,'监督参数或支持向量系数加截距',sum(parameters)/len(parameters),model=value['model'],
                group=task,mode=method,lower=lo,upper=hi,source=f'{task}-heads10.json')
            if method.startswith('pca_lr-'):
                dim=int(method.rsplit('-',1)[1])
                add(section,'PCA 共享基和均值系数',1024*(dim+1),model=value['model'],
                    group=task,mode=method,source=f'{task}-heads10.json')
    chunks.append(table(['任务','状态','编码器','图谱','外折','已出配置数'],progress_rows))
    if rows:
        chunks.append(table(['开发任务','编码器','读出','参数量',*METRICS,'ΔAUC 对公共区 H1 [95% CI]'],rows))
    section='8'
    ft=data.get('finetune-smoke',{})
    state=ft.get('state','pending')
    descriptions={'complete':'CPU 跨轮和显存张量估计已验收。','running':'CPU 跨轮短测进行中。',
                  'binding':'正在核对 H1 名单、外折和图谱映射。','pending':'CPU 短测待回执。',
                  'failed':f"CPU 短测异常（{ft.get('reason','见日志')}）。"}
    split_complete=all(f'{t}-split' in data for t in TASKS)
    gate_text=('第 7 节已出三病结果。第 8 节 (a) 已并入第 14 节 B，其余组仍待文皓确认。'
               if split_complete else 'GPU 等第 7、10 节及文皓确认。')
    head('8','现行模型微调登记',descriptions[state]+' '+gate_text)
    chunks.append('采用 C3ns-s11-half E20、公共区规则 (b)、原 H1 三病外五折和线性头。'
                  '按内三折验证损失从 1e−3、5e−4、2e−4、1e−4、5e−5 选峰值，预热加余弦，最多 50 epoch。'
                  '锁定超参后重拟合，外折只评一次。冻结 H1、原始 FC 和同方式随机初始化微调作同人对照。'
                  '各报告五项指标和配对 ΔAUC 的 95% 区间。')
    chunks.append('(a) 更新完整编码器和头。(b) 更新输入投影、最后一层 GPS 和头，冻结 GPS 外置 LayerNorm。'
                  '现行仅一层，按此模块划分 (a) 与 (b) 只差 2,048 个参数。如果把外置 LayerNorm 计入 (b)，'
                  '两组的可训练参数相同。(c) 先训线性头，再转 (a)。正式建议前 5 个 epoch 只训头，'
                  '短测压到 1 个 epoch 以核实恢复后解冻。正式优化器、预热和早停的具体建议写在任务单。'
                  ' [CPU 工程入口](../../../../scripts/task22/finetune_smoke.py)')
    if ft.get('cohorts'):
        rows=[]
        for task,r in ft['cohorts'].items():
            rows.append([LABEL[task],r['n'],' / '.join(map(str,r['outer_folds'])),
                         ' / '.join(f'{k} {v}' for k,v in r['atlas_counts'].items()),
                         f"{r['mapping_max_difference']:.3g}"])
        chunks.append(table(['开发任务','人数','原外五折人数','规则 b 使用图谱','抽查特征最大误差'],rows))
    if ft.get('smoke'):
        rows=[]
        for r in ft['smoke']:
            rows.append([r['init'],r['stage'],r['updates'],r['best'],
                         ' / '.join(fmt(v,6) for v in r['validation_losses']),
                         '是' if r['c_switch'] else '—'])
            for i,loss in enumerate(r['validation_losses'],1):
                add(section,'短测验证 BCE',loss,model=r['init'],scope=r['stage'],mode=i,n=4,
                    source='finetune-smoke.json')
        chunks.append(table(['初始权重','方法','恢复后累计更新','best epoch','短测内验证 BCE','重启后由头部切换至全量'],rows))
        chunks.append('样本取 UCLA 既有外折 0 的外训练侧，取同一内折的训练与验证各 4 人。短测数字用于工程验收。')
    if ft.get('memory'):
        rows=[]
        mib=1024**2
        estimates=('fixed_bytes','grad_optimizer_bytes','saved_activation_bytes','gine_tile_bytes','tensor_estimate_bytes')
        for r in ft['memory']:
            rows.append([r['stage'],r['batch'],r['nodes'],r['trainable_with_head'],
                         *(fmt(r[k]/mib,1) for k in estimates)])
            for k in estimates:
                add(section,k,r[k],model=MODEL,scope=r['stage'],mode=f"batch {r['batch']}",source='finetune-smoke.json')
        chunks.append(table(['方法','并行图数','每图 ROI','可训练参数（含头）','固定张量 MiB','梯度及优化器 MiB',
                             '保存激活 MiB','单块 GINE MiB','张量估计 MiB'],rows))
        chunks.append('FP32 权重、FP64 区域映射，按 264 区真实图。张量估算由 CPU 保存量加一块 GINE 正向临时张量得到，'
                      'CUDA 算子工作区、重算与分配器保留量待上卡测量。工程日志在 `task22/finetune-smoke.log`。')
    section='9'
    rates=block.get('learning_rates',{})
    head('9','预训练学习率扫描','5e−5 复用既有模型。另三档先完成 CPU 跨轮，再在 Z1/Z2 批次后与现有队列接续。')
    chunks.append('单层、无 SimSiam、种子 11、20 epoch（4,660 步），预热 1 epoch（233 步）后余弦。'
                  '触发原自动停的档位淘汰；跑满的按 191 人 E20 验证重建 MSE 由低到高排，完全相同时取较小学习率。'
                  'REST2 和开发三病用于解释。工程或资源失败单列。'
                  '排序用每组训练日志的正式验证 MSE，配对读出另用统一 CPU 复评分。')
    if (school:=data.get('depth-lr-school')):
        phase={'waiting_for_s11':'后台等待 2L-half 种子 11 实际开跑',
               'training':'正式训练中','transferring':'传输检查点',
               'complete':'检查点已校验','yielded_at_epoch':'轮末让卡',
               'upstream_stopped':'种子 11 先触发停止','failed':'执行失败','protected':'训练保护停止'}
        label=phase.get(school['state'],school['state'])
        chunks.append(f"学校 GPU{school['card']} 接 2.5e−5 档，登记 {school['budget_mib']:,} MiB，当前{label}。")
        add('9','登记显存 MiB',school['budget_mib'],model='C3ns-s11-lr2p5e-5',scope='学校 GPU1',source='depth-lr-school.json')
    if rates:
        rows=[]
        all_terminal = True
        candidates=[]
        for tag,r in sorted(rates.items(),key=lambda item:item[1]['rate']):
            curve=r['curve']
            state=r['state']
            all_terminal &= state in ('complete','failed')
            last=curve[-1] if curve else {}
            base=r.get('baseline',{})
            gate=data.get(f'{tag}-gate',{})
            rest=base.get('rest',gate.get('rest'))
            stop=r.get('stop',{})
            valid_mse=last.get('validation')
            if state=='complete' and last.get('epoch')==20 and valid_mse is not None and not stop:
                candidates.append((valid_mse,r['rate']))
            rows.append([tag,f"{r['rate']:g}",'复用' if base else '通过' if r['cpu_gate'] else '待短测',
                         '保护停' if stop else status_labels(state),last.get('epoch','—'),fmt(valid_mse,6),
                         fmt(rest,2),stop.get('reason',stop.get('status','—'))])
            for x in curve:
                for label,key in [('训练重建 MSE','train'),('验证重建 MSE','validation')]:
                    add(section,label,x[key],model=tag,scope=f"{r['rate']:g}",mode=x['epoch'],
                        n=191 if key=='validation' else None,source=f'jobs/{tag}/train/metrics.json')
            if base or gate:
                key=f'{tag}-gate.json' if gate else f'eval/{tag}/reconstruction.json'
                add(section,'REST2 %',rest,model=tag,n=72,source=key)
        chunks.append(table(['模型','每人学习率','CPU 跨轮','状态','已保存 epoch','固定验证 MSE','REST2 %','停训原因'],rows))
        smoke_rows=[]
        for tag,r in rates.items():
            for probe in r.get('cpu_probes',[]):
                smoke_rows.append([tag,probe['epoch'],fmt(probe['mse'],6),fmt(probe['prediction_variance'],6)])
                for name,key in [('CPU 短测 MSE','mse'),('CPU 探针预测方差','prediction_variance')]:
                    add(section,name,probe[key],model=tag,mode=probe['epoch'],
                        source=f'jobs/{tag}/smoke/restore-verified.json')
        if smoke_rows:
            chunks.append(table(['CPU 跨轮短测','epoch','单人验证 MSE','预测方差'],smoke_rows))
            chunks.append('CPU 单人 MSE 用于记录。正式训练的 191 人阈值、低方差阈值和失稳保护按原入口运行。')
        if all_terminal and candidates:
            mse,rate=min(candidates)
            chunks.append(f'按预登记规则，验证 MSE 最低的学习率为 {rate:g}，E20 MSE 为 {mse:.6f}。')
        if lr_figure(rates,directory):
            chunks.append('![学习率扫描的训练和固定验证重建损失](task22-pretrain-lr.svg)')
        rows=[]
        for tag,r in sorted(rates.items(),key=lambda item:item[1]['rate']):
            gate=data.get(f'{tag}-gate',{})
            anchor=gate.get('anchors',{}).get('C3ns-s11-half',{})
            if anchor:
                for metric,value,limit,n in (
                    ('ΔREST2 点',anchor['rest_delta'],anchor['rest_ci'],72),
                    ('Δ验证 MSE',anchor['mse_delta'],(None,None),191)):
                    add(section,metric,value,model=tag,n=n,lower=limit[0],upper=limit[1],source=f'{tag}-gate.json')
                chunks.append(f"{tag} 相对 5e−5 的配对 ΔREST2（百分点）为 "
                              f"{interval(anchor['rest_delta'],anchor['rest_ci'],1)}。")
            for task in TASKS:
                comparison=anchor.get('tasks',{}).get(task,{})
                values=r.get('baseline',{}).get('tasks',{}).get(task) or comparison.get('metrics')
                if not values: continue
                ci=interval(comparison['delta'][0],comparison['ci'][0]) if comparison else '参照'
                rows.append([tag,LABEL[task],*metrics(values),ci])
                for i,k in enumerate(METRICS):
                    source=f'{tag}-gate.json' if comparison else f'{task}-split.json'
                    add(section,k,values[i],model=tag,group=task,source=source)
                    if comparison:
                        add(section,'Δ'+k,comparison['delta'][i],model=tag,group=task,
                            lower=comparison['ci'][i][0],upper=comparison['ci'][i][1],n=comparison['n'],source=source)
        if rows:
            chunks.append(table(['模型','开发任务',*METRICS,'ΔAUC 对 5e−5 [95% CI]'],rows))
    chunks.append('**既有下游超参核查。** H1 用 sklearn `newton-cholesky` 求解类别等权 L2 逻辑回归，'
                  'C 网格为 10⁻⁴ 到 10⁴（九个 10 的整数次幂）。公共区 H2/H3 共用 AdamW，'
                  '学习率固定 0.001，权重衰减 0.01。历史任务 30 的常规微调和从零训练，头学习率在 '
                  '1e−4、3e−4 中选，编码器为头的 0.1 倍，最多 6 epoch。'
                  'warmft 先用固定 1e−4 训练头 3 epoch，再在 3e−5、1e−4 网格选头学习率，'
                  '联合微调同样使用 0.1 比例和 6 epoch 上限。fix 分支固定 3e−4、最多 30 epoch。'
                  ' [H1 求解器](../../../../scripts/task7j/native.py#L43)'
                  ' · [H1 网格](../../../../scripts/task6/dev20_h1.py#L23)'
                  ' · [H2/H3 学习率](../../../../scripts/task9/head1207_fit.py#L23)'
                  ' · [H3 复用 H2 训练函数](../../../../scripts/task9/task21_cpu.py#L93)'
                  ' · [任务 30 网格与轮数](../../../../scripts/task30/worker.py#L130)'
                  ' · [任务 30 学习率比例](../../../../scripts/task30/worker.py#L59)'
                  ' · [warmft 头部阶段](../../../../scripts/task30/worker.py#L74)')
    section='11'
    head('11','新 2 层从 E20 续训','两条续训票据替代旧 2L-long，在 Z1/Z2 与 2L-half 批次之后接续。')
    chunks.append('C2 从已验收 E20 末轮训练状态恢复，含原 AdamW 动量、计数和随机状态。'
                  '预热 1 epoch（233 步）到原峰值一半，每人 5e−5，再余弦到本段 20 epoch（4,660 步），总计 9,320 步。'
                  '2L-half 只有在 E20 REST2 <25% 时接同样的续段，每人峰值 2.5e−5。'
                  ' [续训入口](../../../../scripts/task22/continue22.py)')
    phase=data.get('continuation-progress',{})
    if phase.get('state')=='readout_failed':
        chunks.append(f"CPU 中间读出回执异常，当前作业 {phase.get('job','—')}，详细日志为 task22/continuation-watch.log。")
    rows,readouts,diseases=[],[],[]
    for tag,parent in [('C2-continue-half','C2'),('2L-half-continue','2L-half')]:
        job=jobs.get(tag,{})
        gate=data.get(f'{tag}-gate',{})
        smoke=job.get('continuation_smoke',{})
        state=job.get('state','queued')
        label=status_labels(state) if state!='complete' else '已保存 E40'
        rows.append([tag,parent,'通过' if smoke else '待父模型' if tag.startswith('2L-') else '待短测',
                     label,job.get('epoch','—'),job.get('gpu_mib','—'),moment(job.get('eta'))])
        if smoke:
            s=smoke['parent']
            chunks.append(f"{tag} 的末轮父权重 SHA-256 为 {s['parent_sha256']}。"
                          f"父 AdamW 计数 {s['parent_adam_steps']}，短测恢复到 "
                          f"E{smoke['checkpoints'][0]['epoch']}、E{smoke['checkpoints'][1]['epoch']}，"
                          f"累计更新分别为 {smoke['checkpoints'][0]['updates']}、{smoke['checkpoints'][1]['updates']}。")
            for e in smoke['checkpoints']:
                add(section,'短测验证 MSE',e['mse'],model=tag,mode=e['epoch'],
                    source=f'jobs/{tag}/smoke/restore-verified.json')
        for row in data.get(f'{tag}-curve',{}).get('points',[]):
            readouts.append([tag,row['epoch'],row['updates'],fmt(row['mse'],6),fmt(row['rest'],2)])
            add(section,'验证 MSE',row['mse'],model=tag,mode=row['epoch'],n=191,source=f'{tag}-curve.json')
            add(section,'REST2 %',row['rest'],model=tag,mode=row['epoch'],n=72,source=f'{tag}-curve.json')
        anchor=gate.get('anchors',{}).get(parent,{})
        for t,value in anchor.get('tasks',{}).items():
            diseases.append([tag,LABEL[t],*metrics(value['metrics']),interval(value['delta'][0],value['ci'][0])])
            for i,key in enumerate(METRICS):
                add(section,key,value['metrics'][i],model=tag,group=t,source=f'{tag}-gate.json',n=value['n'])
                add(section,'Δ'+key,value['delta'][i],model=tag,group=t,source=f'{tag}-gate.json',n=value['n'],
                    lower=value['ci'][i][0],upper=value['ci'][i][1])
    chunks.append(table(['票据','父模型','CPU 跨轮','状态','最新 epoch','登记 MiB','预计 E40（北京）'],rows))
    if readouts:
        chunks.append(table(['票据','epoch','累计更新','191 人验证 MSE','72 人 REST2 %'],readouts))
    if diseases:
        chunks.append(table(['票据','任务',*METRICS,'ΔAUC 对各自 E20 [95% CI]'],diseases))
    head('12','Z3 口径','以第 13 节新票据 Z3-ABCDz 为准。')
    section='13'
    head('13','ABCD 与全库逐人 z-score',
         'Z3-ABCDz 接在 Z1/Z2 批次之后，Z5-allz 接在 Z3 短训终态之后。')
    chunks.append('每份扫描用自身非对角边均值和总体 SD 做 z-score，再乘 0.1948，对角固定为 1。'
                  'Z3 只变换 ABCD，约 5.8 epoch（4,660 步），达标按 Z1 接 20 epoch（16,020 步）。'
                  'Z5 为签名 Clean 3,717 人，20 epoch（4,660 步），从预训练到开发和外部读出统一变换。'
                  ' [评审 18](../../../../lclaude/reviews/2026-12-07_18_split_readout_and_what_we_are_doing.md)')
    rows=[]
    for tag in ('Z3-ABCDz','Z3-ABCDz-long','Z5-allz'):
        j=jobs.get(tag,{})
        gate=data.get(f'{tag}-gate',{})
        rows.append([tag,'通过' if j.get('cpu_gate') else '待短测',status_labels(j.get('state','queued')),
                     j.get('epoch','—'),fmt(gate.get('rest'),2),moment(j.get('eta'))])
        for probe in j.get('zscore_smoke',[]):
            for metric,key in [('CPU 单人验证 MSE','mse'),('CPU 固定探针预测方差','prediction_variance')]:
                add(section,metric,probe[key],model=tag,mode=probe['epoch'],
                    source=f'jobs/{tag}/smoke/restore-verified.json')
    chunks.append(table(['票据','CPU 跨轮','GPU','已存窗口','REST2 %','预计训完（北京）'],rows))
    reference=data.get('zscore-reference',{})
    if reference:
        den=reference['denominator']
        atlas='、'.join(f'{a} {n:,} 份' for a,n in reference['atlas_counts'].items())
        chunks.append(f"Z5 同域 REST2 分母为 **{den:.11f}**。签名 Clean 名单 {reference['train_n']:,} 人，"
                      f"用于图谱均值的视图为 {atlas}，与 72 名评估人员交集 {reference['overlap']}。"
                      f"训练均值 SHA-256 为 {reference['means_sha']}。")
        add(section,'变换后 REST2 分母',den,n=reference['rest_n'],source='zscore-reference.json')
        for a,n in reference['atlas_counts'].items():
            add(section,'变换后均值训练视图数',n,atlas=a,n=reference['train_n'],source='zscore-reference.json')
    chunks.append('REST1/REST2 各用本次扫描自己的矩。Z5 与 C3ns-s11-half、J5-eq-half 在主配对中共用'
                  ' z-score 输入、REST2 目标、固定遮挡和变换后分母。'
                  '另报告 Z5 与原始输入 C3ns-s11-half 的开发五折差值。沿用 Z1 的达标判据，外部端点独立于派发。')
    audit=data.get('zscore-audit',{})
    if audit:
        shift=audit['raw_hidden_edge_visible_max_shift']
        chunks.append(f'按任务定义先全图标准化、再遮挡。4 区工程验证中，仅修改一条隐藏原始边，'
                      f'可见标准化值的最大变化为 {shift:.6f}；在已标准化矩阵上只改隐藏边时，可见值变化为 0。'
                      '这个顺序会改变固定验证和训练重建的口径。REST2 的目标统计量与输入扫描独立计算。')
        add(section,'原始遮挡边修改后可见边最大变化',shift,source='zscore-audit.json')
        add(section,'标准化域遮挡边修改后可见边最大变化',
            audit['normalized_hidden_edge_visible_max_shift'],source='zscore-audit.json')
    rows=[]
    for tag in ('Z3-ABCDz','Z3-ABCDz-long','Z5-allz'):
        gate=data.get(f'{tag}-gate',{})
        if not gate:
            continue
        add(section,'REST2 %',gate['rest'],model=tag,n=72,source=f'{tag}-gate.json')
        add(section,'验证 MSE',gate['mse'],model=tag,n=191,source=f'{tag}-gate.json')
        if 'promote' in gate:
            chunks.append(f"{tag} 的开发侧判据为{'通过' if gate['promote'] else '未通过'}。"
                          f"REST2 条件={gate['rest_rule']}，三病区间条件={gate['auc_rule']}。")
        for anchor,r in gate['anchors'].items():
            for key,value,limits,n in (('ΔREST2 点',r['rest_delta'],r['rest_ci'],72),
                                      ('Δ验证 MSE',r['mse_delta'],(None,None),191)):
                add(section,key,value,model=tag,scope=anchor,lower=limits[0],upper=limits[1],
                    n=n,source=f'{tag}-gate.json')
            for task,v in r['tasks'].items():
                rows.append([tag,anchor,LABEL[task],*metrics(v['metrics']),
                             interval(v['delta'][0],v['ci'][0])])
                for i,k in enumerate(METRICS):
                    add(section,k,v['metrics'][i],model=tag,group=task,scope=anchor,n=v['n'],source=f'{tag}-gate.json')
                    add(section,'Δ'+k,v['delta'][i],model=tag,group=task,scope=anchor,
                        lower=v['ci'][i][0],upper=v['ci'][i][1],n=v['n'],source=f'{tag}-gate.json')
        for task,v in gate.get('current_native_development',{}).items():
            anchor='C3ns-s11-half 原输入'
            rows.append([tag,anchor,LABEL[task],*metrics(v['metrics']),interval(v['delta'][0],v['ci'][0])])
            for i,k in enumerate(METRICS):
                add(section,'Δ'+k,v['delta'][i],model=tag,group=task,scope=anchor,
                    lower=v['ci'][i][0],upper=v['ci'][i][1],n=v['n'],source=f'{tag}-gate.json')
    if rows:
        chunks.append(table(['模型','参照','开发任务',*METRICS,'配对 ΔAUC [95% CI]'],rows))
    rows=[]
    titles={'asd':'ASD UM_1+YALE','adhd':'ADHD OHSU+NI','nyu':'ADHD NYU','ucla':'SZ COBRE'}
    for task,r in data.get('z5-external',{}).items():
        for cohort,v in r['scores'].items():
            label='原比例' if cohort=='original' else '1:1'
            rows.append([titles[task],label,v['n'],*metrics(v['metrics'])])
            for i,k in enumerate(METRICS):
                add(section,k,v['metrics'][i],model='Z5-allz',group=task,scope='外部',mode=label,n=v['n'],
                    lower=v['metric_ci95'][i][0],upper=v['metric_ci95'][i][1],source='z5-external.json')
    if rows:
        chunks.append(table(['Z5 外部组','口径','人数',*METRICS],rows))
    else:
        chunks.append('Z5 外部四组等待 E20，独立报告原比例与 1:1。')
    section='14'
    head('14','领域惯例对照','先完成开发五折，再编制外部报告。第 8 节 (a) 并入本节 B。')
    chunks.append('[逐项可行性与作者代码适配](对照可行性.md) · [逐篇文献证据](对照惯例核查.md)')
    gfm=data.get('fm14-gfm-checkpoint',{})
    if gfm:
        actual=gfm['actual']
        fraction=actual['matched_elements']/actual['total_elements']
        chunks.append(f"BrainGFM 官方 checkpoint SHA-256 为 {gfm['sha256']}。"
                      f"作者 strict=False 实际匹配 {actual['matched_tensors']}/{actual['total_tensors']} 个张量，"
                      f"按元素 {actual['matched_elements']:,}/{actual['total_elements']:,}（{fraction:.4%}），"
                      f"缺失 {', '.join(actual['missing'])}。AAL116 和 Power264 的合成前向已核。"
                      "正式评分等待能复核的作者节点顺序。")
        add(section,'BrainGFM 加载元素比例',fraction,model='BrainGFM',source='fm14-gfm-checkpoint.json')
    if data.get('fm14-gfm-adapter-smoke',{}).get('state')=='complete':
        chunks.append('BrainGFM 提示微调适配器已通过两轮合成数据检查。该回执只记录训练和内验证路径。')
    rows=[]
    for task in TASKS:
        r=data.get('fm14-inventory',{}).get(task,{})
        if r:
            rows.append([LABEL[task],r['n'],r['brain_gfm_atlas'],r['brain_gfm_available'],r['native_schaefer100']])
            add(section,'候选图谱覆盖',r['brain_gfm_available'],model='BrainGFM',group=task,
                atlas=r['brain_gfm_atlas'],n=r['n'],source='fm14-inventory.json')
            add(section,'已核实原生图谱覆盖',r['native_schaefer100'],model='BrainMass',group=task,
                atlas='Schaefer100',n=r['n'],source='fm14-inventory.json')
    if rows:
        chunks.append(table(['开发任务','签名人数','BrainGFM 候选图谱','候选覆盖','已核实原生 Schaefer100'],rows))
    rows=[]
    for task in TASKS:
        item=block.get('fm14',{}).get(f'FM14-{task}',{})
        if not item:
            continue
        measure=item.get('measure',{})
        value=measure.get('peak_reserved')
        peak=value/2**20 if value is not None else None
        progress=data.get(f'fm14-{task}-progress',{})
        step=(f"{progress['atlas']} 外折 {progress['outer_fold']} / 内折 {progress['inner_fold']} / "
              f"{progress['method']} / {progress['rate']:g}" if progress.get('state')=='fitting' else '—')
        rows.append([LABEL[task],'通过' if item['cpu_gate'] else '候排',
                     {'train':'训练中','measure':'显存实测','queued':'候排','complete':'完成',
                      'failed':'执行失败'}.get(item['state'],item['state']),
                     measure.get('atlas','—'),fmt(peak,1),item.get('gpu_mib','—'),step])
        if peak is not None:
            add(section,'显存实测峰值 MiB',peak,model='FM14-'+task,group=task,
                source=f'jobs/FM14-{task}/measure/peak.json')
    if rows:
        chunks.append(table(['B 配对任务','CPU 跨轮','状态','测量图谱','实测 MiB','登记 MiB','开发内折进度'],rows))
    rows=[]
    for task in TASKS:
        records=dict(data.get(f'fm14-{task}-paired',{}))
        for name in ('frozen','prompt'):
            if (p:=data.get(f'fm14-{task}-gfm-{name}')):
                records['BrainGFM '+name]=p
        for model,r in records.items():
            source=f'fm14-{task}-paired.json' if model in ('pretrained','random') else f'fm14-{task}-gfm-{model.split()[-1]}.json'
            for anchor,pair in r['comparisons'].items():
                rows.append([LABEL[task],model,anchor,*metrics(r['metrics']),interval(pair['delta'][0],pair['ci95'][0])])
                for i,k in enumerate(METRICS):
                    add(section,k,r['metrics'][i],model=model,group=task,n=r['n'],source=source)
                    add(section,'Δ'+k,pair['delta'][i],model=model,group=task,scope=anchor,n=r['n'],
                        lower=pair['ci95'][i][0],upper=pair['ci95'][i][1],source=source)
    if rows:
        chunks.append(table(['开发任务','模型','对照',*METRICS,'配对 ΔAUC [95% CI]'],rows))
    section='15'
    head(section,'内折选阈值补充报告',
         '固定 0.5、最大约登指数和内折敏感度至少 70% 时特异度最高的阈值并列。'
         '概率达到阈值即判阳性。目标并列取较高阈值，外折 AUC 始终用同一组连续概率。')
    names={'H1':'公共区 H1','Pearson':'原始 FC','random':'随机初始化'}
    rules={'0.5':'固定 0.5','youden':'约登','screen':'筛查'}
    keys=('AUC','ACC','BA','SEN','SPE')
    summary,fold_rows=[],[]
    solved=0
    for task in TASKS:
        source=f'threshold15-{task}'
        result=data.get(source,{})
        if result.get('state')!='complete':
            continue
        solved+=1
        for model,x in result['models'].items():
            add(section,'外折概率回放最大绝对误差',x['replay_max_abs'],model=model,group=task,source=source+'.json')
            for rule,rule_name in rules.items():
                rows=[r for r in x['rows'] if r['rule']==rule]
                assert len(rows)==5
                ok=sum(r['threshold'] is not None for r in rows)
                stats=[]
                for metric in keys:
                    if all(metric in r for r in rows):
                        values=[r[metric] for r in rows]
                        mu,sd=mean(values),stdev(values)
                        add(section,metric+' 五折均值',mu,model=model,scope=rule,group=task,n=result['n'],source=source+'.json')
                        add(section,metric+' 五折 SD',sd,model=model,scope=rule,group=task,n=result['n'],source=source+'.json')
                        template='{:.4f} ± {:.4f}' if metric=='AUC' else '{:.2%} ± {:.2%}'
                        stats.append(template.format(mu,sd))
                    else:
                        stats.append('—')
                summary.append([LABEL[task],names[model],rule_name,f'{ok}/5',*stats])
                for r in rows:
                    values=[]
                    for metric in ('threshold','inner_SEN','inner_SPE',*keys):
                        value=r.get(metric)
                        add(section,metric,value,model=model,scope=rule,group=task,mode=r['fold'],
                            n=r['n_inner'] if metric in ('threshold','inner_SEN','inner_SPE') else r['n_test'],
                            source=source+'.json')
                        values.append(fmt(value,8 if metric=='threshold' else 4) if metric in ('threshold','AUC')
                                      else f'{value:.2%}' if value is not None else '—')
                    if r['threshold'] is None:
                        values[0]='不可行'
                    fold_rows.append([LABEL[task],names[model],rule_name,r['fold'],*values])
    if summary:
        chunks.append(f'开发侧已验收 {solved}/3 病。历史文件保存了外折概率与拟合日志。'
                      '这次从同一冻结表示或 FC 缓存按原内三折回放，逐人核对了外折概率。'
                      '表中为等权五折均值 ± 样本 SD，ADHD AUC 沿用站内病例–对照对加权。'
                      '外折敏感度可以低于内折登记的 70% 门槛。')
        chunks.append(table(['开发任务','模型','阈值规则','可行外折',*keys],summary))
        chunks.append(table(['开发任务','模型','阈值规则','外折','阈值','内折 SEN','内折 SPE',*keys],fold_rows))
    else:
        chunks.append('开发侧 OOF 回放待服务器回执。')
    external=data.get('threshold15-external',{})
    ext_rows=[]
    for cohort,r in external.items():
        for model,report in r['models'].items():
            for row in report['rules']:
                rule=row['rule']
                values=[]
                for metric in ('threshold','inner_SEN','inner_SPE',*keys):
                    value=row.get(metric)
                    add(section,metric,value,model=model,scope=rule,group=cohort,mode='外部',
                        n=r['n'],source='threshold15-external.json')
                    values.append(fmt(value,8 if metric=='threshold' else 4) if metric in ('threshold','AUC')
                                  else f'{value:.2%}' if value is not None else '—')
                if row['threshold'] is None:
                    values[0]='不可行'
                ext_rows.append([r['label'],names[model],rules[rule],r['n'],*values])
    if ext_rows:
        chunks.append('外部原比例结果。用完整开发集三折 OOF 定阈值，再评估外部连续分数。'
                      '两个 ADHD 外部组共用开发侧阈值。')
        chunks.append(table(['外部组','模型','阈值规则','人数','阈值','内折 SEN','内折 SPE',*keys],ext_rows))
    if len(external)<4:
        chunks.append('外部结果待齐。阈值选择只在全部开发比较验收之后进行。')
    chunks.append('2L-half、Z1/Z2 的正式 REST2 和三病五项指标由第 1 节的读出表随行更新。')
    section='16'
    head(section,'2L-half 同种子、同更新步数复验',
         '2L-half 20 epoch（4,660 步）与同种子的 1 层 C3ns-half 配对。'
         '种子 11 沿用 AutoDL 排位，种子 12 等种子 11 开始实际更新后由学校派发。'
         '所有差值为 2 层减 1 层。')
    state=data.get('depth-s12-school',{})
    states={'cpu_preflight':'CPU 跨轮','waiting_for_measurement':'等学校显存短测',
            'waiting_for_s11':'等种子 11 开始训练','training':'学校训练中',
            'yielded_at_epoch':'轮末让卡','transferring':'检查点校验传输中',
            'complete':'检查点已校验','protected':'触发保护','failed':'执行失败',
            'upstream_stopped':'种子 11 先触发停止'}
    phase={'waiting_for_E20':'等 E20','rest2':'REST2 配对','public_H1':'公共区 H1',
           'complete':'读出齐全','readout_error':'读出待排查','training_stopped':'训练停止'}
    statuses=[]
    for seed in (11,12):
        p=data.get(f'depth-pair-s{seed}-progress',{})
        source=jobs.get('2L-half',{})
        status=status_labels(source.get('state','queued')) if seed==11 else states.get(state.get('state'),'待登记')
        statuses.append([seed,'AutoDL' if seed==11 else '学校 GPU'+state.get('card','0'),
                         status,phase.get(p.get('state'),'待开始')])
    chunks.append(table(['种子','机器','训练进度','CPU 读出'],statuses))
    if state.get('budget_mib',0):
        add(section,'登记显存 MiB',state['budget_mib'],model='2L-half-s12',scope='学校 GPU'+state['card'],
            source='depth-s12-school.json')
    rows, scores = [], []
    for seed in (11,12):
        prefix=f'depth-pair-s{seed}'
        curve=data.get(prefix+'-curve',{})
        for epoch,r in sorted(curve.items(),key=lambda item:int(item[0])):
            source=prefix+'-curve.json'
            rows.append([seed,epoch,r['steps'],*[fmt(v,2) for v in r['rest']],
                         interval(r['delta'],r['ci95'],1),*[fmt(v,6) for v in r['train_val_mse']]])
            for i,model in enumerate(('2L','1L')):
                add(section,'REST2 %',r['rest'][i],model=model,scope=f's{seed}',mode=epoch,n=72,source=source)
                add(section,'训练日志验证 MSE',r['train_val_mse'][i],model=model,scope=f's{seed}',
                    mode=epoch,n=191,source=source)
            add(section,'ΔREST2 点',r['delta'],model='2L−1L',scope=f's{seed}',mode=epoch,n=72,
                lower=r['ci95'][0],upper=r['ci95'][1],source=source)
        r=data.get(prefix,{})
        if not r:
            continue
        source=prefix+'.json'
        mse=r['mse']
        assert len(mse['value'])==2
        chunks.append(f"种子 {seed} 的 E20 固定 191 人 MSE 复评分为 "
                      f"{mse['value'][0]:.6f}（2 层）和 {mse['value'][1]:.6f}（1 层），"
                      f"同人差 {mse['delta']:+.6f} [{mse['ci95'][0]:+.6f}, {mse['ci95'][1]:+.6f}]。")
        for model,x in zip(('2L','1L'),mse['value']):
            add(section,'E20 复评 MSE',x,model=model,scope=f's{seed}',n=191,source=source)
        add(section,'ΔE20 复评 MSE',mse['delta'],model='2L−1L',scope=f's{seed}',n=191,
            lower=mse['ci95'][0],upper=mse['ci95'][1],source=source)
        for scope,group in r['scores'].items():
            for t,value in group.items():
                assert len(value['metrics'])==2
                for idx,metric in enumerate(METRICS):
                    pair=[arr[idx] for arr in value['metrics']]
                    lo,hi=value['ci95'][idx]
                    scores.append([seed,'公共区 H1' if scope=='public' else '原生展开',LABEL[t],metric,
                                   *[fmt(v) for v in pair],interval(value['delta'][idx],(lo,hi))])
                    for model,v in zip(('2L','1L'),pair):
                        add(section,metric,v,model=model,scope=f's{seed}/{scope}',group=t,n=value['n'],source=source)
                    add(section,'Δ'+metric,value['delta'][idx],model='2L−1L',scope=f's{seed}/{scope}',group=t,
                        n=value['n'],lower=lo,upper=hi,source=source)
    if rows:
        chunks.append(table(['种子','已保存轮','步数','2 层 REST2 %','1 层 REST2 %','ΔREST2 点 [95% CI]',
                             '2 层验证 MSE','1 层验证 MSE'],rows))
    if scores:
        chunks.append(table(['种子','读出','开发五折','指标','2 层','1 层','同人配对差 [95% CI]'],scores))
    section='17'
    head(section,'长训 REST2 保存点与 ΔBA 区间',
         '长训记录按每块 801 步保存，Clean 的等效轮按每 233 步折算。'
         '16,020 步的末轮为 68.76 个 Clean 等效轮。分数全部来自固定 72 人、固定遮挡和同一训练参考分母。')
    curve=data.get('long-clean-curve22',{})
    curve_progress=data.get('long-clean-curve22-progress',{})
    rows=[]
    for tag,points in curve.get('rows',{}).items():
        for r in points:
            rows.append([tag,r['block'],r['steps'],fmt(r['equivalent_epoch'],2),fmt(r['rest'],2)])
            for metric,key in (('REST2 %','rest'),('训练步数','steps'),('Clean 等效轮','equivalent_epoch'),('checkpoint SHA-256','sha')):
                add(section,metric,r[key],model=tag,mode=r['block'],n=72,source='long-clean-curve22.json')
    if rows:
        chunks.append(table(['模型','保存轮／块','步数','Clean 等效轮','REST2 %'],rows))
        if all(curve['rows'].get(t) for t in (MODEL,'C3ns-long-half')):
            long_clean_figure(curve,directory)
            chunks.append('![固定 72 人 REST2 对训练步数](task22-long-clean-rest2.svg)')
    else:
        chunks.append('REST2 逐档回执待同步。')
    missing=curve.get('missing_exact_steps',[])
    if missing:
        chunks.append('长训缺档的 5 轮等效步点为 '+'、'.join(f'{v:,}' for v in missing)+'，曲线仅标记已保存实际权重。')
    if tail:=curve.get('tail'):
        chunks.append('12,015 → 16,020 步的同人 REST2 变化为 '+interval(tail['delta'],tail['ci95'],1)+' 个百分点。')
        add(section,'末两档 ΔREST2 点',tail['delta'],model='C3ns-long-half',n=72,
            lower=tail['ci95'][0],upper=tail['ci95'][1],source='long-clean-curve22.json')
    elif curve_progress.get('state')=='scoring':
        chunks.append(f"正在复评分 {curve_progress['model']} 的保存轮 {curve_progress['block']}。")
    elif curve_progress.get('state')=='failed':
        chunks.append('逐档读出待排查，已核实的点见上表。')
    groups, seeds=[],[]
    endpoints={'asd':'ASD UM_1 + YALE','adhd':'ADHD OHSU + NI','nyu':'ADHD NYU','ucla':'SZ COBRE'}
    for result in data.get('ba-paired22',{}).get('rows',()):
        task=result['task']
        scope=result['scope']
        label=LABEL[task] if scope=='dev' else endpoints[task]
        scope_name='开发五折' if scope=='dev' else '外部原比例'
        for arm,row in result['runs'].items():
            kind=arm.split('-')[0]
            model={'public':'公共区 H1','native':'原生展开','random':'随机初始化公共区'}[kind]
            seed=arm.split('-')[-1] if '-' in arm else '11' if kind=='random' else '4 种子均值'
            target=seeds if '-' in arm else groups
            target.append([scope_name,label,result['n'],model,seed,f"{row['ba']:.2%}",
                           f"{result['pearson_ba']:.2%}",interval(row['delta'],row['ci95'],100)])
            for metric,value in (('BA',row['ba']),('原始 FC BA',result['pearson_ba']),('ΔBA',row['delta'])):
                ci=row['ci95'] if metric=='ΔBA' else (None,None)
                add(section,metric,value,model=arm,scope=scope,group=task,n=result['n'],
                    lower=ci[0],upper=ci[1],source='ba-paired22.json')
    if groups:
        chunks.append('阈值固定 0.5。开发等权外五折、按折内站点与诊断做人员自助。'
                      '外部用原比例人员自助。均为 2,000 次配对重抽。'
                      '四种子均值在同一组重抽样本内先平均种子差，区间反映人员抽样，四种子逐项结果同时给出。'
                      '随机初始化使用第 7 节同架构的种子 11 公共区读出。')
        fields_ba=['范围','任务或外部组','人数','读出','种子','BA','原始 FC BA','ΔBA 点 [95% CI]']
        chunks.append(table(fields_ba,groups))
        chunks.append(table(fields_ba,seeds))
    section='18'
    cap_arms={'J6-cap25':4660,'J6-cap25-eqClean':6195}
    if any(tag in jobs for tag in cap_arms):
        head(section,'ABCD 降权试验',
             '每步固定 12 名 Clean、4 名 ABCD。仍用原 FC 和 J5-eq-half 配方，种子 11。'
             '等曝光指 Clean 每人 20 次。两个预算各自采用 233 步预热及余弦调度。'
             'J5-eq-half 的每个窗口末批只有 5 人，同为 4,660 步时记录为 74,340 人次。'
             'J6 每步满 16 人，对应 74,560 人次。'
             '同人配对相对 C3ns-s11-half 和 J5-eq-half，放行判据沿用第 1.2 节的公共区 H1。')
        chunks.append('12-08 复核，两组原生概率已落盘。旧后台的进程内注册表缺少 ALLV，导入配对入口时抛出 ImportError。已用新进程从现有回执续接。详见[任务单 25](../task25/README.md)。')
        phases={'queued':'候排','started':'训练中','complete':'完训，CPU 读出待验收','failed':'停止'}
        audit=data.get('cap25-schedule-audit',{})
        status_rows,recon_rows,score_rows=[],[],[]
        for tag,steps in cap_arms.items():
            row=jobs.get(tag,{})
            result=data.get(f'{tag}-gate',{})
            failed=data.get(f'{tag}-error',{})
            phase=('读出已验收' if result.get('complete') else '旧读出失败，已接续；待验收' if failed else
                   '显存实测' if row.get('mode')=='measure' else phases.get(row.get('state'),'待核实'))
            distribution=audit.get(tag,{})
            def exposure(cohort):
                values=distribution.get(cohort,{})
                return '、'.join(f'{n} 次 × {count:,} 人' for n,count in sorted(values.items())) or '待核实'
            status_rows.append([tag,f'{steps:,}',exposure('clean'),exposure('abcd'),
                                '通过' if row.get('cpu_gate') else '待核实',phase,
                                row.get('current_epoch',row.get('epoch','—')),
                                row.get('current_step',row.get('steps','—')),
                                row.get('gpu_mib','—'),moment(row.get('eta'))])
            if distribution:
                for cohort in ('clean','abcd'):
                    for visits,count in distribution[cohort].items():
                        add(section,'训练采样次数',visits,model=tag,group=cohort,n=count,
                            source='cap25-schedule-audit.json')
            if not result.get('complete'):
                continue
            source=f'{tag}-gate.json'
            add(section,'checkpoint SHA-256',result['checkpoint_sha256'],model=tag,source=source)
            for ref,paired in result['anchors'].items():
                for name,value,delta,ci,n in (
                    ('REST2 %',result['rest'],paired['rest_delta'],paired['rest_ci'],72),
                    ('固定验证 MSE',result['mse'],paired['mse_delta'],paired['mse_ci'],191),
                ):
                    recon_rows.append([tag,ref,n,name,fmt(value,6 if n==191 else 2),
                                       '{:+.6f} [{:+.6f}, {:+.6f}]'.format(delta,*ci)
                                       if n==191 else interval(delta,ci)])
                    add(section,name,value,model=tag,scope=ref,n=n,source=source)
                    add(section,'Δ'+name,delta,model=tag,scope=ref,n=n,lower=ci[0],upper=ci[1],source=source)
                for scope,reports in (('公共区 H1',paired['tasks']),('原生展开',result['native'][ref])):
                    for task,entry in reports.items():
                        for i,metric in enumerate(METRICS):
                            lo,hi=entry['ci'][i]
                            value=entry['metrics'][i]
                            baseline=entry['reference'][i]
                            delta=entry['delta'][i]
                            shown=(fmt(value),fmt(baseline)) if i==0 else (f'{value:.2%}',f'{baseline:.2%}')
                            score_rows.append([tag,scope,LABEL[task],ref,entry['n'],metric,*shown,
                                               interval(delta,(lo,hi),1 if i==0 else 100)])
                            add(section,metric,value,model=tag,scope=scope,group=task,mode=ref,n=entry['n'],source=source)
                            add(section,'参照 '+metric,baseline,model=tag,scope=scope,group=task,mode=ref,n=entry['n'],source=source)
                            add(section,'Δ'+metric,delta,model=tag,scope=scope,group=task,mode=ref,
                                n=entry['n'],lower=lo,upper=hi,source=source)
            gate='通过' if result['promote'] else '未通过'
            chunks.append(f'{tag} 的第 1.2 节判据为**{gate}**，REST2 条件'
                          +('满足' if result['rest_rule'] else '未满足')+'，三病 AUROC 条件'
                          +('满足。' if result['auc_rule'] else '未满足。'))
        chunks.append(table(['作业','总步数','Clean','ABCD','CPU 跨轮','进度','轮','累计步','登记 MiB','预计时间'],status_rows))
        if recon_rows:
            chunks.append(table(['作业','参照','人数','指标','作业值','配对差 [95% CI]'],recon_rows))
        if score_rows:
            chunks.append(table(['作业','读出','开发五折','参照','人数','指标','作业值','参照值',
                                 '配对差 [95% CI，阈值指标为百分点]'],score_rows))
    section='19'
    progress=data.get('multiview19-progress',{})
    if progress:
        phase={'dev':'开发五折进行中','external':'开发五折已完成，正在做外部报告',
               'complete':'开发及外部读出均已完成','failed':'读出中止，待核对日志'}
        verified=data.get('multiview19-audit',{})
        text=phase.get(progress['state'],'等待回执')
        if verified.get('development_cells')==12:
            text='开发五折四个种子均已完成，三病各 4/4。'
            external=data.get('multiview19-external',{})
            count=sum(len(panels['public/original']['seeds']) for panels in external.values())
            if count==16:
                text+='四组外部队列、四个种子均已完成（16/16）。'
            elif progress['state']=='failed':
                text+=f"外部汇总止于 {progress.get('reason','待核验')}，已形成 {count}/16 项汇总。"
            else:
                text+=f'外部汇总进行中，已形成 {count}/16 项汇总。'
        head(section,'现行模型四种子多图谱读出',text)
        chunks.append('沿用每名受试者原外折。概率加权用各图 H1 的训练侧折外概率拟合类别等权、无截距的 LR（C=1）。'
                      '单图直接使用该图概率。(R) 按脑区覆盖作表示平均，(W) 在训练折内联合选择网格权重和 H1 的 C。'
                      '外部仅用于报告泛化，沿用开发侧折号拟合，原比例与 1:1 并列。')
        if workers:=progress.get('workers'):
            stages={'native_encoding':'提取原生表示','fitting':'拟合并核对','summarizing':'汇总并保存',
                    'complete':'已完成本阶段'}
            chunks.append(table(['种子','阶段','任务','图谱','当前进度'],[
                [seed,stages.get(r.get('state'),'等待'),LABEL.get(r.get('name'),r.get('name','—')),
                 r.get('atlas','—'),f"{r['done']}/{r['total']}" if 'done' in r else '—']
                for seed,r in workers.items()]))
        test_labels={'asd':'ASD UM_1+YALE','adhd':'ADHD OHSU+NI','nyu':'ADHD NYU','ucla':'SZ COBRE'}
        design_labels={'all':'开发全体','dual718':'开发双图子集','original':'外部原比例','balanced':'外部 1:1'}
        method_labels={'b':'(b) 图谱优先','c':'(c) 概率加权','R':'(R) 表示平均','W':'(W) 加权平均'}
        for phase_key in ('dev','external'):
            receipt=f'multiview19-{phase_key}'
            absolute,paired_rows=[],[]
            for task,r in data.get(receipt,{}).items():
                task_name=(LABEL if phase_key=='dev' else test_labels)[task]
                for key,panel in r.items():
                    scope,subset=key.split('/')
                    readout='公共区' if scope=='public' else '原生展开'
                    n=panel['n']
                    for method in (m for m in ('b','c','R','W') if m in panel['methods']):
                        entry=panel['methods'][method]
                        prefix=[task_name,design_labels[subset],n,readout,method_labels[method]]
                        absolute.append([*prefix,f"{entry['mean'][0]:.4f} ± {entry['sd'][0]:.4f}",
                                         *[f'{a:.2%} ± {b:.2%}' for a,b in zip(entry['mean'][1:],entry['sd'][1:])]])
                        if method!='b':
                            paired_rows.append([*prefix,*[interval(v,ci,1 if i==0 else 100)
                                                          for i,(v,ci) in enumerate(zip(entry['delta'],entry['ci95']))]])
                        for i,metric in enumerate(METRICS):
                            record_fields=dict(model='C3ns-half',scope=key,group=task,mode=method,n=n,
                                               source=receipt+'.json')
                            add(section,metric,entry['mean'][i],**record_fields)
                            add(section,metric+' 种子 SD',entry['sd'][i],**record_fields)
                            lo,hi=entry['ci95'][i]
                            add(section,'Δ'+metric,entry['delta'][i],lower=lo,upper=hi,**record_fields)
                            for seed,point in panel['seeds'].items():
                                seed_fields={**record_fields,'model':f'C3ns-s{seed}-half'}
                                add(section,metric,point['metrics'][method][i],**seed_fields)
                                a,b=point['intervals'][method][i]
                                add(section,'Δ'+metric,point['delta'][method][i],lower=a,upper=b,**seed_fields)
            if absolute:
                table_fields=['队列','口径','人数','读出','规则']
                chunks.append('四种子均值 ± 种子 SD。逐种子指标和配对区间见汇总 CSV。')
                chunks.append(table([*table_fields,*METRICS],absolute))
                chunks.append('以下差值相对同一读出的 (b)，用相同人员重抽 2,000 次后再对种子取平均。'
                              '阈值指标的配对差和区间以百分点表示。')
                chunks.append(table([*table_fields,*(f'Δ{m} [95% CI]' for m in METRICS)],paired_rows))
    section='20'
    tag='ALLV-C3ns-half'
    sampling=data.get('allviews20-sampling',{})
    if sampling:
        row=jobs.get(tag,{})
        phase={'queued':'正式训练候排','started':'正式训练中','complete':'已完训，读出按回执更新',
               'failed':'作业停止，需核对服务器回执'}
        current='显存实测中' if row.get('mode')=='measure' else phase.get(row.get('state'),'待核实')
        head(section,'全部图谱作为预训练输入',current)
        chunks.append('保持种子 11 原名单、步序、4,660 步与 191 人验证。'
                      '每人所有可用图谱各输入一次，损失先按人内图谱平均、再按人平均。'
                      '保留基线的每轮末批 5 人。')
        hist=[]
        for key,label in (('full_batch_graphs','完整批次（16 人）'),('tail_batch_graphs','每轮末批（5 人）')):
            counts={int(k):v for k,v in sampling[key].items()}
            hist.append([label,sum(counts.values()),min(counts),max(counts),
                         f'{sum(x*n for x,n in counts.items())/sum(counts.values()):.2f}'])
            for graphs,count in sorted(counts.items()):
                add(section,'单步图数',graphs,model=tag,scope=key,n=count,source='allviews20-sampling.json')
        chunks.append(table(['批次','步数','最少图数','最多图数','平均图数'],hist))
        cpu='通过' if row.get('cpu_gate') else '待验收'
        chunks.append(f'CPU 跨轮恢复{cpu}。正式训练排在已登记的既有作业后。')
        if ahead:=data.get('allviews20-order',{}).get('ahead'):
            chunks.append('排在前面的作业为 '+'、'.join(ahead)+'。')
        if measured:=row.get('measured'):
            labels={'nodes':'总节点数最大','padded':'注意力填充量最大'}
            chunks.append(table(['实测批次','人数','图数','节点数','峰值 MiB'],
                                [[labels[k],v['people'],v['graphs'],v['nodes'],v['peak_reserved']//2**20]
                                 for k,v in measured.items()]))
            for k,v in measured.items():
                add(section,'显存峰值 MiB',v['peak_reserved']//2**20,model=tag,
                    scope=k,n=v['people'],source='jobs/ALLV-C3ns-half/measure/peak.json')
        if curve:=data.get('allviews20-curve'):
            rows=[]
            for epoch,r in sorted(curve.items(),key=lambda a:int(a[0])):
                rows.append([epoch,r['steps'],*[fmt(v,2) for v in r['rest']],
                             interval(r['delta'],r['ci95'])])
                add(section,'ΔREST2 点',r['delta'],model=tag,mode=epoch,n=72,
                    lower=r['ci95'][0],upper=r['ci95'][1],source='allviews20-curve.json')
                for name,v in zip((tag,MODEL),r['rest']):
                    add(section,'REST2 %',v,model=name,mode=epoch,n=72,source='allviews20-curve.json')
            chunks.append(table(['保存轮','步数','ALLV REST2 %','C3ns REST2 %','ΔREST2 点 [95% CI]'],rows))
        if results:=data.get('allviews20'):
            mse=results['mse']
            chunks.append(table(['人数','ALLV 验证 MSE','C3ns 验证 MSE','同人配对差 [95% CI]'],
                                [[191,*[fmt(v,6) for v in mse['value']],
                                  '{:+.6f} [{:+.6f}, {:+.6f}]'.format(mse['delta'],*mse['ci95'])]]))
            for name,v in zip((tag,MODEL),mse['value']):
                add(section,'验证 MSE',v,model=name,n=191,source='allviews20.json')
            add(section,'Δ验证 MSE',mse['delta'],model=tag,n=191,lower=mse['ci95'][0],
                upper=mse['ci95'][1],source='allviews20.json')
            rows=[]
            for scope,reports in results['scores'].items():
                readout='公共区 H1' if scope=='public' else '原生展开'
                for task,r in reports.items():
                    for i,metric in enumerate(METRICS):
                        a,b=(m[i] for m in r['metrics'])
                        rows.append([readout,LABEL[task],r['n'],metric,fmt(a) if i==0 else f'{a:.2%}',
                                     fmt(b) if i==0 else f'{b:.2%}',
                                     interval(r['delta'][i],r['ci95'][i],1 if i==0 else 100)])
                        for name,v in ((tag,a),(MODEL,b)):
                            add(section,metric,v,model=name,scope=scope,group=task,n=r['n'],source='allviews20.json')
                        lo,hi=r['ci95'][i]
                        add(section,'Δ'+metric,r['delta'][i],model=tag,scope=scope,group=task,n=r['n'],
                            lower=lo,upper=hi,source='allviews20.json')
            chunks.append(table(['读出','开发任务','人数','指标','ALLV','C3ns','配对差 [95% CI]'],rows))
    section='21'
    progress=data.get('simsiam-cross20-progress',{})
    if progress:
        receipt='simsiam-cross20' if 'simsiam-cross20' in data else 'simsiam-cross20.partial'
        phase={'complete':'ASD、UCLA 均已完成','failed':'评估停止，需核对日志','fitting':'正在拟合双图谱开发读出'}
        head(section,'SimSiam 与跨图谱下游读出',phase.get(progress['state'],'等待回执'))
        chunks.append('ASD 718 人，UCLA 171 人。两种模型均为种子 11 的 E20，沿用双图谱人员原外折。'
                      '单图训练换图评分的 C 只用源图谱内折选择。(c)、(R)、(W) 也在同一批双图谱人员上重拟。')
        rows=[]
        for task,r in data.get(receipt,{}).items():
            for mode,v in r['rows'].items():
                for i,metric in enumerate(METRICS[:3]):
                    a,b=(m[i] for m in v['metrics'])
                    rows.append([LABEL[task],r['n'],mode,metric,fmt(a) if i==0 else f'{a:.2%}',
                                 fmt(b) if i==0 else f'{b:.2%}',
                                 interval(v['delta'][i],v['ci95'][i],1 if i==0 else 100)])
                    for name,x in zip(r['models'],(a,b)):
                        add(section,metric,x,model=name,scope=mode,group=task,n=r['n'],source=receipt+'.json')
                    lo,hi=v['ci95'][i]
                    add(section,'Δ'+metric,v['delta'][i],model='C3−C3ns',scope=mode,group=task,
                        n=r['n'],lower=lo,upper=hi,source=receipt+'.json')
        if rows:
            chunks.append(table(['开发队列','双图人数','读出','指标','含 SimSiam','去 SimSiam',
                                 '配对差 [95% CI]'],rows))
    fusion=data.get('task24-fusion',[])
    ticket=data.get('task24-fusion-progress',{})
    if fusion or ticket:
        section='22'
        head(section,'现行模型的可学习融合（任务单 24）',
             f"正式开发回执 {len(fusion)}/12。先做种子 11、12，再补 13、14。")
        chunks.append('各组冻结 C3ns-half E20。ASD 718 人用原版 CC200 主图和 AAL116；ADHD 用 Power264 作主图，'
                      'PKU 的 AAL116sphere 和 CC200sphere 共用注意力与门控，KKI 只有 Power264 并直接过分类头；'
                      'UCLA 171 人用 Power264 和 AAL116sphere。辅助图在主图节点有空间重叠时才纳入，三图时逐节点平均两个辅助贡献。'
                      '注意力为 32 维，AdamW 学习率 1e−4，batch 8，训练随机移除整组辅助图概率 0.25。'
                      '同一套外五折，内折用验证损失选轮次和正则（0.001、0.01、0.1）。')
        chunks.append('F-B 在原生主图上合并，再展开接线性头。四种参照沿用公共区 H1；ASD 的参照在同一 718 人上重新内选和拟合。'
                      '阈值 0.5，AUC 在折内按同站点病例对照数加权。配对区间按外折、站点和诊断分层作 2,000 次重抽。')
        if ticket.get('state')=='waiting':
            chunks.append(f"AutoDL 候排，等待 {ticket['resource']}。")
        labels={'all':'总体','PKU_multi':'PKU 多图','KKI_single':'KKI 单图'}
        names={'FB':'F-B','b':'单套（功能图谱优先）','R':'表示平均','W':'加权平均','c':'概率加权'}
        score_rows, paired_rows=[],[]
        for job in fusion:
            seed=job['seed']; task=job['task']
            source=f"C3ns-s{seed}-half-{task}.json"
            for scope,panel in job['panels'].items():
                n=panel['n']; caption=labels[scope]
                for key,values in panel['metrics'].items():
                    score_rows.append([seed,LABEL[task],caption,n,names[key],*metrics(values)])
                    for metric,v in zip(METRICS,values):
                        add(section,metric,v,model=f's{seed}',scope=scope,group=task,mode=key,n=n,source=source)
                for key,rec in panel['paired'].items():
                    delta,ci=rec['delta'],rec['ci95']
                    paired_rows.append([seed,LABEL[task],caption,n,names[key],interval(delta[0],ci[0]),
                                        interval(delta[1],ci[1],100)])
                    for j,metric in enumerate(METRICS[:2]):
                        add(section,'Δ'+metric,delta[j],model=f's{seed}',scope=scope,group=task,
                            mode='FB-'+key,n=n,source=source,lower=ci[j][0],upper=ci[j][1])
        if score_rows:
            chunks.append(table(['种子','开发集','人群','人数','读出',*METRICS],score_rows))
            chunks.append(table(['种子','开发集','人群','人数','F-B 的参照','ΔAUC [95% CI]',
                                 'ΔACC 百分点 [95% CI]'],paired_rows))
    with (directory/'追问排查.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(csv_rows)
    return '\n\n'.join(chunks)
