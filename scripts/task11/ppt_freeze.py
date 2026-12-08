"""Materialize slide-source CSVs from the immutable, aggregate-only meeting snapshot."""
import csv
from datetime import datetime, timedelta, timezone

CUTOFF = 1796616000
BEIJING = timezone(timedelta(hours=8))
METRICS = ('AUROC', 'ACC@0.5', '平衡准确率', '敏感度', '特异度')
MODELS = ('B', 'C3-half', 'C3ns-half', '原始 Pearson', '切空间')
DEVELOPMENT = {'asd': 'ASD', 'adhd': 'ADHD 站内', 'ucla': 'UCLA'}
EXTERNAL = {'asd': 'ASD UM_1 + YALE', 'adhd': 'ADHD OHSU + NI', 'nyu': 'ADHD NYU',
            'ucla': 'SZ COBRE', 'asd-cc': 'ASD 强制 CC200 × 未见站点'}
BENCHMARKS = {**{t:t for t in MODELS}, '原始 Pearson':'原始 Pearson + LR',
              '切空间':'切空间（折内参考点）+ LR'}
FINISHED = '已验证'
ACTIVE = '进行中'
PENDING = '待验证'
FIELDS = ('cohort','model','reference','metric','value','seed_sd','ci_low','ci_high',
          'n_people','n_seeds','registered','status','detail','source')
SNAPSHOT = 'task11-noon-1207.json'
EARLIER = 'weekend-results.json'


def pointer(*parts, file=SNAPSHOT):
    return file + '#/' + '/'.join(str(p).replace('~', '~0').replace('/', '~1') for p in parts)


class Sheet:
    def __init__(self, filename, title):
        self.filename, self.title = filename, title
        self.rows = []

    def row(self, model, metric, value=None, *, source, cohort='', reference='', sd=None,
            ci=None, n=None, k=None, registered=None, status=FINISHED, detail=''):
        lo, hi = ci if ci is not None else (None, None)
        if isinstance(value, bool):
            value = '是' if value else '否'
        self.rows.append(dict(zip(FIELDS, (cohort,model,reference,metric,value,sd,lo,hi,
                                           n,k,registered,status,detail,source))))

    def metrics(self, model, labels, values, *, source, sd=None, ci=None, **kwargs):
        for i, label in enumerate(labels):
            self.row(model,label,values[i],sd=sd[i] if sd is not None else None,
                     ci=ci[i] if ci is not None else None,source=source,**kwargs)

    def write(self, directory):
        with (directory/self.filename).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)


def development(agg):
    sheet=Sheet('development.csv','开发集五折')
    data=agg['review15_development']
    for model in ('C3-half','C3ns-half','B','原始 Pearson','切空间'):
        key=BENCHMARKS[model]
        for t,label in DEVELOPMENT.items():
            record=data['means'].get(key,{}).get(t)
            src=pointer('review15_development','means',key,t)
            if not record:
                sheet.row(model,'状态',cohort=label,status=PENDING,source=src)
                continue
            sheet.metrics(model,METRICS,record['mean'],sd=record['sd'],cohort=label,
                          n=data['tasks'][t],k=record['k'],registered=record['registered'],source=src)
    for t,label in DEVELOPMENT.items():
        if t in data['runs'].get('B11',{}):
            sheet.metrics('B11',METRICS,data['runs']['B11'][t],cohort=label,n=data['tasks'][t],k=1,
                          source=pointer('review15_development','runs','B11',t))
    return sheet


def external(agg):
    data=agg['task16_external']
    sheets=[]
    paired=Sheet('external-paired.csv','外部配对差')
    for key, filename, title in ((None,'external-original.csv','外部分类（原比例）'),
                                  ('balanced','external-balanced.csv','外部分类（1:1）')):
        sheet=Sheet(filename,title)
        sheets.append(sheet)
        for model in data['groups']:
            for task,label in EXTERNAL.items():
                group=data['means'].get(model,{}).get(task)
                record=group if key is None else group.get(key) if group else None
                name=('task16_external','means',model,task,*([key] if key else []))
                if not record:
                    states=[data['status'].get(tag,{}).get('state') for tag in data['groups'][model]]
                    if task!='asd-cc' or model=='切空间':
                        task_progress=bool((agg.get('task15_tg1',{}).get(model) or {}).get('state') in
                                           ('running','readout'))
                        if task=='asd-cc' and model=='切空间':
                            task_progress='在跑' in data.get('cc200_supplement',{}).get('state','')
                        sheet.row(model,'状态',cohort=label,source=pointer(*name),
                                  status=ACTIVE if 'running' in states or task_progress else PENDING)
                    continue
                count=data['balanced'][task]
                n=count['n'] if key else count['original_n']
                k, registered=group['k'], group['registered']
                detail='部分种子已验证' if k<registered else ''
                sheet.metrics(model,METRICS,record['mean'],sd=record['sd'],ci=record.get('ci95'),
                              n=n,k=k,registered=registered,cohort=label,source=pointer(*name),detail=detail)
                for anchor,match in record['paired'].items():
                    paired.metrics(model,tuple('Δ'+m for m in METRICS[:3]),match['delta'],
                                   ci=match['ci95'],n=n,k=k,registered=registered,reference=anchor,
                                   cohort=f'{label}｜{title}',source=pointer(*name,'paired',anchor))
    for model,record in data['hcp_means'].items():
        sheets[0].metrics(model,('REST2 解释率（%）','REST2 MSE'),record['mean'],
                          sd=record['sd'],n=73,k=record['k'],registered=record['registered'],
                          cohort='HCP-Aging',source=pointer('task16_external','hcp_means',model))
    for model,record in data['hcp'].items():
        sheets[0].row(model,'REST2 解释率（%）',record['explained'],ci=record['ci95'],n=record['n'],k=1,
                      cohort='HCP-Aging',source=pointer('task16_external','hcp',model))
    for model in ('B11','Pearson','Tangent'):
        rec=data['runs'].get(model,{}).get('asd-cc',{})
        if 'metrics' in rec:
            for sheet,section in zip(sheets,(rec,rec['balanced'])):
                part=('balanced',) if section is not rec else ()
                sheet.metrics(model,METRICS,section['metrics'],ci=section['ci95'],n=section['n'],k=1,
                              cohort=EXTERNAL['asd-cc'],source=pointer('task16_external','runs',model,'asd-cc',*part))
    return (*sheets,paired)


def ready_eval(agg, old, tag):
    if tag in agg and 'completed' in agg[tag]:
        rec=agg[tag]
        return rec['tasks'],rec['reconstruction'],(tag,'tasks'),(tag,'reconstruction'),SNAPSHOT
    rec=old['eval'].get(tag, {})
    return rec,rec.get('reconstruction',{}),('eval',tag),('eval',tag,'reconstruction'),EARLIER


def run_metrics(sheet, tag, disease, reconstruction, dsrc, rsrc, *, file=SNAPSHOT, detail=''):
    for t,label in DEVELOPMENT.items():
        if t not in disease:
            continue
        row=disease[t]
        sheet.metrics(tag,METRICS[:2],[row['auc'],row['acc']],n=row['n'],k=1,cohort=label,detail=detail,
                      source=pointer(*dsrc,t,file=file))
    for key,name,n in [('rest','REST2 Pearson 解释率（%）',72),('mse','固定验证 Pearson MSE',191)]:
        if key in reconstruction:
            sheet.row(tag,name,reconstruction[key],n=n,k=1,source=pointer(*rsrc,key,file=file),detail=detail)


def paired_metrics(sheet, tag, ref, record, path, *, detail=''):
    for t,label in DEVELOPMENT.items():
        val=record.get(t)
        if val and 'delta' in val and 'ci' in val:
            sheet.metrics(tag,('ΔAUROC','ΔACC@0.5'),val['delta'][:2],ci=val['ci'][:2],reference=ref,
                          n=val.get('n'),cohort=label,source=pointer(*path,t),detail=detail)
    if record.get('rest_difference_pp'):
        value,lo,hi=record['rest_difference_pp']
        sheet.row(tag,'ΔREST2（百分点）',value,ci=(lo,hi),n=72,reference=ref,
                  source=pointer(*path,'rest_difference_pp'),detail=detail)


def depth(agg, old):
    sheet=Sheet('tg1-depth.csv','TG1 与层数')
    tags={'D0':0,'C3':1,'B11':2,'C4':4}
    tags.update({tag:1 for tag in agg.get('task15_seeds',{})})
    for tag,layers in tags.items():
        rec,recon,ds,rs,file=ready_eval(agg,old,tag)
        if tag=='C4':
            sheet.row(tag,'状态',status=PENDING,detail='原 4 层 E4 失稳停止，无 E20',source='M4.md')
            continue
        run_metrics(sheet,tag,rec,recon,ds,rs,file=file,detail=f'{layers} 层')
        for event in agg.get('task15_seeds',{}).get(tag,{}).get('mse_jumps',[]):
            sheet.row(tag,'固定验证 MSE 偏离轮',event,source=pointer('task15_seeds',tag,'mse_jumps'))
    for tag,run in agg['task15_tg1'].items():
        state=run['state']
        status=FINISHED if state=='accepted' else ACTIVE if state in ('running','readout') else PENDING
        path=('task15_tg1',tag)
        sheet.row(tag,'状态',source=pointer(*path),status=status,detail=state)
        sheet.row(tag,'已保存轮',run['epoch'],status=status,source=pointer(*path,'epoch'))
        if run.get('estimated_e20'):
            time=datetime.fromtimestamp(run['estimated_e20'],BEIJING).isoformat(timespec='minutes')
            sheet.row(tag,'E20 估计（北京时间）',time,status=ACTIVE,source=pointer(*path,'estimated_e20'))
        if run.get('tangent_mse') is not None:
            sheet.row(tag,'固定验证切空间 MSE',run['tangent_mse'],n=191,status=status,
                      detail='对应已保存轮，E20 后才作正式终点',source=pointer(*path,'tangent_mse'))
        if state=='accepted':
            row=agg[tag]
            run_metrics(sheet,tag,row['tasks'],row['reconstruction'],(tag,'tasks'),(tag,'reconstruction'),
                        detail='1 层，单种子初步')
            if row.get('rest_tangent'):
                value=row['rest_tangent']
                sheet.row(tag,'REST2 切空间解释率（%）',value['explained'],ci=value['ci95'],n=value['n'],
                          detail='1 层，单种子初步',source=pointer(tag,'rest_tangent'))
            for ref, rec in row['controls'].items():
                if ref.startswith(('C3-s','C3ns-s')):
                    paired_metrics(sheet,tag,ref,rec,(tag,'controls',ref),detail='同配方 Pearson 目标参照')
    return sheet


def identity(agg):
    sheet=Sheet('task17.csv','任务单 17 · 认人对比 λ')
    for tag,row in agg['task17'].items():
        state=row['state']
        status=FINISHED if state=='complete' else ACTIVE if state in ('readout','running','gpu_gate') else PENDING
        path=('task17',tag)
        sheet.row(tag,'状态',status=status,reference=row['main'],detail=state,source=pointer(*path))
        sheet.row(tag,'λ',row['weight'],status=status,source=pointer(*path,'weight'))
        for i,epoch in enumerate(row['history']):
            for metric,value in epoch.items():
                if metric not in ('updates','epoch') and value is not None:
                    sheet.row(tag,metric,value,cohort=f'E{epoch["epoch"]}',detail='单种子训练日志',
                              source=pointer(*path,'history',i,metric))
        run_metrics(sheet,tag,row.get('tasks',{}),row.get('reconstruction',{}),(*path,'tasks'),
                    (*path,'reconstruction'),detail='单种子初步')
        for metric,value in row.get('identity',{}).items():
            sheet.row(tag,metric,value,n=72,k=1,cohort='跨扫描认人',source=pointer(*path,'identity',metric))
        for ref, metrics in row.get('contrasts',{}).items():
            for metric,(value,lo,hi) in metrics.items():
                sheet.row(tag,'Δ'+metric,value,ci=(lo,hi),n=72,k=1,cohort='跨扫描认人',
                          reference=ref,source=pointer(*path,'contrasts',ref,metric))
        for ref, rec in row.get('scores',{}).items():
            paired_metrics(sheet,tag,ref,rec,(*path,'scores',ref),detail='单种子初步')
        verdict=row.get('decision')
        if verdict:
            decision='强成功' if verdict['strong'] else '有效' if verdict['effective'] else '未达有效'
            sheet.row(tag,'登记判据',decision,source=pointer(*path,'decision'),reference=row['main'])
            for metric in ('rest_difference_pp','lower_ci_top1','nonsaturated'):
                sheet.row(tag,metric,verdict[metric],reference=row['main'],source=pointer(*path,'decision',metric))
    return sheet


def complementarity(agg):
    sheet=Sheet('task18.csv','任务单 18 · ASD 多图谱互补性')
    data=agg.get('task18')
    if not data:
        p=agg.get('task18_progress',{})
        state=p.get('phase','待启动或复核')
        is_live=state in ('source_gate','download_and_qc','prepared','scoring')
        detail='，'.join(str(p[k]) for k in ('atlas','done','total') if k in p)
        sheet.row('原始 FC 多图谱','状态',status=ACTIVE if is_live else PENDING,
                  detail=state+(' '+detail if detail else ''),source=pointer('task18_progress'))
        return sheet
    path=('task18',)
    for atlas,row in data['coverage'].items():
        for metric in ('n','regions','n_ge_t'):
            sheet.row(atlas,metric,row[metric],source=pointer(*path,'coverage',atlas,metric))
        if row['frames']:
            times=sorted(map(int,row['frames']))
            sheet.row(atlas,'时间点 T 最小–最大',f'{times[0]}–{times[-1]}',source=pointer(*path,'coverage',atlas,'frames'))
    if not data['main']:
        sheet.row('全部图谱','同人主比较',status=PENDING,detail='类别覆盖不足',source=pointer(*path,'main'))
    for mode,rec in data['main'].items():
        part=(*path,'main',mode)
        for name in ('partial','two_partial','partial_delta_pp','highest_observed_single'):
            sheet.row('全部图谱',name,rec[name],n=rec['n'],cohort=mode,source=pointer(*part,name))
        for method,counts in [('全部图谱','wrong_counts'),('AAL116 + CC200','two_wrong_counts')]:
            for n,count in enumerate(rec[counts]):
                sheet.row(method,f'错 {n} 图人数',count,n=rec['n'],cohort=mode,source=pointer(*part,counts,n))
        for model,row in rec['scores'].items():
            for metric,value in row['metrics'].items():
                sheet.row(model,metric,value,cohort=mode,n=rec['n'],source=pointer(*part,'scores',model,'metrics',metric))
            sheet.row(model,'ΔAUROC',row['delta']['auc'],ci=row['delta_ci95']['auc'],cohort=mode,n=rec['n'],
                      reference='内折择优单图',source=pointer(*part,'scores',model))
        for name,pair in rec['pairwise'].items():
            for metric,value in pair.items():
                if metric in ('kappa','score_r'):
                    sheet.row(name,metric,value,n=rec['n'],cohort=mode,source=pointer(*part,'pairwise',name,metric),
                              status=FINISHED if value is not None else PENDING)
        for name in ('condition_a','condition_b','pass_both'):
            sheet.row('全部图谱',name,rec[name],cohort=mode,n=rec['n'],source=pointer(*part,name))
    for atlas,records in data.get('available',{}).items():
        for mode,row in records.items():
            if mode=='unavailable':
                sheet.row(atlas,'状态',cohort='各图谱可用人员',status=PENDING,
                          detail='类别覆盖不足',source=pointer(*path,'available',atlas,mode))
                continue
            for metric,value in row['metrics'].items():
                sheet.row(atlas,metric,value,n=row['n'],cohort=mode+'｜各图谱可用人员',
                          source=pointer(*path,'available',atlas,mode,'metrics',metric))
    return sheet


def abcd(agg,old):
    sheet=Sheet('task19.csv','任务单 19 · ABCD 排查')
    data=agg['task19']
    for pos,row in enumerate(data.get('distribution',{}).get('groups',[])):
        cohort=row['dataset']+' / '+row['atlas']
        for metric in ('whole_r','edge_sd','median_row_r','low_rows'):
            lo,mid,hi=row[metric]
            sheet.row('训练 FC',metric,mid,n=row['n'],cohort=cohort,detail=f'IQR [{lo}, {hi}]',
                      source=pointer('task19','distribution','groups',pos,metric))
        sheet.row('训练 FC','至少一行低均值比例',row['any_low']/row['n'],n=row['n'],cohort=cohort,
                  source=pointer('task19','distribution','groups',pos))
    for atlas,row in data.get('cka',{}).get('atlas',{}).items():
        sheet.row('J5-B','线性 CKA',row['cka'],cohort='UCLA / '+atlas,n=row['n'],reference='C2',
                  source=pointer('task19','cka','atlas',atlas,'cka'))
    for tag,groups in data.get('fixed',{}).get('models',{}).items():
        for group,row in groups.items():
            sheet.row(tag,'固定验证分库 MSE',row['mse'],cohort=group,n=row['n'],
                      source=pointer('task19','fixed','models',tag,group))
    for tag in ('C2','J5-B','J5-temp','C3ns-s11-half'):
        rec,reconstruction,ds,rs,file=ready_eval(agg,old,tag)
        run_metrics(sheet,tag,rec,reconstruction,ds,rs,file=file,
                    detail='2×2 Clean / 4,660 步参照' if tag.startswith('C3ns') else '旧配方')
    sheet.row('J5-eq','状态',status=PENDING,detail='旧臂 E10 偏离，结果作废',source='ABCD.md')
    for tag,row in data['arms'].items():
        path=('task19','arms',tag)
        state=row['state']
        status=FINISHED if state=='读出已验收' else ACTIVE if state.startswith(('在跑','E20 已保存')) else PENDING
        sheet.row(tag,'状态',status=status,detail=state,source=pointer(*path))
        for k,field in [('people','训练人数'),('total','登记总步数')]:
            sheet.row(tag,field,row['spec'][k],status=status,detail='登记值',source=pointer(*path,'spec',k))
        for k,field in [('completed_blocks','已保存轮'),('budget_updates','已更新步数')]:
            if row.get(k) is not None:
                sheet.row(tag,field,row[k],status=status,source=pointer(*path,k))
        if row.get('eta'):
            time=datetime.fromtimestamp(row['eta'],BEIJING).isoformat(timespec='minutes')
            sheet.row(tag,'E20 估计（北京时间）',time,status=ACTIVE,source=pointer(*path,'eta'))
        run_metrics(sheet,tag,row.get('disease',{}),row.get('reconstruction',{}),(*path,'disease'),
                    (*path,'reconstruction'),detail='单种子初步')
        if row.get('paired'):
            paired_metrics(sheet,tag,'C3ns-s11-half',row['paired'],(*path,'paired'),detail='单种子初步')
        for group,out in row.get('by_dataset',{}).items():
            sheet.row(tag,'固定验证分库 MSE',out['mse'],cohort=group,n=out['n'],
                      source=pointer(*path,'by_dataset',group,'mse'))
            sheet.row(tag,'Δ固定验证分库 MSE',out['delta_vs_base'],cohort=group,n=out['n'],reference='C3ns-s11-half',
                      source=pointer(*path,'by_dataset',group,'delta_vs_base'))
    return sheet


def leaveout(agg,old):
    sheet=Sheet('held-out-atlas.csv','留出 CC200 / CC200sphere')
    tags=('B11','P0-C','P0zero-C','P0-C-s12','P0-C-s13','P0-C-s12-half',
          'P1a05-C','P1a05-C-s12','P1a05-C-s13')
    for tag in tags:
        rec,reconstruction,ds,rs,file=ready_eval(agg,old,tag)
        if not reconstruction:
            sheet.row(tag,'状态',status=PENDING,detail='保护停，无 E20' if tag=='P0-C-s12' else '缺 E20',
                      source='留出图谱.md')
            continue
        run_metrics(sheet,tag,rec,reconstruction,ds,rs,file=file)
        for anchor,values in agg.get(tag,{}).get('controls',{}).items():
            if anchor in ('B11','C2'):
                paired_metrics(sheet,tag,anchor,values,(tag,'controls',anchor))
    return sheet


def overview_check(agg, old):
    """Check comparable rounded values in the 12-06 overview against the frozen figures."""
    sheet=Sheet('overview-check.csv','12-06 思路总览核对')
    ext=agg['task16_external']
    dev=agg['review15_development']
    overview={
        'B':(.800,.635,.571,.684), 'C3ns-half':(.804,.639,.573,.726),
        'C3-half':(.803,.639,.569,.698), '原始 Pearson':(.797,.651,.567,.674),
        '切空间':(.836,.617,.607,.751),
    }

    def check(group, metric, value, before, digits, source, location):
        delta=abs(value-before)
        result='一致（按总览精度）' if delta <= .5*10**-digits else '有差异，采用冻结值'
        sheet.row(group,metric,value,source=source,
                  detail=f'总览 {location} 为 {before:.{digits}f}。{result}。')

    for model,numbers in overview.items():
        for t,value in zip(tuple(EXTERNAL)[:4],numbers):
            path=(model,t)
            check(model,EXTERNAL[t]+' AUROC',ext['means'][model][t]['mean'][0],value,3,
                  pointer('task16_external','means',*path),'§9')
    baselines={'原始 Pearson':(.739,.602,.798),'B11':(.746,.616,.844),'切空间':(.739,.683,.876)}
    for model,values in baselines.items():
        for t,n in zip(DEVELOPMENT,values):
            if model=='B11':
                v=dev['runs']['B11'][t][0]
                src=pointer('review15_development','runs','B11',t)
            else:
                v=dev['means'][BENCHMARKS[model]][t]['mean'][0]
                src=pointer('review15_development','means',BENCHMARKS[model],t)
            check(model,DEVELOPMENT[t]+' AUROC',v,n,3,src,'§7')
    for tag,value in [('D0',-8.7),('C3',29.3),('B11',16.6)]:
        _, rec, _, path, file=ready_eval(agg,old,tag)
        check(tag,'内部 72 人 REST2 %',rec['rest'],value,1,pointer(*path,'rest',file=file),'§3')
    for tag,group,value in [('B','B',20),('C2','C2 去 SimSiam',22)]:
        rec=ext['hcp_means'][group]
        check(tag,'外部 HCP-Aging REST2 %',rec['mean'][0],value,0,
              pointer('task16_external','hcp_means',group),'§9（约数，按整百分点）')
    for t,before in [('B11',.797),('Pearson',.795)]:
        rec=ext['runs'][t]['asd-cc']
        check(t,'强制 CC200 次要端点 AUROC',rec['metrics'][0],before,3,
              pointer('task16_external','runs',t,'asd-cc'),'§9')
    fc=agg['task19'].get('distribution',{}).get('groups',[])
    for index,row in enumerate(fc):
        identity=(row['dataset'],row['atlas'])
        if identity not in (('ABCD','Shen268'),('YaleNeuroConnect','Shen268')):
            continue
        a=identity[0]=='ABCD'
        p=('task19','distribution','groups',index)
        check(row['dataset'],'全脑平均 r 中位数',row['whole_r'][1],.32 if a else -.001,
              2 if a else 3,pointer(*p,'whole_r'),'§6')
        check(row['dataset'],'≥1 标记行 %',100*row['any_low']/row['n'],97.5 if a else 40.4,
              1,pointer(*p),'§6')
    for tag in ('J5-B','J5-temp'):
        row=agg.get(tag,{}).get('controls',{}).get('C2')
        if row:
            paired_metrics(sheet,tag,'C2',row,(tag,'controls','C2'),detail='与总览 §6 的解释口径对应')
    return sheet


def markdown_table(headers,rows):
    def line(values):
        return '| '+' | '.join(str(value).replace('|','／') for value in values)+' |'
    return '\n'.join(line(row) for row in (headers,['---']*len(headers),*rows))


def publish(agg, old, directory):
    freeze=agg['meeting1207_freeze']
    assert freeze['sampled_at']>=CUTOFF==freeze['cutoff']
    directory.mkdir(parents=True,exist_ok=True)
    sheets=[development(agg),*external(agg),depth(agg,old),identity(agg),complementarity(agg),
            abcd(agg,old),leaveout(agg,old),overview_check(agg,old)]
    for sheet in sheets:
        sheet.write(directory)
    status_rows=[]
    for sheet in sheets:
        for row in sheet.rows:
            if row['metric']=='状态':
                status_rows.append([sheet.title,row['model'],row['cohort'] or '—',row['status'],row['detail'] or '—',
                                    f'[{sheet.filename}]({sheet.filename})'])
    diff=[]
    for row in sheets[-1].rows:
        if '有差异' in row['detail']:
            diff.append([row['model'],row['metric'],f"{row['value']:.10g}",row['detail']])
    sources=[
        ('开发 5 折','development.csv','../M1.md','同一患者同一外折。每个种子先算五折，再汇总。表内 B 是三种子。'),
        ('外部原比例','external-original.csv','../外部泛化总览.md','五项指标，带 HCP-Aging 外部 REST2。'),
        ('外部 1:1','external-balanced.csv','../外部阈值指标.md','共用 2,000 次无放回下采样，覆盖全部可验收模型。'),
        ('外部配对','external-paired.csv','../外部测试.md','AUROC、ACC、平衡准确率分别与 B11、切空间作同人比较。'),
        ('TG1 / 层数','tg1-depth.csv','../TG1.md','层数与 Pearson 参照、两个切空间目标臂和配对。层数原表见 [M4](../M4.md)。'),
        ('任务单 17','task17.csv','../M2.md','InfoNCE 权重、逐轮记录、同图和跨图双向认人、REST2 及分类。'),
        ('任务单 18','task18.csv','../M7.md','核验进度、覆盖数、同人错误互补及登记判据有关指标。'),
        ('任务单 19','task19.csv','../ABCD.md','FC 分布、固定验证、CKA、旧组和新 2×2。采集元数据见 [台账](../../../2026-12-06/task19/acquisition.md)。'),
        ('未见图谱','held-out-atlas.csv','../留出图谱.md','联合剔除 CC200 与 CC200sphere 的内部结果，外部次要端点另见外部表。'),
    ]
    links=markdown_table(['PPT 主题','汇总 CSV','组会原页','口径'],
                         [[topic,f'[{file}]({file})',f'[原页]({doc})',scope] for topic,file,doc,scope in sources])
    captured=datetime.fromtimestamp(freeze['sampled_at'],BEIJING).strftime('%m-%d %H:%M:%S')
    intro=(f'本页记录北京时间 12-07 12:00 的午间快照，服务器在 {captured} 开始归档。后续组会结果页滚动更新。'
           '“已验证”指截止前通过汇总验收，“进行中”指当时在训练、读出或来源核验，“待验证”包括候排、保护停或证据不足。'
           '单种子已验收仍按初步结果报告。全体和 1:1 外部读出只用于报告泛化。\n\n'
           'CSV 的 `source` 列给出聚合 JSON 文件及 JSON Pointer。'
           '根文件为[午间聚合快照](../../../2026-12-05/task11-noon-1207.json)和[早期验收汇总](../../../2026-12-05/weekend-results.json)。'
           'AUC 和分类比例采用 0–1，REST2 解释率的单位为 %，REST2 差的单位为百分点。'
           '`ci_low/ci_high` 的含义按所在表区分下采样、同人自助或直接重建区间。'
           '空值表示该口径没有已验收数值。')
    comparison=(
        '[思路总览](../../../../../lclaude/reviews/2026-12-06_14_week_thinking_overview.md) 的同口径项目'
        '按原文精度比较，[逐项核对 CSV](overview-check.csv)。若同一指标有差异，以冻结值为准。\n\n'
        +(markdown_table(['项目','指标','冻结值','总览值与判断'],diff) if diff else '本次逐项核对的同口径数值均一致。')
    )
    txt=['# 12 月 8 日组会 PPT 结果页 · 午间快照',intro,links,'## 冻结时未出分及作业状态',
         markdown_table(['主题','项目','人群','状态','证据说明','CSV'],status_rows),
         '## 与 Claude 12-06 思路总览核对',comparison,
         '## 外部标记与参数量',
         'COBRE 全体中，`BA−B11` 比较 B 三种子均值和 B11 单种子的平衡准确率，'
         '`AUC+B11` 比较 C3ns-half 与 B11 的 AUROC。两个比较的点值和区间可按 '
         'SZ COBRE｜外部分类（原比例）、参照 B11 在[外部配对表](external-paired.csv)查询。'
         '参数量见[第 11 页核验](../参数量.md)。']
    (directory/'README.md').write_text('\n\n'.join(txt)+'\n')
