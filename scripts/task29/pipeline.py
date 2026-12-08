"""Materialize the next phase from persistent successful job receipts."""
import csv
import json
import math
from pathlib import Path
from submit import submit
from decide import summary,choose,contrast,as_text
from geometry import read

FC=Path('/root/autodl-tmp/fc');RUN=FC/'runs/task29';PUB=RUN/'reports/multiview_c5';OPS=FC/'ops/task29';Q=FC/'queue'
def put(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_text((json.dumps(value,indent=2,allow_nan=False)+'\n') if not isinstance(value,str) else value);tmp.replace(p)
def name(stage,arm,seed,rand=False):return f't29-{stage}-{arm}-{seed}'+('-random' if rand else '')
def directory(stage,arm,seed,rand=False):return RUN/stage/(f'{arm}_{seed}'+('_random' if rand else ''))
def ok(stage,arm,seed,rand=False):
    p=Q/'receipts'/(name(stage,arm,seed,rand)+'.json')
    if stage=='knowledge' and p.exists() and read(p)['returncode']!=0:
        p=p.with_name(p.stem+'-resume-amend1.json')
    return p.exists() and read(p)['returncode']==0 and (directory(stage,arm,seed,rand)/'completed.json').exists()
def request(stage,arm,seed,smoke,rand=False):
    tag=name(stage,arm,seed,rand);dest=directory(stage,arm,seed,rand)
    measured=smoke['V4_random' if rand else arm]
    spec=dict(id=tag,priority='P3' if stage=='knowledge' else 'P1',cwd=str(FC),argv=['/bin/bash',str(OPS/'run.sh'),'train',stage,arm,str(seed)]+(['random'] if rand else []),
        reserve_mib=math.ceil(max(measured['process_MiB'],measured['max_reserved_MiB']+640)+128),requires_file=None,
        reference_seconds=None,pace_file=str(dest/'pace.json'))
    if not (Q/'jobs'/(tag+'.json')).exists():submit(spec)
def tick():
    ready=read(RUN/'preflight/ready.json');sm=ready['smoke']
    screen=['V1','V2','V3','V4']+([] if ready['control_reused'] else ['V0'])
    for arm in screen:request('screen',arm,11,sm)
    if not all(ok('screen',arm,11) for arm in screen):return 'screen'
    dp=PUB/'screen/decision.json'
    if not dp.exists():
        values={a:summary(read(directory('screen',a,11)/'epochs.json')) for a in screen}
        if ready['control_reused']:
            ctl=read(RUN/'preflight/control.json');v=summary({'history':read(FC/'runs/task22/aggregate/C5_11_epochs.json')['history'][:10],'flags':{}})
            v['last_only']=not all(ctl['checkpoints_8_9'].values());v['mean']=sum(ctl['REST2'].values())/len(ctl['REST2'])
            values['V0']=v
        d=choose(values);d['control_reused']=ready['control_reused'];d['control_audit']=read(RUN/'preflight/control.json')['mismatches']
        put(dp.with_suffix('.md'),as_text(d));put(dp,d)
    amendment=PUB/'screen/decision_amend1.json'
    d=read(amendment if amendment.is_file() else dp);winner=d['winner']
    if winner:
        for s in (11,12,13):request('confirm',winner,s,sm)
        request('confirm',winner,11,sm,True)
    else:put_once(PUB/'confirm/skipped.json',{'reason':'screen criteria','decision':str(dp)})
    for a in ('K','KR'):
        request('knowledge',a,11,sm)
        if amendment.is_file():
            original=name('knowledge',a,11)
            paused=RUN/'amend1'/('pause_'+a+'.json')
            receipt=Q/'receipts'/(original+'.json')
            if paused.is_file() and read(paused)['state']=='paused' and receipt.is_file() and read(receipt)['returncode']!=0:
                new_id=original+'-resume-amend1'
                if not (Q/'jobs'/(new_id+'.json')).is_file():
                    spec=read(Q/'jobs'/(original+'.json'))
                    submit(dict(spec,id=new_id,priority='P4',requires_file=str(RUN/'amend1/knowledge_release.json')))
    if amendment.is_file() and (PUB/'confirm/final.json').is_file():
        downstream=FC/'runs/task30/reports/downstream_gpu_v1/status.json'
        status=read(downstream) if downstream.is_file() else {}
        if status.get('state') in ('complete','ended_with_incomplete_jobs','ended_with_incomplete_fits') and status.get('round2') not in (None,'waiting_for_task29_handoff','waiting_for_amended_handoff'):
            put_once(RUN/'amend1/knowledge_release.json',{'confirmation':'complete','downstream':status['state']})
    if winner and all(ok('confirm',winner,s) for s in (11,12,13)) and ok('confirm',winner,11,True) and not (PUB/'confirm/final.json').exists():
        from confirmation import collect
        collect(winner)
    if all(ok('knowledge',a,11) for a in ('K','KR')) and not (PUB/'knowledge/final.json').exists():
        vals={a:summary(read(directory('knowledge',a,11)/'epochs.json')) for a in ('K','KR')}
        c=contrast(vals['K'],d['values']['V1']);gap=vals['K']['mean']-vals['KR']['mean']
        passed=c['passed'] and gap>0 and not vals['K']['flags']
        put(PUB/'knowledge/final.md',f"# 知识视角初筛\n\nK−V1 的三轮 REST2 差 {c['delta_pp']:+.4f} 个百分点，{c['cells_improved']}/26 格改善，总体差 {c['overall_delta_pp']:+.4f}。K−KR {gap:+.4f} 个百分点。知识初筛通过={passed}。\n")
        put(PUB/'knowledge/final.json',dict(arms=vals,K_vs_V1=c,K_minus_KR=gap,passed=passed))
    return 'complete' if (not winner or (PUB/'confirm/final.json').exists()) and (PUB/'knowledge/final.json').exists() else 'confirm_or_knowledge'
def put_once(p,v):
    if not p.exists():put(p,v)
