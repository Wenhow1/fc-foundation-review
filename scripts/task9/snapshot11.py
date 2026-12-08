"""Aggregate-only exchange between the servers and the meeting repository."""
import fcntl
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from weekend11 import JOBS,BACKFILL,J4_JOBS,T15_C3,TG1_TASK15
D=Path(__file__).resolve().parent
noon=datetime.fromisoformat('2026-12-07T12:00:00+08:00').timestamp()
archive = '--noon-archive' in sys.argv
read_noon = '--read-noon' in sys.argv
if archive:
    while (remaining := noon - time.time()) > 0:
        time.sleep(min(remaining, 60))
sampled = time.time()
frozen = archive or read_noon
freeze = noon if frozen else sampled
if frozen:
    assert sampled >= noon
    noon_path = D/'meeting1207-noon.json'
    lock = (D/'meeting1207-noon.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if noon_path.is_file():
        if read_noon:
            sys.stdout.write(noon_path.read_text())
        sys.exit(0)
def read(p):return json.loads(p.read_bytes())
out={}
for tag in (*BACKFILL,*JOBS):
    e=D/'eval'/tag
    ctrl=D.parent/'task10a'/(tag+'-E20-controls.json')
    if not ctrl.exists() or not (e/'complete.json').exists() or ctrl.stat().st_mtime>freeze:continue
    out[tag]={'completed':int(ctrl.stat().st_mtime),'controls':read(ctrl),'reconstruction':read(e/'reconstruction.json'),'tasks':{t:read(e/(t+'.json')) for t in ('asd','adhd','ucla')}}
    if tag in TG1_TASK15:
        tangent=e/'rest-tangent.json'
        if tangent.is_file() and tangent.stat().st_mtime<=freeze:
            out[tag]['rest_tangent']=read(tangent)
    if tag in J4_JOBS:
        paired=e/'joint-pca.json'
        out[tag]['joint_pca']=read(paired) if paired.is_file() else {'evaluation_failed':True}
out['J4_progress']={}
queue=read(D/'queue.json').get('active',{}) if (D/'queue.json').is_file() else {}
j4_events={}
seed_tags=('C3-s11-half',*T15_C3,*(f'C3ns-s{seed}-half' for seed in (11,12,13,14)))
seed_events={}
if (D/'events.jsonl').is_file():
    with (D/'events.jsonl').open() as f:
        for line in f:
            if not line.endswith('\n'):
                continue
            event=json.loads(line)
            if event.get('job') in J4_JOBS and event['phase']=='train_started' and event['time']<=freeze:
                j4_events[event['job']]=event['time']
            if event.get('job') in seed_tags and event['phase']=='train_started' and event['time']<=freeze:
                seed_events[event['job']]=event['time']
for tag in J4_JOBS:
    job=D/'jobs'/tag
    entry={}
    for name,path in [('latest',job/'train/metrics.json'),('failed',job/'failed.json'),('peak',job/'measure/peak.json')]:
        if path.is_file() and path.stat().st_mtime<=freeze:
            value=read(path)
            entry[name]=value[-1] if name=='latest' else value
    if 'latest' in entry:
        p=job/'train/metrics.json'
        entry['estimated_e20']=int(p.stat().st_mtime+(20-entry['latest']['epoch'])*entry['latest']['seconds'])
    elif tag in j4_events and queue.get(tag,[0,None])[1]=='train':
        entry['running_e1']=True
        entry['estimated_e20']=int(j4_events[tag]+20*842)
    if entry:out['J4_progress'][tag]=entry
out['task15_seeds']={}
for tag in seed_tags:
    directory=D/'jobs'/tag
    complete=directory/'train/done.json'
    curve=directory/'train/metrics.json'
    stopped=directory/'train/status.json'
    failed=directory/'failed.json'
    accepted=lambda p:p.is_file() and p.stat().st_mtime<=freeze
    history=read(curve) if accepted(curve) else []
    jumps=[int(b['epoch']) for a,b in zip(history,history[1:]) if b['val_recon']>=2*a['val_recon']]
    state=('done' if accepted(complete) else 'protected' if accepted(stopped) else 'failed' if accepted(failed)
           else 'running' if tag in seed_events else 'queued')
    entry=dict(state=state,epoch=history[-1]['epoch'] if history else None,mse_jumps=jumps)
    if state=='running' and history and history[-1]['epoch']<20:
        last=history[-1]
        entry['estimated_e20']=int(curve.stat().st_mtime+(20-last['epoch'])*last['seconds'])
    out['task15_seeds'][tag]=entry
out['task15_tg1']={}
for tag in TG1_TASK15:
    job=D/'jobs'/tag
    accepted=lambda p:p.is_file() and p.stat().st_mtime<=freeze
    curve=job/'train/metrics.json'
    progress=job/'train/progress.json'
    measured=job/'measure/peak.json'
    stopped=job/'train/status.json'
    history=read(curve) if accepted(curve) else []
    entry=dict(state='waiting',epoch=history[-1]['epoch'] if history else 0)
    if accepted(measured):
        entry['measure_mib']=round(read(measured)['peak_reserved']/2**20)
    if accepted(job/'failed.json') or accepted(stopped):
        entry['state']='failed'
    elif accepted(job/'train/done.json'):
        entry['state']='accepted' if tag in out else 'readout'
    elif accepted(progress):
        p=read(progress)
        entry.update(state='running',in_epoch=p['epoch'],updates=p['updates'])
        fraction=p['people_in_epoch']/p['people_total']
        if p['epoch']>entry['epoch'] and fraction>=.5:
            # A sufficiently advanced live epoch reflects changes in GPU concurrency.
            entry['estimated_e20']=int(p['time']+p['seconds_in_epoch']*(21-p['epoch']-fraction)/fraction)
        elif history:
            entry['estimated_e20']=int(curve.stat().st_mtime+(20-entry['epoch'])*history[-1]['seconds'])
    if history:
        entry['tangent_mse']=history[-1]['val_recon']
    out['task15_tg1'][tag]=entry
out['identity_training']={}
for tag in ('ID1a','ID1b'):
    m=D/'jobs'/tag/'train/metrics.json'
    if m.exists() and m.stat().st_mtime<=freeze:
        fields=('epoch','updates','infonce_unweighted','batch_top1','projection_subject_sd','gradient_norm_ratio','hard_negatives_mean')
        out['identity_training'][tag]=[{k:r.get(k) for k in fields} for r in read(m)]
for folder,tags,name in [('id13-v2',('raw','J1','B11','C2','C2-s12','C2-s13','C3','TV-B','ID1a','ID1b'),'ID0'),('tg0-lw',('asd','adhd','ucla'),'TG0')]:
    out[name]={}
    for t in tags:
        path=D/folder/(t+'.json')
        if path.exists() and path.stat().st_mtime<=freeze:out[name][t]=read(path)
path=D/'tg0-lw/paired-baselines.json'
if path.is_file() and path.stat().st_size and path.stat().st_mtime<=freeze:out['paired_baselines']=read(path)
for rel,label in [('continuation13.json','continuation13'),('stability14.json','stability14'),('tg1-higham-audit/summary.json','TG1_higham'),
                  ('tg1-higham-audit/leakage-checks.json','TG1_mask'),('tg1-higham-audit/targets/oracle-results.json','TG1_oracle')]:
    p=D/rel
    if p.is_file() and p.stat().st_mtime<=freeze:out[label]=read(p)
denoised={}
for model in ('B11','C3','C3ns-s11','C2'):
    for task in ('asd','adhd','ucla','rest72'):
        p=D/'task14-r'/'scores'/model/(task+'.json')
        if p.is_file() and p.stat().st_mtime<=freeze:
            denoised.setdefault(model,{})[task]=read(p)
if denoised:out['task14_reconstructed_fc']=denoised
hits=D/'id13-v2'
candidate=hits/'ID1a-hits.private.npz'
if candidate.is_file() and candidate.stat().st_mtime<=freeze:
    values={}
    ix=np.random.default_rng(11).integers(0,72,(2000,72))
    with np.load(candidate,allow_pickle=False) as a:
        for ref in ('B11','C2','C2-s12','C2-s13'):
            p=hits/(ref+'-hits.private.npz')
            if not p.is_file() or p.stat().st_mtime>freeze:continue
            with np.load(p,allow_pickle=False) as b:
                assert np.array_equal(a['keys'],b['keys'])
                measures=[k for k in ('same','cross','same_forward','same_reverse','cross_forward','cross_reverse')
                          if k in a and k in b]
                diffs={k:a[k]-b[k] for k in measures}
                diffs['overall']=(diffs['same']+4*diffs['cross'])/5
                values[ref]={k:[float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975])] for k,v in diffs.items()}
    out['ID1a_directional']=values
if (D/'snapshot17.py').is_file():
    from snapshot17 import snapshot as identity17_snapshot
    out['task17']=identity17_snapshot(freeze)
if (D/'snapshot19.py').is_file():
    from snapshot19 import snapshot as abcd19_snapshot
    out['task19']=abcd19_snapshot(freeze)
if not frozen and (D/'snapshot_seed12.py').is_file():
    from snapshot_seed12 import snapshot as read_seed12
    out['seed12']=read_seed12(freeze)
head=D/'head1207'
if not frozen and (head/'features.json').is_file():
    status=head/'status.json'
    completed={t:t.stat().st_mtime for t in sorted((head/'results').glob('*.json'))}
    accepted={t:int(stamp) for t,stamp in completed.items() if stamp<=freeze}
    out['head1207']=dict(progress=read(status) if status.is_file() else {'state':'waiting_features'},
                        outputs={t.stem:read(t) for t in accepted},
                        completed_at={t.stem:stamp for t,stamp in accepted.items()})
    activity=out['head1207']['progress']
    if activity['state']=='waiting_features':
        activity['features']=read(head/'features.json')
    activity['outer_fits_done']=len(list((head/'private/fits').glob('*/*/fold*/fold.private.json')))
common_head=D/'head1207-common116'
common_status=common_head/'status.json'
if not frozen and common_status.is_file() and common_status.stat().st_mtime<=freeze:
    heads=('H1','H2','H3')
    results={}
    for task in ('asd','adhd','ucla'):
        results[task]={}
        for name in heads:
            path=common_head/'results'/f'{task}-{name}.json'
            if path.is_file() and path.stat().st_mtime<=freeze:
                results[task][name]=read(path)
    out['head1207_common116']=dict(
        progress=read(common_status),results=results,
        outer_fits_done={name:sum(p.stat().st_mtime<=freeze for p in
                         (common_head/f'{name}-fits').glob('*/*/fold*/fold.private.json'))
                         for name in heads[1:]})
if not frozen and (D/'snapshot_task21.py').is_file():
    from snapshot_task21 import snapshot as read_task21
    out['task21']=read_task21(freeze)
if not frozen and (D/'common116').is_dir() and (D/'snapshot_common116.py').is_file():
    from snapshot_common116 import snapshot as common116_snapshot
    out['common116']=common116_snapshot(freeze)
standard_aal=D/'baseline-aal116'
standard_meta=standard_aal/'coverage.json'
if not frozen and standard_meta.is_file() and standard_meta.stat().st_mtime<=freeze:
    coverage=read(standard_meta)
    state=standard_aal/'status.json'
    results={}
    sources={}
    for endpoint in coverage:
        audit=standard_aal/f'{endpoint}-audit.json'
        if audit.is_file() and audit.stat().st_mtime<=freeze:
            sources[endpoint]=read(audit)
        for label in ('Pearson','Tangent'):
            receipt=standard_aal/f'{endpoint}-{label}.json'
            if receipt.is_file() and receipt.stat().st_mtime<=freeze:
                results[receipt.stem]=read(receipt)
    out['standard_aal116']=dict(state=read(state),coverage=coverage,results=results,sources=sources)
if not frozen and (D/'task22/collect.py').is_file():
    from task22.collect import snapshot as task22_snapshot
    out['task22']=task22_snapshot(freeze)
task18=D/'task18'
task18_result=task18/'aggregate.json'
if task18_result.is_file() and task18_result.stat().st_mtime<=freeze:
    out['task18']=read(task18_result)
progress = task18/'progress.json'
if progress.is_file() and progress.stat().st_mtime<=freeze:
    out['task18_progress'] = {key:value for key,value in read(progress).items()
                              if key in ('phase','atlas','done','total','main_n')}
from snapshot20 import snapshot as mask_snapshot
out['task20']=mask_snapshot(D,freeze)
old_rest=D/'rest2-depth-recheck1206/status.json'
if old_rest.is_file() and old_rest.stat().st_mtime<=freeze:
    old_state=read(old_rest)
    out['depth_recheck_status']={key:old_state[key] for key in
                                 ('state','done','total','seconds') if key in old_state}
external=D/'external16'
if (external/'cohorts.json').is_file():
    sys.path.insert(0,str(external))
    from aggregate import snapshot
    from development_review15 import snapshot as development_snapshot
    out['task16_external']=snapshot(freeze)
    out['review15_development']=development_snapshot(freeze)
    mask_base=out['task20']['baseline']
    ref=(D/'eval'/mask_base/'reconstruction.json')
    if ref.is_file() and ref.stat().st_mtime<=freeze:
        out['task20']['reference']=dict(reconstruction=read(ref),
            disease=out['review15_development']['runs'].get(mask_base,{}))
if frozen:
    out['meeting1207_freeze'] = dict(cutoff=int(noon), sampled_at=int(sampled))
    tmp = noon_path.with_suffix('.next')
    tmp.write_text(json.dumps(out,allow_nan=False)+'\n')
    tmp.replace(noon_path)
if not archive:
    print(json.dumps(out,allow_nan=False))
