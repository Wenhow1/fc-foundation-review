"""Readonly aggregate snapshot, never serializes a checkpoint or subject key."""
from pathlib import Path
import sys,json,time,subprocess,os
D=Path(__file__).resolve().parent;J=D.parent/'task7-j';T=D.parent/'task7-stable'
def read(p,fallback=None):
 try:return json.loads(p.read_bytes())
 except (OSError,ValueError):return fallback
def info(path):
    metrics=read(path/'metrics.json',[]);pr=read(path/'progress.json',{});done=read(path/'done.json',{})
    return dict(epoch=pr.get('epoch',len(metrics)),step=pr.get('updates',0),elapsed=pr.get('seconds_in_epoch',0),seen=pr.get('people_in_epoch',0),total=pr.get('people_total',0),last_seconds=metrics[-1].get('seconds') if metrics else None,mse=metrics[-1].get('val_recon') if metrics else None,done=bool(done),stop=read(path/'status.json'),started=(path/'first-lr.json').stat().st_mtime if (path/'first-lr.json').exists() else None)
auto=str(D).startswith('/root/')
out=dict(at=time.time(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.free,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),jobs={},summaries={},events=[])
def add(tag,path,budget=None,gate=None,peak=None):
    out['jobs'][tag]=dict(info(path),budget=budget,gate=gate,peak=peak)
for ev in D.glob('events*.jsonl'):
 for l in ev.read_text().splitlines():
    try:out['events'].append(json.loads(l))
    except ValueError:pass
if auto:
    q=read(D/'queue.json');out['queue']=q
    for j in q['order']:
        p=J/'D0' if j=='D0' else D.parent/'task7-k'/j if j in ('J4','K1') else D/'jobs'/j
        if (Path('/root/task9-weekend')/j).exists():p=Path('/root/task9-weekend')/j
        peak=read(p/'measure/peak.json',{}).get('peak_reserved');budget=q['active'].get(j,[0,None,None])[2]
        add(j,p/'train',budget,q['active'].get(j,[0,None,None])[1],peak/2**20 if peak else None)
        out['jobs'][j].update(failed=read(p/'failed.json'),pilot=read(p/'train/pilot.json'),smoke=read(p/'smoke/status.json'))
        if j in ('N1','FB') and not out['jobs'][j]['gate']:
            out['jobs'][j]['gate']='T2 已登记：任务单 8 第一批结束、显存准入后接续'
    add('R1',J/'R1/train-residual-v2',4491,read(J/'R1-lane.json')['phase'],read(J/'R1/measure-residual-v2/peak.json')['peak_reserved']/2**20)
    for p in (D/'eval').glob('*/*.json'):
        if p.name in ('asd.json','ucla.json','adhd.json','asd-regions.json','ucla-regions.json','reconstruction.json','complete.json'):out['summaries'][p.parent.name+'/'+p.name]=read(p)
    for p in (D/'maps/B11').glob('*-regions.json'):out['summaries']['B11/'+p.name]=read(p)
    out['adhd277']=read(D/'P1-adhd.json')
    out['base']=read(D/'baselines.json')
    out['decisions']={p.name:read(p) for pat in ('*-screen.json','*-decision.json','lambda-choice.json','eval-fail-*.json') for p in D.glob(pat)}
else:
    for i,t,arm in [(0,'C3','pretrain-1L-b16-w0.1'),(1,'C4','full-4L-b16-w0.1')]:
        g=read(T/f'ops7/school{i}.json',{});p=T/'measure/design-region-v1/design-clean/stable/seed-11/tanh/formal-warmup'/arm/'peak.json';peak=read(p,{}).get('peak_reserved')
        add(t,T/'train/design-region-v1/design-clean/stable/seed-11/tanh'/arm,None,g.get('phase'),peak/2**20 if peak else None)
    for t in ['R2']:
        g=read(J/(t+'-lane.json'),{});mode='train-residual-v2' if t=='R2' else 'train';p=J/t/mode.replace('train','measure')/'peak.json';peak=read(p,{}).get('peak_reserved');add(t,J/t/mode,g.get('budget'),g.get('phase'),peak/2**20 if peak else None)
    out['backups']={}
    for tag in ('TV-B','C2-s12','P2plain-B-s12','P1a05-B-s12','J4-s12','K1-s12','F1b','F1c','R1-12','R1-13','R2-12','R2-13'):
        unit=(D/'jobs' if '-B-' in tag or tag in ('TV-B','C2-s12') else D.parent/'task7-k')/tag
        out['backups'][tag]=dict(engineering=(unit/'smoke/restore-verified.json').is_file(),
            terminal=read(D/(tag+'-terminal.json')),peak=read(unit/'measure/peak.json',{}).get('peak_reserved'))
    out['secondary']=[read(D/f'secondary{i}.json') for i in (0,1)]
    out['cpu']={str(p.relative_to(D)):read(p) for p in D.glob('tangent/*/complete.json')}
    out['cpu']['e4_complete_folds']=len(list(D.glob('E4/train/*/fold*/outer.private.json')))
    out['M5']=read(D/'m5-aggregate.json',{})
for p in (D/'early').glob('*/*.json'):out['summaries'].setdefault(p.parent.name+'/'+p.name,read(p))
out['curves']={}
for name in (('B11','B13','R1','D0') if auto else ('B12','C2','R2','C3','C4')):
 if name in ('R1','R2','D0'):p=J/name/('train' if name=='D0' else 'train-residual-v2')
 else:
    seed=name[1:] if name.startswith('B') else '11'
    arm={'C2':'noSim-b16-w0','C3':'pretrain-1L-b16-w0.1','C4':'full-4L-b16-w0.1'}.get(name,'full-b16-w0.1')
    p=T/'train/design-region-v1/design-clean/stable'/('seed-'+seed)/'tanh'/arm
 if (p/'metrics.json').exists():out['curves'][name]=[[r['epoch'],r['train'][1],r['val_recon']] for r in read(p/'metrics.json')]
print(json.dumps(out,allow_nan=False))
