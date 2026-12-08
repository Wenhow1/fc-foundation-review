"""School-side placement and safety. AutoDL retains its existing dispatcher."""
import datetime,fcntl,json,os,pwd,shlex,signal,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(D))
sys.path.insert(0,str(D/'ops/task38'))
from pool_jobs import specs,discover
from guard import gpu,live,remote,sync,digest
R=D/'runs/task33';R.mkdir(exist_ok=True)
A='/root/autodl-tmp/fc'
arms=['V4_12','V4_13','V0_11','V0_12','V0_13','random_11','random_12','random_13','deep_11']
def cap(a):return specs[a]['cap'] if a in specs else 14100 if a.startswith('deep') else 7880
def priority(a):return specs[a]['priority'] if a in specs else 2 if a in ('V4_13','V0_11') else 4
def rank(a):
 return (priority(a),a=='deep_11')
def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False));t.replace(p)
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def event(a,msg):
 with (R/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),arm=a,event=msg),ensure_ascii=False)+'\n')
def tag(a):return ('t'+str(specs[a]['task']) if a in specs else 't33')+'-'+a
def folder(a):return D/'runs'/('task'+str(specs[a]['task']) if a in specs else 'task33')/(specs[a]['arm'] if a in specs else a)
def finished(a):return specs[a]['done'] if a in specs else folder(a)/'done.json'
def localargs(a):
 if a not in specs:return ['ops/task33/train33.py',a]
 x=specs[a];return [f"ops/task{x['task']}/train{x['task']}.py",x['arm'],x['mode']]
def autoargs(a):
 if a not in specs:return ['ops/task33/auto.sh',a]
 x=specs[a];return [f"ops/task{x['task']}/auto.sh",x['arm'],x['mode']]

def stop(a,s,why):
 if live(s):
  os.killpg(s['pid'],signal.SIGKILL)
 s.update(phase='waiting');event(a,why)
def start_school(a,i,s):
 d=folder(a);d.mkdir(parents=True,exist_ok=True)
 env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'CAP_MIB':str(cap(a))}
 with (d/'run.log').open('ab') as f:
  p=subprocess.Popen(['nice','-n','15','ionice','-c3','bash','entry.sh',*localargs(a)],cwd=D,env=env,stdout=f,stderr=f,start_new_session=True)
 s.update(phase='school',gpu=i,pid=p.pid,boot=Path(f'/proc/{p.pid}/stat').read_text().split()[21]);event(a,f'派出 GPU{i}')
def auto(a,s):
 ck=folder(a)/'last.pt'
 if ck.exists():
  dst=f'{A}/'+str(ck.relative_to(D))
  sync(ck,dst+'.incoming',True)
  remote(f'echo "{digest(ck)}  {dst}.incoming" | sha256sum -c --status && mv {dst}.incoming {dst}')
 ticket=tag(a)+(f"-resume{s['attempt']}" if s.get('attempt') else '')
 spec=dict(id=ticket,priority='P'+str(priority(a)),reserve_mib=cap(a),cwd=A,argv=['env','CAP_MIB='+str(cap(a)),'bash',*autoargs(a)],requires_file=None,pace_file=f'{A}/'+str(folder(a).relative_to(D))+'/pace.json',reference_seconds=None)
 code='from submit import submit;submit('+repr(spec)+')'
 remote(f'cd {A}/queue && {A}/envs/fc310/bin/python -c '+shlex.quote(code))
 s.update(phase='autodl',ticket=ticket);event(a,'移交 AutoDL 单一队列'+('，已校验轮末检查点' if ck.exists() else ''))
def reserve_s45(jobs,q,free):
 """Task 39 owns its tickets. Only reclaim registered AutoDL P4 capacity."""
 request=D.parent/'task39/pool_request.json'
 if not request.is_file():return 0
 spec=read(request)
 if spec.get('release')!='sleuth45-nq14-88b2fcd':return 0
 train={r['id'] for r in spec['requested']}
 assert train=={'t39-s45-train-K1','t39-s45-train-K1P'} and spec['total_mib']==7680
 measure=set(spec['measurement_tickets'])
 if not set(q['pending']) & (train|measure):return 0
 demand=min(len(train-set(q['finished'])-set(q['active']))*3840,7680)
 # If a P1 still needs placement, the existing higher priority path runs first.
 if any(priority(a)==1 and v['phase']=='waiting' for a,v in jobs.items()):return demand
 if free>=demand:return demand
 for arm in sorted(arms,key=rank,reverse=True):
  state=jobs[arm];ticket=state.get('ticket',tag(arm))
  if priority(arm)!=4 or state['phase']!='autodl' or ticket not in q['active']:continue
  try:remote(f'cd {A} && envs/fc310/bin/python ops/task38/remote_pool.py '+shlex.quote(ticket))
  except subprocess.CalledProcessError:continue
  dest=folder(arm);dest.mkdir(exist_ok=True,parents=True);src=A+'/'+str(dest.relative_to(D))+'/last.pt'
  sync(src,dest/'incoming.pt',False);assert digest(dest/'incoming.pt')==remote('sha256sum '+src).decode().split()[0]
  (dest/'incoming.pt').replace(dest/'last.pt')
  state.update(phase='waiting',ticket=ticket+'-suspended',attempt=state.get('attempt',0)+1)
  event(arm,'为任务 39 S45 P3 让位，完整轮已校验迁回');break
 return demand

def tick(st):
 now=time.time();cards=gpu();extra=discover()
 for a in extra:
  if a not in arms:arms.append(a)
  st.setdefault('extra',{}).setdefault(a,dict(phase='waiting'))
 jobs={**st['jobs'],**st.get('extra',{})};usable={}
 for i,c in cards.items():
  tmp=st['thermal'].setdefault(str(i),{})
  foreign=bool(c['external'])
  used=sum(m for p,m in c['usage'].items() if Path('/proc',str(p)).exists() and Path('/proc',str(p)).stat().st_uid==os.getuid())
  c['our_mib']=used
  reserve=1024 if foreign else 8192
  own=[]
  for a,s in jobs.items():
   if s['phase']=='school' and s['gpu']==i:
    if finished(a).exists():s['phase']='done';event(a,'学校完成')
    elif live(s):own.append(a)
    else:s['phase']='inspect';event(a,'进程退出，待核查')
  own.sort(key=lambda a:(rank(a),arms.index(a)),reverse=True)
  if c['C']>85:tmp.setdefault('since',now)
  else:tmp.pop('since',None)
  if c['C']<80:tmp.pop('locked',None)
  hot=now-tmp.get('since',now)>=300
  suspended=False
  free=c['free_MiB']
  for arm in own:
   if free>=reserve and (not foreign or used<=10240) and not hot:break
   m=c['usage'].get(jobs[arm]['pid'],0)
   stop(arm,jobs[arm],f'GPU{i} '+('超温暂停' if hot else '共享显存让位'))
   free+=m;used-=m;suspended=True
   if hot:tmp.update(locked=True,since=now);hot=False
  reserved=sum(max(0,cap(a)-c['usage'].get(jobs[a]['pid'],0)) for a in own)
  room=c['free_MiB']-reserve
  if foreign:room=min(room,10240-c['our_mib'])
  usable[i]=0 if c['C']>=80 or suspended or tmp.get('locked') else room-reserved
 st['interval']=30 if any(c['our_mib']>10240 for c in cards.values()) else 120
 st.update(time=now,gpus={str(i):dict(free_mib=c['free_MiB'],temperature=c['C'],admissible_mib=usable[i]) for i,c in cards.items()});save(R/'pool.json',st)
 q=json.loads(remote('cat '+A+'/queue/state.json'))
 qfiles=remote('cd '+A+'/queue && ls jobs/t33-*.json 2>/dev/null || true').decode().splitlines()
 tickets={Path(f).stem for f in qfiles}|set(q['active'])|set(q['pending'])|set(q['finished'])
 for a,s in jobs.items():
  name=s.get('ticket',tag(a))
  if name in tickets and not s.get('reclaimed'):
   if s['phase']=='school':raise RuntimeError('duplicate ownership '+a)
   s['phase']=('done' if q['finished'][name]==0 else 'inspect') if name in q['finished'] else 'autodl'
 free=q['admissible_MiB']-1536
 for pending in q['pending']:
  if pending.startswith('t30'):
   free-=json.loads(remote('cat '+A+'/queue/jobs/'+shlex.quote(pending)+'.json'))['reserve_mib']
 if any(t.startswith('t30') for t in q.get('slowdown',{})):free=0
 if now-datetime.datetime.fromisoformat(q['time']).timestamp()>60:free=0
 # Send only aggregate calibration/measurement receipts to the other executor.
 for a in extra:
  if not a.startswith('measure-'):continue
  arm=specs[a]['arm'];base=folder(a);dst=A+'/'+str(base.relative_to(D))
  if not jobs[a].get('calibration_synced'):
   sync(base/'cpu.json',dst+'/cpu.json',True);jobs[a]['calibration_synced']=True
  if jobs[a]['phase']=='done' and not jobs[a].get('measurement_synced'):
   if not (base/'measure.json').exists():sync(dst+'/measure.json',base/'measure.json',False)
   else:sync(base/'measure.json',dst+'/measure.json',True)
   jobs[a]['measurement_synced']=True
 s45=reserve_s45(jobs,q,free)
 save(R/'pool.json',st)
 dispatched=False
 for a in sorted(arms,key=rank):
  s=jobs[a]
  if s['phase']!='waiting':continue
  i=max(usable,key=usable.get)
  if usable[i]>=cap(a):
   start_school(a,i,s);usable[i]-=cap(a)
  elif free-(s45 if priority(a)==4 else 0)>=cap(a) and not s.get('reclaimed'):
   auto(a,s);free-=cap(a);dispatched=True
  elif not dispatched:
   # Yield only registered lower priority jobs with a committed recovery point.
   victims=sorted((b for b,v in jobs.items() if rank(b)>rank(a) and v['phase'] in ('school','autodl') and b not in ('V4_12','V4_13') and not b.startswith('measure-')),key=rank,reverse=True)
   for b in victims:
    v=jobs[b]
    if v['phase']=='school' and cards[v['gpu']]['C']<80 and usable[v['gpu']]+cap(b)>=cap(a) and (folder(b)/'last.pt').exists():
     stop(b,v,f'为更高优先级 {a} 让位，保留最近完整轮');save(R/'pool.json',st);return
    ticket=v.get('ticket',tag(b))
    if v['phase']=='autodl' and ticket in q['active'] and free+cap(b)>=cap(a):
     try:remote(f'cd {A} && envs/fc310/bin/python ops/task38/remote_pool.py '+shlex.quote(ticket))
     except subprocess.CalledProcessError:continue
     dest=folder(b);dest.mkdir(exist_ok=True,parents=True);src=A+'/'+str(dest.relative_to(D))+'/last.pt'
     sync(src,dest/'incoming.pt',False);assert digest(dest/'incoming.pt')==remote('sha256sum '+src).decode().split()[0]
     (dest/'incoming.pt').replace(dest/'last.pt');v.update(phase='waiting',ticket=ticket+'-suspended',attempt=v.get('attempt',0)+1)
     event(b,f'为 {a} 让位，完整轮已迁回');save(R/'pool.json',st);return
  save(R/'pool.json',st)
def main():
 lock=(R/'pool.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 st=read(R/'pool.json') or dict(jobs={a:dict(phase='waiting') for a in arms},thermal={})
 while True:
  try:tick(st)
  except Exception as e:print(time.time(),repr(e),flush=True)
  time.sleep(st.get('interval',120))
if __name__=='__main__':main()
