"""Preserve historical state transitions from the existing school/AutoDL training lanes."""
import json,time,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';J=D.parent/'task7-j'
auto=str(D).startswith('/root/')
paths={'R1':J/'R1-lane.json'} if auto else {'R2':J/'R2-lane.json','D0':J/'D0-lane.json','C3':T/'ops7/school0.json','C4':T/'ops7/school1.json'}
lock=(D/'station.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
prev={};events=D/'events-station.jsonl'
while True:
 try:
    states={}
    for name,p in paths.items():
        if not p.exists():continue
        r=json.loads(p.read_bytes());state=r.get('phase','unverified');states[name]=state
        if prev.get(name)!=state:
            with events.open('a') as f:f.write(json.dumps(dict(time=time.time(),job=name,phase=state,policy='按 12-04 预定处理'),ensure_ascii=False)+'\n')
            prev[name]=state
    rows=[]
    for path in D.glob('events*.jsonl'):
        for line in path.read_text().splitlines():
            try:r=json.loads(line);rows.append((r['time'],r['job'],r['phase']))
            except (ValueError,KeyError):pass
    s='# Task 9 · 服务器派发事件（北京时间）\n\n|时间|作业|事件|\n|---|---|---|\n'
    for ts,n,phase in sorted(rows):s+=f"|{time.strftime('%m-%d %H:%M:%S',time.gmtime(ts+8*3600))}|{n}|{phase}|\n"
    p=D/'queue.md';tmp=p.with_suffix('.tmp');tmp.write_text(s);tmp.replace(p)
 except Exception as e:print(e,flush=True)
 time.sleep(10)
