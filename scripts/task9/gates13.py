"""Record numerical TG0 criteria without implicitly passing separate leakage checks."""
import json,time,fcntl,subprocess,os
from pathlib import Path
D=Path(__file__).resolve().parent
lock=(D/'gates13.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.loads(p.read_bytes())
def put(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj));tmp.replace(p)
while True:
    folder=D/'tg0-lw';tags=('asd','adhd','ucla')
    if all((folder/(t+'.json')).exists() for t in tags):
        v=[read(folder/(t+'.json')) for t in tags]
        assert [r['n'] for r in v]==[757,277,171]
        b=any(-r['paired']['d-b']['delta'][0]>=.02 and r['paired']['d-b']['ci'][0][1]<0 for r in v)
        e=sum(r['paired']['e-d']['delta'][0]>=.01 for r in v)>=2
        fixed=all(abs(r['paired']['c-b']['delta'][0])<=.01 for r in v)
        check=folder/'leakage-checks.json'
        checks=read(check) if check.exists() else {}
        put(folder/'admission.json',dict(TG0_pass=b or e,b_vs_d=b,e_vs_d=e,fixed_reference_usable=fixed,**{k:checks.get(k) for k in ('target_shuffle','linear_oracle','masked_zero')}))
        if (b or e) and not (folder/'preparation-attempt.json').exists():
            put(folder/'preparation-attempt.json',dict(started=time.time()))
            with (folder/'tg1-prepare.log').open('a') as log:
                run=subprocess.run(['bash',str(D/'run.sh'),'tg1_target.py','prepare'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
            put(folder/'preparation-end.json',dict(code=run.returncode))
        if not (b or e) or check.exists():break
    time.sleep(60)
