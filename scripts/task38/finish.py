"""School CPU coordinates completed checkpoints and the conditional P3 follow-up."""
from pathlib import Path
import fcntl,json,shlex,sys,time,subprocess,os
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D))
from guard import remote,sync,digest
A='/root/autodl-tmp/fc';R=D/'runs/task38';R.mkdir(parents=True,exist_ok=True)
lock=(R/'finish.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def has(path):return bool(remote(f'test -s {path} && echo yes || true').strip())
def cpu(*args):
    subprocess.run(['nice','-n','15','bash','entry.sh','ops/task38/heldout38.py',*args],cwd=D,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True)
def heldout(arm,d,dest):
    d.mkdir(exist_ok=True)
    if not (d/'heldout_retrieval.json').exists():
        ck=d/'last.pt'
        if not (d/'done.json').exists():
            ck=d/'evaluation_checkpoint.pt'
            src=dest+'/last.pt';checksum=remote('sha256sum '+src).decode().split()[0]
            if not ck.exists() or digest(ck)!=checksum:
                sync(src,ck,False);assert digest(ck)==checksum
        cpu('encode',arm,str(ck))
    sync(d/'heldout_retrieval.json',dest+'/heldout_retrieval.json',True)
def tick():
    completed=[]
    for arm in ['X0','X1','X2','X3','X1R','X2R','X3R']:
        dest=f'{A}/runs/task38/{arm}';d=R/arm;ck=d/'last.pt'
        if (d/'done.json').exists() and not has(dest+'/done.json'):
            sync(ck,dest+'/incoming.pt',True)
            remote(f'echo "{digest(ck)}  {dest}/incoming.pt" | sha256sum -c --status && mv {dest}/incoming.pt {dest}/last.pt')
            for f in ['epochs.json','done.json']:sync(d/f,dest+'/'+f,True)
        if not has(dest+'/done.json'):continue
        if not has(dest+'/heldout_retrieval.json'):heldout(arm,d,dest)
        if not remote(f'test -f {dest}/evaluated.ok && echo yes || true').strip():
            if not has(dest+'/eval.pid'):
                cmd=f'nohup bash {A}/ops/task38/eval.sh {arm} >{dest}/eval.log 2>&1 </dev/null & echo $! >{dest}/eval.pid'
                remote(cmd)
            continue
        completed.append(arm)
    if not all(a in completed for a in ('X0','X1','X2','X3')):return
    all_done=True
    for arm in ('X1','X2','X3'):
        dest=f'{A}/runs/task38/{arm}';d=R/arm;d.mkdir(exist_ok=True)
        for b in ['X0']+([arm+'R'] if arm+'R' in completed else []):
            p=f'{dest}/comparison_{b}.json'
            if not has(dest+'/heldout_vs_'+b+'.json'):
                cpu('pairs',arm,b);sync(d/('heldout_vs_'+b+'.json'),dest+'/heldout_vs_'+b+'.json',True)
            if not has(p):remote(f'cd {A} && nohup nice -n 15 envs/fc310/bin/python ops/task38/score38.py {arm} {b} >{dest}/score_{b}.log 2>&1 </dev/null',timeout=600)
            sync(p,d/('comparison_'+b+'.json'),False)
        z=json.loads((d/'comparison_X0.json').read_text())
        if z['pass123']:
            (d/'eligible_for_mismatch.json').write_text(json.dumps(z))
            if arm+'R' not in completed:all_done=False
    return all_done
while True:
    try:
        if tick():break
    except Exception as e:print(time.time(),repr(e),flush=True)
    time.sleep(120)
