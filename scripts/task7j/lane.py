"""Run one bounded lane after the existing training receipts and CPU gates."""
import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable'
sys.path.insert(0,str(T))
from fullwidth_school_guard import can_admit,card_state
variant=sys.argv[1];school=not str(T).startswith('/root/');card=1 if variant=='R2' else 0
def read(p):return json.loads(p.read_bytes())
def status(phase,**kw):
    p=D/(variant+'-lane.json');tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(phase=phase,time=time.time(),**kw)));tmp.replace(p)
def await_file(path,stage):
    status(stage)
    while not path.is_file():time.sleep(20)
def terminal(path):
    return (path/'done.json').exists() or ((path/'status.json').exists() and read(path/'status.json').get('status')=='unstable')
lock=(D/(variant+'-lane.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
base=T/'train/design-region-v1/design-clean/stable'
if variant=='D0':
    await_file(D.parent/'task7-k/depth-released.json','waiting_J4_K1')
    await_file(D/'D0/smoke/resume_verified.json','waiting_D0_smoke')
else:
    seed=12 if school else 13
    await_file(base/f'seed-{seed}/tanh/full-b16-w0.1/done.json',f'waiting_seed_{seed}_E20')
    await_file(D/variant/'smoke-residual-v2/resume_verified.json','waiting_CPU_smoke')
    await_file(D/'approved-mean.private.json','waiting_mean_roster_decision')
    if variant=='R2':await_file(D/'R1-admitted.json','waiting_R1_admission')
env=dict(os.environ,J_VARIANT=variant,CUDA_VISIBLE_DEVICES=str(card),CUBLAS_WORKSPACE_CONFIG=':4096:8')
for mode in ('measure','train'):
    out=D/variant/(mode if variant=='D0' else mode+'-residual-v2')
    if mode=='train' and terminal(out):break
    if mode=='measure' and (out/'peak.json').exists():continue
    peak=out.parent/('measure' if variant=='D0' else 'measure-residual-v2')/'peak.json'
    budget=8192 if mode=='measure' else math.ceil(read(peak)['peak_reserved']*1.25/2**20)+1536
    while True:
        state=card_state(card)
        if state['temperature_c']<80 and (can_admit(state,budget) if school else state['available_mib']>=budget):break
        status('waiting_capacity',budget=budget);time.sleep(30)
    env['V2_GPU_BUDGET_MIB']=str(budget);status(mode,budget=budget)
    proc=subprocess.Popen(['bash',str(D/'gpu-entry.sh'),mode],env=env)
    hot=None
    while proc.poll() is None:
        time.sleep(5)
        if school:
            state=card_state(card,proc.pid)
            hot=(hot or time.monotonic()) if state['temperature_c']>85 else None
            if not can_admit(state,budget) or (hot and time.monotonic()-hot>300):
                proc.terminate();proc.wait();lock.close();time.sleep(30);os.execv(sys.executable,[sys.executable,__file__,variant])
    if proc.returncode and not terminal(out):status('failed',returncode=proc.returncode);sys.exit(1)
status('terminal')
