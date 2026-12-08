"""Fixed V2-stable lanes. The machine-local release records one common decoder."""
import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
from fullwidth_school_guard import card_state,can_admit,try_lock,write,read
ROOT=Path(__file__).resolve().parent
OPS=ROOT/'ops7'
OPS.mkdir(exist_ok=True)
SCHOOL=not str(ROOT).startswith('/root/')
lane=sys.argv[1]
def folder(mode,arm,seed,cohort,decoder):
    base=ROOT/mode/'design-region-v1'/cohort/'stable'/f'seed-{seed}'/decoder
    if mode=='measure':base=base/'formal-warmup'
    return base/(arm+'-b16-w'+('0' if arm=='noSim' else '0.1'))
def run_job(arm,seed,cohort,decoder,through):
    card=int(lane[-1]) if SCHOOL else 0
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES=str(card),V2_GPU_BUDGET_MIB='8192')
    args=['--stable','--arm',arm,'--seed',str(seed),'--cohort',cohort,'--batch','16','--decoder',decoder]
    train=folder('train',arm,seed,cohort,decoder)
    peak=folder('measure',arm,seed,cohort,decoder)/'peak.json'
    if SCHOOL:
        import school_probe_queue as guard
        env['FC_V2_RUNTIME']=str(guard.RUNTIME)
    # A supervisor may be reattached to a process already writing this exact run.
    while (train/'run.lock').exists():
        owned=try_lock(train/'run.lock')
        if owned is not None:
            owned.close();break
        time.sleep(10)
    for mode in ['measure','train']:
        if mode=='measure' and peak.exists():continue
        if mode=='train' and (train/'metrics.json').exists() and len(read(train/'metrics.json'))>=through:return True
        if (train/'status.json').exists() and read(train/'status.json')['status'] in ['unstable','above_reference']:return False
        budget=8192 if mode=='measure' else math.ceil(read(peak)['peak_reserved']/2**20*1.25)+1536
        env['V2_GPU_BUDGET_MIB']=str(budget)
        while True:
            state=card_state(card)
            valid=(can_admit(state,budget) if SCHOOL else state['available_mib']>=budget)
            if state['temperature_c']<80 and valid:break
            write(OPS/(lane+'.json'),dict(phase='waiting_capacity',arm=arm,seed=seed,decoder=decoder,card=card))
            time.sleep(30)
        write(OPS/(lane+'.json'),dict(phase=mode,arm=arm,seed=seed,decoder=decoder,card=card))
        with (OPS/(lane+'.log')).open('a') as log:
            proc=subprocess.Popen(['bash',str(ROOT/'v2_run.sh'),mode,*args,'--through',str(through)],env=env,stdout=log,stderr=subprocess.STDOUT)
            hot=None
            while proc.poll() is None:
                if SCHOOL:
                    state=card_state(card,proc.pid)
                    hot=(hot or time.monotonic()) if state['temperature_c']>85 else None
                    if not can_admit(state,budget) or (hot and time.monotonic()-hot>300):
                        proc.terminate();proc.wait();time.sleep(30)
                        return run_job(arm,seed,cohort,decoder,through)
                time.sleep(3)
            if proc.returncode:
                if (train/'status.json').exists() and read(train/'status.json')['status'] in ['unstable','above_reference']:return False
                raise RuntimeError(f'{mode} failed: {lane}.log')
    return True

def main():
    release=OPS/'recipe.json'
    if lane=='auto':
        # Serialize on this card: peak measurements and the long ABCD run retain their own space.
        decoder='linear'
        if not run_job('full',11,'design-clean',decoder,2):
            decoder='tanh'
        write(OPS/'admission.json',dict(decoder=decoder,reference_seed=11))
        contrast=subprocess.Popen([sys.executable,__file__,'same'],stdin=subprocess.DEVNULL)
        if not run_job('full',11,'design-clean',decoder,20):
            if decoder=='tanh':raise RuntimeError('fallback unstable')
            decoder='tanh'
            if not run_job('full',11,'design-clean',decoder,20):raise RuntimeError('fallback unstable')
        write(release,dict(decoder=decoder,reference_seed=11,clean_E20=True))
        if contrast.wait():raise RuntimeError('sameAtlas lane failed; inspect same.json')
        jobs=[('full',11,'design-abcd'),('full',13,'design-clean')]
        if decoder!=read(OPS/'admission.json')['decoder']:
            jobs.insert(0,('sameAtlas',11,'design-clean'))
    elif lane=='seed13':
        decoder=read(OPS/'recipe.json')['decoder']
        jobs=[('full',13,'design-clean')]
    elif lane=='same':
        decoder=read(OPS/'admission.json')['decoder']
        jobs=[('sameAtlas',11,'design-clean')]
    else:
        release=OPS/'admission.json'
        while not release.exists():
            write(OPS/(lane+'.json'),dict(phase='waiting_reference_recipe'));time.sleep(30)
        decoder=read(release)['decoder']
        jobs=([('noSim',11,'design-clean'),('pretrain-1L',11,'design-clean')] if lane=='school0' else
              [('full',12,'design-clean'),('full-4L',11,'design-clean')])
    for arm,seed,cohort in jobs:
        if not run_job(arm,seed,cohort,decoder,20):
            if decoder=='tanh' or not run_job(arm,seed,cohort,'tanh',20):raise RuntimeError('fallback unstable')
    write(OPS/(lane+'.json'),dict(phase='complete'))
with (OPS/(lane+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:main()
    except Exception as exc:
        write(OPS/(lane+'.json'),dict(phase='error',reason=str(exc)));raise
