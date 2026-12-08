"""Run the equal-update ABCD control once after the three existing AutoDL GPU jobs."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from budget_dependencies import argv_snapshot, decision, facts
from budget_schedule import describe, expected_lr, roster_blocks

ROOT = Path(__file__).resolve().parent
OPS = ROOT / 'ops'
ORIGINAL = ROOT.parent / 'task6'
REL = Path('design-region-v1/design-abcd/full-b16-w0.1')
REF_REL = Path('design-region-v1/design-clean/full-b16-w0.1')
REF = ORIGINAL / 'train' / REF_REL
DEPS = [
    (ROOT.parent/'task6-depth-lr1203/train'/REF_REL, 'full'),
    (ROOT.parent/'task6-depth-lr1203/train/design-region-v1/design-clean/full-4L-b16-w0.1', 'full-4L'),
    (ROOT.parent/'task6-profile-mask50-1203/train/design-region-v1/design-clean/profile-mask-50-b16-w0.1', 'profile-mask-50'),
]
GIB = 2**30
MIN_DISK = 16 * GIB
CLEAN = '26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331'
ABCD = '0c30b8e9be0ac868542a5fafdf3bee3804a3a0b46a8eea87191aef5b0ca00a9b'
CLEAN_CK = '2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as fp:
        digest=hashlib.sha256()
        for block in iter(lambda:fp.read(1<<20),b''):
            digest.update(block)
        return digest.hexdigest()


def save(path, value):
    temp = path.with_suffix('.next')
    temp.write_text(json.dumps(value, allow_nan=False)+'\n')
    temp.replace(path)


def state(phase, **details):
    row = dict(phase=phase, time=time.time(), supervisor=os.getpid(), **details)
    last = read(OPS/'state.json') if (OPS/'state.json').exists() else {}
    if last.get('phase') != phase or last.get('supervisor') != os.getpid():
        with (OPS/'events.jsonl').open('a') as fp:
            fp.write(json.dumps(row)+'\n')
    save(OPS/'state.json', row)


def preflight():
    import torch
    roster = ROOT/'split-design'
    clean_file, abcd_file = roster/'Clean.json', roster/'Clean+ABCD.json'
    assert (sha(clean_file), sha(abcd_file)) == (CLEAN,ABCD)
    clean = read(clean_file)['people']
    abcd = read(abcd_file)['people']
    assert [k for k in abcd if not k.startswith('ABCD/')] == clean and len(abcd)-len(clean)==9092
    assert len(set(abcd))==12809 and not any(k.startswith('ABIDE-II/') for k in abcd)
    val_file = ROOT/'private/validation.json'
    tests_file=roster/'site-tests.json'
    assert sha(val_file)=='09327d71d8cd6211c19ee82f741e40bddba49d0c4bffb06b677e28e5878d7255'
    assert sha(tests_file)=='7f9a5ab1c9cda26183358e4533d5a5eb2e10032d3f754889f26a72a6a2cdf802'
    assert not set(abcd).intersection(read(val_file))
    assert not set(abcd).intersection(r['key'] for rows in read(tests_file).values() for r in rows)
    original=read(REF/'done.json')
    assert (original['updates'], original['epoch'], original['config']['split'])==(4660,20,CLEAN)
    assert sha(REF/'epoch_020.pt')==CLEAN_CK
    for name,digest in original['config']['source'].items():
        assert sha(ORIGINAL/name)==digest
        if name!='v2_train.py':
            assert sha(ROOT/name)==digest
    sched=describe(roster_blocks(abcd,3717,20), abcd, 16)
    # Check the signed original code and optimizer in every archived reference block.
    for i in range(1,21):
        ck=torch.load(REF/f'epoch_{i:03d}.pt',mmap=True,map_location='cpu',weights_only=False)
        assert ck['step']==233*i and ck['config']==original['config']
        assert ck['optimizer']['param_groups'][0]['lr']==expected_lr(233*i,233,20,16)
        del ck
    save(OPS/'preflight.json', dict(budget=sched, clean_e20_sha256=CLEAN_CK,
         original_source=original['config']['source'], reference_optimizer_boundaries_verified=20,
         fixed_validation_overlap=0, disease_site_holdouts_overlap=0, abide_ii_people=0,
         reference_updates=4660,reference_batch_pattern=[232,16,1,5],
         optimizer_peak=.004, warmup_updates=233, cosine_final=0.0))


def verify_smoke():
    import torch
    directory=ROOT/'smoke/design-region-v1/design-abcd/full-b2-w0.1'
    for i in (1,2):
        ck=torch.load(directory/f'epoch_{i:03d}.pt',mmap=True,map_location='cpu',weights_only=False)
        row=ck['history'][-1]
        assert (i,2*i)==(ck['epoch'],ck['step'])
        assert ck['step']==row['updates'] and row['person_presentations']==3
        assert row['schedule_sha256']==ck['config']['budget']['update_signatures'][i-1]
        assert math.isfinite(row['val_recon']) and ck['best']==min(r['val_recon'] for r in ck['history'])
    history=read(directory/'metrics.json')
    for name in ('best','last'):
        ck=torch.load(directory/f'{name}.pt',mmap=True,map_location='cpu',weights_only=False)
        if name=='best':
            assert ck['history'][-1]['val_recon']==min(r['val_recon'] for r in history)
        else:
            assert ck['history']==history and ck['step']==4
    assert read(directory/'done.json')['updates']==4
    save(OPS/'smoke-verified.json',dict(blocks=2,updates=4,person_presentations=6,
         cpu_restart_after_block1=True, validation=[r['val_recon'] for r in history],
         batch_lr_hashes_checked=True,best_last_reloaded=True))


def run(stage, cmd, **extra):
    with (OPS/(stage+'.log')).open('a') as log:
        p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                           env=dict(os.environ,**extra))
        state(stage, child=p.pid)
        if p.wait():
            raise RuntimeError(f"{stage} failed: see {stage}.log")


def smi(query):
    return subprocess.check_output(['nvidia-smi', '-i','0',query,'--format=csv,noheader,nounits'], text=True).strip()


def disk_budget():
    # Original E20 is the largest checkpoint for this architecture. Budget another MiB for added metadata.
    unit=(REF/'epoch_020.pt').stat().st_size + 2**20
    existing=sum((ROOT/'train'/REL/f'epoch_{i:03d}.pt').is_file() for i in range(1,21))
    unsaved=20-existing
    # Each reference H1 directory has ~1.19 GiB of features and results. Allow 2 GiB per outstanding job.
    pending_h1=sum(not (ROOT.parent/('task6-dev20-'+tag)/'ops/status.json').is_file() or
                   read(ROOT.parent/('task6-dev20-'+tag)/'ops/status.json').get('state') not in ('complete','failed')
                   for tag in ('base1e-4-2L','base1e-4-4L','profile-mask-50','abcd-budget4660'))
    return dict(checkpoint_unit_bytes=unit,unsaved_blocks=unsaved,checkpoint_bytes=unit*unsaved,
                one_atomic_checkpoint_bytes=unit, cpu_H1_reserved_bytes=2*GIB*pending_h1,
                shared_floor_bytes=5*GIB, required_bytes=max(MIN_DISK,unit*(unsaved+1)+(2*pending_h1+5)*GIB))


def wait_capacity(required):
    while True:
        free=int(smi('--query-gpu=memory.free'))
        temp=int(smi('--query-gpu=temperature.gpu'))
        processes=smi('--query-compute-apps=pid')
        disk=shutil.disk_usage(ROOT).free
        needed=disk_budget()
        if not processes and temp<80 and free>=required+2048 and disk>=needed['required_bytes']:
            return dict(free_mib=free,temperature_c=temp,disk_gib=disk/GIB,disk_budget=needed,gpu_processes=[])
        state('waiting_capacity',gpu_free_mib=free,temperature_c=temp,compute_pids=processes.splitlines(),
              required_mib=required+2048,disk_free_gib=disk/GIB,required_disk_gib=needed['required_bytes']/GIB)
        time.sleep(60)


def wait_dependencies(phase='training'):
    absent={arm:0 for _,arm in DEPS}
    record=OPS/('prior-'+phase+'.json')
    last={}
    while True:
        rows={}
        argv=argv_snapshot()
        for folder,arm in DEPS:
            info=facts(folder,arm,argv,CLEAN)
            absent[arm]=0 if (info['owner_lock'] or info['train_lock'] or info['train_pids'] or info['readout_pids']) else absent[arm]+1
            outcome,reason=decision(info,phase,absent[arm])
            rows[arm]=dict(outcome=outcome,reason=reason,evidence=info)
        now=time.time()
        save(record,dict(time=now,phase=phase,arms=rows))
        for arm, row in rows.items():
            if row['outcome']!=last.get(arm):
                with (OPS/'events.jsonl').open('a') as fp:
                    fp.write(json.dumps(dict(time=now,phase='predecessor_'+phase,arm=arm,**row))+'\n')
                last[arm]=row['outcome']
        pending=[arm for arm,r in rows.items() if r['outcome']=='waiting']
        if not pending:
            return
        if phase=='training':
            state('waiting_prior_training',pending_gpu_jobs=pending)
        time.sleep(60)


def main():
    preflight()
    verify_smoke()
    wait_dependencies()
    flags=['--cohort','design-abcd','--arm','full','--batch','16']
    pk=ROOT/'measure'/REL/'peak.json'
    if not pk.exists():
        wait_capacity(8192)
        run('peak_measurement',['bash','v2_run.sh','measure',*flags],V2_GPU_BUDGET_MIB='8192')
    peak=read(pk)
    assert peak['batch']==16 and len(peak['nodes'])==32
    assert all(sorted(peak['nodes'][i:i+2])==[379,416] for i in range(0,32,2))
    cap=math.ceil(peak['peak_reserved']/2**20*1.25)+1536
    if cap>8192:
        raise RuntimeError('Measured peak exceeds registered 8 GiB limit')
    training = ROOT/'train'/REL
    if not (training/'done.json').exists():
        admission = wait_capacity(cap)
        save(OPS/'admission.json',dict(**admission, budget_mib=cap, margin_mib=2048,
             peak_reserved_bytes=peak['peak_reserved'], timestamp=time.time()))
        run('training',['bash','v2_run.sh','train',*flags],V2_GPU_BUDGET_MIB=str(cap))
    done=read(training/'done.json')
    assert done['epoch']==20 and done['updates']==4660 and done['config']['budget']==read(OPS/'preflight.json')['budget']
    assert (training/'epoch_020.pt').is_file()
    run('development_H1',['nice','-n','17',sys.executable,'-Bu','readout_abcd.py'],CUDA_VISIBLE_DEVICES='')
    state('complete')


if __name__=='__main__':
    os.umask(0o077)
    with (OPS/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except Exception as exc:
            state('failed',error=repr(exc))
            raise
