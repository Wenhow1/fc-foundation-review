"""Single AutoDL queue. The four formal jobs have lower priority than all task-22 training."""
import sys,os,math,subprocess,fcntl,time
from datetime import datetime
from pathlib import Path
import torch
import numpy as np
from scale_queue import memory,put,read
from runtime23 import worker,Model,config,update,get_matrices
from train23 import RUN
from admission23 import Pace,gpu_workers,priority_ready,headroom
from launch_estimates import report,train_rate
from statistics import median
from radius_gate import verified_release
from fine_report import collect
from gps_capacity_run import V1
OPS=Path(__file__).resolve().parent
ARMS=('M1','M2','M3','M4')
def now():return datetime.now().astimezone().isoformat()
def capacity(arm):
    worker.configure_gpu()
    cap=int(os.environ["FC_MV_TEST_MIB"])
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    c=config('C0');m=Model(c,arm).cuda();opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    rng=torch.Generator().manual_seed(23)
    items=[]
    for n,a in [(116,'Schaefer116'),(246,'BN246'),(349,'Gordon349'),(379,'Glasser379'),(416,'Schaefer416')]:
        fc=torch.corrcoef(torch.randn(n,96,generator=rng));fc=(fc+fc.T)*.5;fc.fill_diagonal_(1)
        items.append((a,fc,torch.rand(n,3,generator=rng)))
    times=[]
    for t in range(1,5):
        torch.cuda.synchronize();begin=time.monotonic()
        rec=update(m,opt,{'dataset':'HCP-YA','id':'engineering'},items,1,t,c['lr'])
        assert rec['event'] is None
        torch.cuda.synchronize();times.append(time.monotonic()-begin)
    torch.cuda.synchronize()
    put(RUN/'aggregate'/(arm+'_capacity.json'),dict(seconds_per_sample=float(np.median(times[1:])),peak_MiB=worker.process_mib(),reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
        parameters=sum(p.numel() for p in m.parameters())))
def results():
    base=read(Path(os.environ['FC_SCALE_RUN'])/'aggregate'/'C0_epochs.json')['history'][-1]
    models={a:read(RUN/'aggregate'/(a+'_epochs.json')) for a in ARMS}
    assert all(len(m['history'])==10 for m in models.values())
    pairs={}
    for real,rnd in [('M1','M2'),('M3','M4')]:
        r=models[real]['history'][-1];other=models[rnd]['history'][-1]
        db=r['REST2']-base['hcp']['E'][1];dr=r['REST2']-other['REST2'];dv=r['v21']['all']['E']-base['v21']['all']['E']
        pairs[real]=dict(versus_C0=db,versus_random=dr,internal_delta=dv,qualifies=db>=1 and dr>=1 and dv>=0)
    put(RUN/'aggregate/final.json',dict(C0=base['hcp']['E'],C0_internal=base['v21'],pairs=pairs,arms=models))
def primary_reference(active,events,usage):
    """Freeze pre-M5 pace only after every still-active primary worker is on GPU."""
    starts={a:datetime.fromisoformat(ts) for ts,a,kind,*_ in events if kind=='start'}
    groups={}
    for arm in ARMS:
        p=active.get(arm)
        if p is None:
            if not any(e[1:]==[arm,'exit',0] for e in events):return None
            continue
        if not usage.get(p.pid):return None
        path=RUN/'aggregate'/(arm+'_epochs.json')
        h=read(path)['history'] if path.exists() else []
        sec=median([r['epoch_seconds'] for r in h[-3:]]) if h else train_rate(RUN/arm,starts[arm])
        if not sec:return None
        groups[arm]=dict(seconds=sec,source='completed epochs' if h else 'initial formal steps')
    return dict(groups=groups,threshold_multiplier=1.30,time=now())

def main():
    fine=RUN.parent/'task23_fine'
    primary=ARMS
    extra=('M5','M6')
    order=primary+extra
    def dest(arm):return fine if arm in extra else RUN
    locks=[]
    for directory in (RUN,fine):
        (directory/'aggregate').mkdir(parents=True,exist_ok=True)
        lk=(directory/'queue.lock').open('a')
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lk)
    if any((dest(a)/a).exists() for a in order):
        raise RuntimeError('Existing formal trajectory requires reconciliation before a new launch')
    checks=Path(os.environ['FC_MV_CHECK']);verified_release()
    root22=RUN.parent/'task22'
    reference=read(RUN/'checks/task22_runtime_reference.json')
    pace=Pace(root22,reference);views_pace=None
    active={};events=[];needs={};failed={};pending=list(order);minimum={}
    parity_done=False;primary_report=False
    def record(stage,slow=None,room=None):
        for directory,group in [(RUN,primary),(fine,extra)]:
            if directory==RUN and primary_report:continue
            label=stage
            if directory==fine and any(a in pending for a in primary):
                label='waiting_for_priority_admission'
            put(directory/'aggregate/queue.json',dict(stage=label,time=now(),active=[a for a in active if a in group],
                pending=[a for a in pending if a in group],events=[e for e in events if e[1] in group],
                failed={a:v for a,v in failed.items() if a in group},reserve_MiB=needs,pace_holds=slow or {},protected_free_MiB=room))
    while pending or active:
        for arm,p in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            del active[arm];events.append([now(),arm,'exit',rc])
            if rc:failed[arm]=rc
        if any(a in failed for a in primary) and pending and pending[0] in extra:
            record('priority_failure_review_required')
            time.sleep(30)
            continue
        if not primary_report and not any(a in active or a in pending for a in primary):
            if any(a in failed for a in primary):raise RuntimeError(str(failed))
            results()
            put(RUN/'aggregate/queue.json',dict(stage='complete',time=now(),active=[],pending=[],events=[e for e in events if e[1] in primary]))
            primary_report=True
        priority=read(root22/'aggregate/queue.json')
        free,total,usage=memory();workers=gpu_workers(usage)
        room=headroom(free,usage,workers,priority,active,needs)
        slow=pace.observe(priority['active'])
        prim_active=[a for a in active if a in primary]
        supplement=bool(pending and pending[0] in extra)
        if supplement and views_pace is None:
            ref=primary_reference(active,events,usage)
            if ref is not None:
                put(fine/'aggregate/priority_pace_reference.json',ref)
                views_pace=Pace(RUN,ref);views_pace.mark(prim_active)
        if supplement and views_pace:slow.update(views_pace.observe(prim_active))
        stage='training'
        if not priority_ready(priority,workers):stage='waiting_for_C5_13_on_GPU'
        elif slow:stage='holding_new_starts_for_priority_pace'
        elif supplement and views_pace is None:stage='observing_priority_arms_on_GPU'
        elif pending:
            arm=pending[0];kind='parity' if not parity_done else arm
            env=dict(os.environ,FC_MV_RUN=str(dest(arm)))
            if not parity_done or arm not in needs:
                if room<minimum.get(kind,4800):stage='waiting_for_probe_memory'
                else:
                    pace.mark(priority['active'])
                    env.update(FC_TEST_DEVICE='cuda',FC_CHECK_MODE='parity',FC_MV_TEST_MIB=str(min(room-700,int(total*.95))))
                    command=[sys.executable,str(OPS/'check23.py')] if not parity_done else [sys.executable,__file__,'capacity',arm]
                    record('GPU_parity' if not parity_done else 'capacity_'+arm,slow,room)
                    proc=subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                    (dest(arm)/(kind+'_probe.log')).write_text(proc.stdout)
                    if proc.returncode:
                        if 'out of memory' not in proc.stdout.lower() or room>=total-1100:raise RuntimeError(kind+' probe failed; see log')
                        minimum[kind]=room+384
                    elif not parity_done:
                        assert read(checks/'parity_cuda.json')['steps']==50
                        parity_done=True
                    else:
                        measured=read(dest(arm)/'aggregate'/(arm+'_capacity.json'))
                        needs[arm]=math.ceil(max(measured['peak_MiB'],measured['reserved_MiB']+700)*1.12+256)
                    continue
            elif room>=needs[arm]:
                with (dest(arm)/(arm+'.log')).open('a') as log:
                    active[arm]=subprocess.Popen([sys.executable,'-u',str(OPS/'train23.py'),arm],env=env,stdout=log,stderr=subprocess.STDOUT)
                pending.pop(0);events.append([now(),arm,'start']);pace.mark(priority['active'],formal=True)
                if supplement:views_pace.mark(prim_active,formal=True)
            else:stage='waiting_for_arm_memory'
        record(stage,slow,room)
        report(RUN,root22,priority,reference['groups'],events,needs,total,free,usage,workers,active)
        if pending or active:time.sleep(15)
    if failed:raise RuntimeError(str(failed))
    put(fine/'aggregate/final.json',collect(fine,RUN,Path(os.environ['FC_SCALE_RUN']),V1/'hcp_errors.private.npy'))
    record('complete')

if __name__=='__main__':
    if len(sys.argv)>1:capacity(sys.argv[2])
    else:main()
