"""Honor prior jobs, including their explicit failure and genuinely abandoned lanes."""
import fcntl
import json
import os
from pathlib import Path

TAGS = {'full':'base1e-4-2L', 'full-4L':'base1e-4-4L','profile-mask-50':'profile-mask-50'}


def json_if_present(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def locked(path):
    # Use existing files read-only. Probing a shared lock cannot create a new queue or worker.
    try:
        with path.open('rb') as fp:
            try:
                fcntl.flock(fp,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def argv_snapshot(proc=Path('/proc')):
    result={}
    for path in proc.glob('[0-9]*/cmdline'):
        try:
            argv=path.read_bytes().rstrip(b'\0').split(b'\0')
            result[int(path.parent.name)]=[os.fsdecode(a) for a in argv]
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    return result


def facts(folder,arm,argv,clean_sha):
    root=folder.parents[3]
    ops=root/'ops'
    depth=arm!='profile-mask-50'
    owner=json_if_present(ops/'state.json')
    lane=json_if_present(ops/arm/'state.json') if depth else owner
    tag=TAGS[arm]
    job=root.parent/('task6-dev20-'+tag)
    status=json_if_present(job/'ops/status.json')
    checkpoint=json_if_present(folder/'done.json')
    complete=(checkpoint.get('epoch'),checkpoint.get('updates'),checkpoint.get('config',{}).get('arm'),
              checkpoint.get('config',{}).get('split'))==(20,4660,arm,clean_sha) and (folder/'epoch_020.pt').is_file()
    trainers=[];readers=[]
    for pid,args in argv.items():
        explicit_arm=any(args[i]=='--arm' and value==arm for i,value in enumerate(args[1:]))
        if explicit_arm and any(str(root/name) in args for name in ('v2_device.py','v2_train.py','v2_run.sh')):
            trainers.append(pid)
        if (str(root/'depth_lr_readout.py') in args and arm in args or str(job) in args):
            readers.append(pid)
    return dict(arm=arm,lane_state=lane.get('stage') or lane.get('phase'),
                lane_error=lane.get('error'),supervisor_state=owner.get('stage') or owner.get('phase'),
                supervisor_error=owner.get('error'),supervisor_outcome=owner.get('outcomes',{}).get(arm),
                owner_lock=locked(ops/('queue.lock' if depth else 'lock')),train_lock=locked(folder/'run.lock'),
                train_pids=trainers,readout_pids=readers,readout_state=status.get('state'),
                readout_error=status.get('error'),checkpoint_verified=complete,
                stability_gate_stopped=(folder/'gate/blocked.json').is_file())


def decision(info,phase,absent_samples):
    gpu_busy=info['train_lock'] or info['train_pids']
    if gpu_busy or phase=='readout' and info['readout_pids']:
        return 'waiting','registered worker or training lock still active'
    if phase=='training' and info['checkpoint_verified']:
        return 'complete','registered E20 checkpoint and receipt verified'
    if phase=='readout' and info['readout_state']=='complete':
        return 'complete','CPU H1 reported completion'
    if phase=='readout' and info['readout_state']=='failed':
        return 'released_after_failure',info['readout_error'] or 'CPU H1 reported failure'
    if info['lane_state'] in ('failed','admission_failed','stopped_at_400') or info['stability_gate_stopped']:
        return 'released_after_failure',info['lane_error'] or info['lane_state'] or 'stability gate stopped training'
    if info['supervisor_state']=='queue_failed' or info['supervisor_outcome'] in ('failed','stopped'):
        return 'released_after_failure',info['supervisor_error'] or info['supervisor_outcome'] or 'queue_failed'
    if phase=='readout' and info['lane_state']=='complete':
        return 'complete','owning CPU readout dispatcher reported completion'
    if not info['owner_lock'] and absent_samples>=2:
        return 'released_after_abandonment','two polls without supervisor lock, registered worker, or successful receipt'
    return 'waiting','existing supervisor / child or missing second observation'
