"""Serial Task 25 GPU tickets alongside existing Task 9 jobs."""
import fcntl,json,math,os,shutil,subprocess,time
from pathlib import Path
import torch
Q=Path(__file__).resolve().parents[1]
HERE=Q/'task25'
def read(p):return json.loads(p.read_text())
def admit(gpu,host):
    roster=read(Q/'queue.json')
    other=sum(a[2] for a in roster['active'].values())+roster.get('other_reserved',0)
    # Legacy jobs use eight GiB host reservations each, plus the active paired CPU readout.
    reserved=8*len(roster['active'])+8+5  # J6/readout and serial CPU head fits
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
    return (other+gpu<=28*1024 and reserved+host<=30 and free>gpu+2048
            and shutil.disk_usage(Q).free>=12*2**30)
def live_commands():
    for entry in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            data=entry.read_bytes()
        except (OSError,PermissionError):
            continue
        if data:yield data

def run():
    for tag in ('D1-row25','Y0-noYale25','Y1-noYaleABCD25'):
        d=Q/'jobs'/tag
        while not (d/'smoke/epoch_002.pt').exists():time.sleep(8)
        for name in ('epoch_001','epoch_002','best','last'):
            ck=torch.load(d/'smoke'/f'{name}.pt',mmap=True,map_location='cpu',weights_only=False)
            assert ck['config']['task11']==tag and ck['optimizer']['state']
        assert ck['epoch']==2 and ck['step']>=2
        (d/'smoke/restore-verified.json').write_text(json.dumps(dict(epoch=2,updates=ck['step'])))
        for mode in ('measure','train'):
            dest=d/mode
            marker=dest/('peak.json' if mode=='measure' else 'done.json')
            # A supervisor restart may leave its independent trainer alive.
            while any((str(HERE/'arms25.py')+' '+tag+' '+mode).encode() in
                      entry.replace(b'\0',b' ')
                      for entry in live_commands()):
                time.sleep(20)
            if marker.exists():continue
            peak=d/'measure/peak.json'
            budget=10240 if mode=='measure' else math.ceil(read(peak)['peak_reserved']/2**20*1.25)+1536
            while not admit(budget,8):time.sleep(20)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',V2_GPU_BUDGET_MIB=str(budget),CUBLAS_WORKSPACE_CONFIG=':4096:8')
            with (d/f'{mode}.log').open('a') as log:
                result=subprocess.run(['bash',str(Q/'run.sh'),'task25/arms25.py',tag,mode],env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode or not marker.exists():
                (d/'task25-failure.json').write_text(json.dumps(dict(mode=mode,code=result.returncode)))
                break
if __name__=='__main__':
    os.umask(0o077)
    with (HERE/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
