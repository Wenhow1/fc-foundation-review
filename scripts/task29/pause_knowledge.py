"""Once-only migration of the two already-running workers at their first saved boundary."""
import json
import os
import signal
import sys
import time
from pathlib import Path
from pipeline import Q,RUN,directory,name,put,read

def pause(arm):
    assert arm in ('K','KR')
    tag=name('knowledge',arm,11)
    d=directory('knowledge',arm,11)
    log=RUN/'amend1'/f'pause_{arm}.json'
    if log.exists() and read(log)['state']=='paused':return
    active=read(Q/'active'/(tag+'.json'))
    pid=active['pid']
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert cmd[-4:]==[b'knowledge',arm.encode(),b'11',b''] and cmd[-5].endswith(b'/task29/train.py')
    assert Path(f'/proc/{pid}/stat').read_text().split()[21]==active['boot_start']
    epoch=read(log)['epoch'] if log.exists() else read(d/'pace.json')['epoch']
    put(log,dict(state='waiting_for_epoch_end',epoch=epoch,pid=pid))
    while True:
        p=d/'epochs.json'
        hist=read(p)['history'] if p.is_file() else []
        if len(hist)>=epoch:
            assert len(hist)==epoch and (d/'last.pt').is_file()
            # epochs.json is atomically written after last.pt has been sealed.
            target=d/f'epoch_{epoch:03}.pt'
            if not target.exists():os.link(d/'last.pt',target)
            assert Path(f'/proc/{pid}/stat').read_text().split()[21]==active['boot_start']
            assert read(Q/'active'/(tag+'.json'))==active
            os.kill(pid,signal.SIGTERM)
            put(log,dict(state='paused',epoch=epoch,step=epoch*4113,checkpoint=str(target),pid=pid))
            return
        if not Path(f'/proc/{pid}').exists():raise RuntimeError('worker exited before boundary')
        time.sleep(.25)
if __name__=='__main__':pause(sys.argv[1])
