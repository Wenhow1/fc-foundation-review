"""Per-job lock and durable exit receipt allow the dispatcher to be restarted independently."""
import fcntl
import os
import subprocess
import sys
from datetime import datetime
from pipeline import Q,put,read
def now():return datetime.now().astimezone().isoformat()
def run(tag):
    lock=(Q/'locks'/tag).open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    receipt=Q/'receipts'/(tag+'.json');live=Q/'active'/(tag+'.json')
    if receipt.exists():return
    j=read(Q/'jobs'/(tag+'.json'));start=now()
    with (Q/'logs'/(tag+'.log')).open('a') as f:
        try:
            p=subprocess.Popen(j['argv'],cwd=j['cwd'],stdout=f,stderr=subprocess.STDOUT)
            put(live,dict(id=tag,pid=p.pid,runner=os.getpid(),boot_start=open(f'/proc/{p.pid}/stat').read().split()[21],start=start))
            rc=p.wait()
        except OSError as exc:
            print(type(exc).__name__,str(exc),file=f);rc=127
    put(receipt,dict(id=tag,start=start,end=now(),returncode=rc));live.unlink(missing_ok=True)
if __name__=='__main__':run(sys.argv[1])
