"""Sample the device and, when supported, the worker's own SM activity."""
import os
import subprocess
import threading
import time
from statistics import mean

class Monitor:
    def __init__(self):
        self.rows=[]
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                lines=subprocess.check_output(["nvidia-smi","pmon","-s","u","-c","1"],text=True,timeout=5).splitlines()
                sm=next((int(r[3]) for r in (l.split() for l in lines) if len(r)>4 and r[1]==str(os.getpid()) and r[3].isdigit()),None)
                gpu=int(subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines()[0])
                mem=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True,timeout=5)
                mib=next((int(m.strip()) for p,m in (r.split(",") for r in mem.splitlines()) if p.strip()==str(os.getpid()) and m.strip().isdigit()),0)
                self.rows.append((sm,gpu,mib))
            except (subprocess.SubprocessError,ValueError,OSError):
                pass
            self.stop.wait(2)
    def finish(self):
        self.stop.set();self.thread.join(6)
        sm=[r[0] for r in self.rows if r[0] is not None]
        return dict(samples=len(self.rows),sm_samples=len(sm),process_sm_percent=mean(sm) if sm else None,
                    device_util_percent=mean(r[1] for r in self.rows) if self.rows else None,
                    sampled_peak_MiB=max((r[2] for r in self.rows),default=0))
