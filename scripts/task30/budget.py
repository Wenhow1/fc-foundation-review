"""Charge concurrent queue allocations in small, crash-safe wall-clock increments."""
import fcntl
import os
import signal
import threading
import time
from common import RUN, read, dump

class BudgetStop(Exception):
    pass

class Lease:
    def __init__(self, job, round_no):
        self.job,self.round=job,str(round_no)
        self.stop=threading.Event()
        self.until=0.
    def adjust(self, amount):
        path=RUN/"gpu_seconds.json"
        with (RUN/"budget.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            book=read(path) if path.exists() else {}
            item=book.setdefault(self.job,dict(round=self.round,seconds=0.))
            used=sum(x["seconds"] for x in book.values() if x["round"]==self.round)
            limit={"1":9.5, "2":2.5, "3":12.0,"4":8.0,"5":6.0}[self.round]*3600
            if self.round in ("2","3"):
                # Second round retains its original reservation and may spend unused supplement.
                used2=sum(x["seconds"] for x in book.values() if x["round"]=="2")
                used3=sum(x["seconds"] for x in book.values() if x["round"]=="3")
                limit=(14.5*3600-used3 if self.round=="2" else 12*3600-max(0.,used2-2.5*3600))
            amount=min(amount,max(0.,limit-used))
            item["seconds"]=max(0.,item["seconds"]+amount)
            dump(path,book)
            return amount
    def extend(self):
        while not self.stop.wait(max(0.,self.until-time.monotonic())):
            seconds=self.adjust(30.)
            if seconds<.01:
                os.kill(os.getpid(),signal.SIGUSR1)
                return
            self.until=time.monotonic()+seconds
    def __enter__(self):
        def exhausted(*_):
            raise BudgetStop("round GPU-time allowance exhausted")
        signal.signal(signal.SIGUSR1,exhausted)
        seconds=self.adjust(30.)
        if seconds<.01:
            raise BudgetStop("round GPU-time allowance exhausted")
        self.until=time.monotonic()+seconds
        self.thread=threading.Thread(target=self.extend,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*_):
        self.stop.set()
        self.thread.join()
        self.adjust(-max(0.,self.until-time.monotonic()))
