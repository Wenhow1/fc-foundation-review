"""Publish only the ONRC retry counters and the regular aggregate admission files."""
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

import sync_batches as sync


def main():
    if os.environ.get("TASK28_SSH_INTERFACE") == "en0":
        sync.SSH[1:1] = ["-o","ProxyCommand=/usr/bin/nc -b en0 %h %p"]
    lock = (Path(sync.git("rev-parse","--absolute-git-dir"))/"onrc42-sync.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            raw = json.loads(subprocess.check_output(sync.SSH + [f"nice -n 19 cat {sync.SCHOOL}/onrc42.json"],
                                                      text=True,timeout=30))
            s = {k:int(raw.get(k,0)) for k in ("total","completed","people_with_fc","views")}
            assert s['total']==42 and 0<=s['people_with_fc']<=s['completed']<=42
            assert s['people_with_fc']<=s['views']<=2*s['people_with_fc']
            path = sync.OUT / "onrc42.json"
            previous = json.loads(path.read_text()) if path.exists() else None
            if previous != s:
                sync.publish(sync.snapshot())
                path.write_text(json.dumps(s,indent=2)+"\n")
                sync.git("add","--",str(path))
                sync.git("commit","-m","Update ONRC high-memory retry counts")
            sync.git("pull","--rebase","origin","main")
            sync.git("push","origin","HEAD:main")
            if s["completed"]==42:
                return
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            print(type(exc).__name__,flush=True)
        time.sleep(180)


if __name__=="__main__":
    main()
