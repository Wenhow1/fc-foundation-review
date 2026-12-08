"""Low-priority school-side final/best archive. Pull only allowlisted completed models and public metrics."""
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time
from school_backup import get,remote,sha

REMOTE='/root/autodl-tmp/fc/runs/task29'
ARTIFACTS=['screen/decision.json','screen/decision.md','screen/decision_amend1.json','screen/decision_amend1.md','confirm/final.json','confirm/final.md','confirm/paired.tsv','confirm/skipped.json','knowledge/final.json','knowledge/final.md']
def archive(root):
    os.umask(0o077);root.mkdir(exist_ok=True,parents=True)
    lock=(root/'archive.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=root/'backups.json';verified=json.loads(p.read_text()) if p.exists() else {}
    while True:
        try:
            completed=remote(f"find {REMOTE} -mindepth 3 -maxdepth 3 -name completed.json -printf '%P\\n'").splitlines()
            for x in completed:
                if not re.fullmatch(r'(screen|confirm|knowledge)/(V[0-4]|K|KR)_(11|12|13)(_random)?/completed.json',x):continue
                path=x.rsplit('/',1)[0]
                if path in verified:continue
                receipt=json.loads(remote('cat '+REMOTE+'/'+x))
                info={}
                for name,expected in [(f"epoch_{receipt['epoch']:03}.pt",receipt['final_sha256']),('best.pt',receipt['best_sha256'])]:
                    src=REMOTE+'/'+path+'/'+name;dest=root/'checkpoints'/path/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists() or sha(dest)!=expected:
                        temp=dest.with_suffix('.incoming');get(src,temp)
                        assert sha(temp)==expected;temp.replace(dest)
                    info[name]={'bytes':dest.stat().st_size,'sha256':expected}
                verified[path]=info;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(verified,indent=2)+'\n');tmp.replace(p)
            files=remote(f"test ! -d {REMOTE}/reports/multiview_c5 || find {REMOTE}/reports/multiview_c5 -type f -printf '%P\\n'").splitlines()
            for name in set(ARTIFACTS)&set(files):
                dest=root/'reports/multiview_c5'/name
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True,parents=True);tmp=dest.with_suffix('.incoming');get(REMOTE+'/reports/multiview_c5/'+name,tmp);tmp.replace(dest)
            decision='screen/decision_amend1.json' if 'screen/decision_amend1.json' in files else 'screen/decision.json'
            if decision in files and 'knowledge/final.json' in files:
                d=json.loads((root/'reports/multiview_c5'/decision).read_text())
                if d['winner'] and 'confirm/final.json' not in files:
                    time.sleep(90);continue
                expected=4+int(not d['control_reused'])+2+(4 if d['winner'] else 0)
                if len(verified)==expected:return
        except (OSError,ValueError,AssertionError,RuntimeError,ConnectionError) as exc:print(type(exc).__name__,flush=True)
        except Exception as exc:print(type(exc).__name__,flush=True)
        time.sleep(90)
if __name__=='__main__':archive(Path(sys.argv[1]))
