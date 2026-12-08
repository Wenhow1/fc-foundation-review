import json
import sys,time
from pathlib import Path
from school_backup import sha,remote,get
ARMS=('M1','M2','M3','M4')
REMOTE='/root/autodl-tmp/fc/runs/task23'
def main(root,arms=ARMS,remote_root=REMOTE):
    root.mkdir(exist_ok=True,parents=True)
    receipt=root/'backups.json'
    done=json.loads(receipt.read_text()) if receipt.exists() else {}
    while True:
        try:
            for arm in arms:
                if arm in done:continue
                if not remote(f'test -s {remote_root}/aggregate/{arm}_epochs.json && echo yes || true').strip():continue
                h=json.loads(remote(f'cat {remote_root}/aggregate/{arm}_epochs.json'))
                if len(h['history'])!=10:continue
                d=root/'checkpoints'/arm;d.mkdir(exist_ok=True,parents=True);saved={}
                for name in ('epoch_010.pt','best.pt'):
                    path=f'{remote_root}/{arm}/{name}';digest=remote('sha256sum '+path).split()[0];dst=d/name
                    if not dst.exists() or sha(dst)!=digest:
                        tmp=dst.with_suffix('.incoming');get(path,tmp)
                        if sha(tmp)!=digest:raise ValueError('backup mismatch')
                        tmp.replace(dst)
                    saved[name]=dict(sha256=digest,bytes=dst.stat().st_size)
                done[arm]=saved;tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(done,indent=2)+'\n');tmp.replace(receipt)
            if set(done)==set(arms) and remote(f'test -s {remote_root}/aggregate/final.json && echo yes || true').strip():
                get(remote_root+'/aggregate/final.json',root/'final.json')
                return
        except Exception as exc:print(type(exc).__name__,flush=True)
        time.sleep(90)
if __name__=='__main__':
    if sys.argv[2:]==['fine']:main(Path(sys.argv[1]),('M5','M6'),REMOTE+'_fine')
    else:main(Path(sys.argv[1]))
