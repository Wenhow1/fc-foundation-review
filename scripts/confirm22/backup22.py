"""School-side checkpoint archive and aggregate-only final report staging."""
import sys,os,json,time
from pathlib import Path
from datetime import datetime
from school_backup import get,remote,sha
DEST='/root/autodl-tmp/fc/runs/task22'
TAGS=[f'{arm}_{s}' for arm in ('C0','C5') for s in (11,12,13)]
def main(root):
    os.umask(0o077)
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/'backups.json'
    rows=json.loads(receipt.read_text()) if receipt.exists() else {}
    while True:
        try:
            for tag in TAGS:
                if tag in rows:continue
                ready=remote(f'test -s {DEST}/{tag}/epoch_020.pt && test -s {DEST}/aggregate/{tag}_epochs.json && echo ready || true').strip()
                if not ready:continue
                summary=json.loads(remote('cat '+DEST+'/aggregate/'+tag+'_epochs.json'))
                if len(summary['history'])!=20:continue
                files={}
                for name in ('epoch_020.pt','best.pt'):
                    src=DEST+'/'+tag+'/'+name
                    h=remote('sha256sum '+src).split()[0]
                    d=root/'checkpoints'/tag;d.mkdir(parents=True,exist_ok=True)
                    f=d/name
                    if not f.exists() or sha(f)!=h:
                        temp=f.with_suffix('.incoming')
                        get(src,temp)
                        if sha(temp)!=h:raise ValueError('incomplete transfer')
                        temp.replace(f)
                    files[name]=dict(sha256=h,bytes=f.stat().st_size)
                rows[tag]=files;t=receipt.with_suffix('.tmp');t.write_text(json.dumps(rows,indent=2)+'\n');t.replace(receipt)
            if len(rows)==len(TAGS) and remote('test -s '+DEST+'/aggregate/final.json && echo ready || true').strip():
                get(DEST+'/aggregate/final.json',root/'final.json')
                for tag in TAGS:get(DEST+'/aggregate/'+tag+'_epochs.json',root/(tag+'_epochs.json'))
                return
        except Exception as exc:print(datetime.now(),type(exc).__name__,flush=True)
        time.sleep(90)
if __name__=='__main__':main(Path(sys.argv[1]))
