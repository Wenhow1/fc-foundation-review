"""Relay only 20 registered public ROI derivatives over an existing school SSH connection."""
import concurrent.futures as cf
import json,re,subprocess,sys
from urllib.request import urlopen
from urllib.error import HTTPError
from collections import Counter
p=subprocess.Popen(['ssh',*sys.argv[1:],'cd /data2/project-user/neurostorm_2d/fc_foundation/task6 && python3 pcp_receive.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
jobs=json.loads(p.stdout.readline())
def fetch(job):
    pipeline,strategy,key=job
    assert re.fullmatch(r'[A-Za-z0-9_\-]+',key)
    assert pipeline in ('cpac','ccs','dparsf','niak') and strategy in ('filt_global','filt_noglobal','nofilt_global','nofilt_noglobal')
    url=f'https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/{pipeline}/{strategy}/rois_aal/{key}_rois_aal.1D'
    for _ in range(3):
        try:
            with urlopen(url,timeout=15) as f:data=f.read(10_000_000)
            if not data.startswith(b'#'):return 'invalid',b''
            return 'received',data
        except HTTPError as err:
            if err.code in (403,404):return str(err.code),b''
        except OSError:pass
    return 'unavailable',b''
counts=Counter()
with cf.ThreadPoolExecutor(8) as pool:
    for i,(status,data) in enumerate(pool.map(fetch,jobs)):
        p.stdin.write(f'{i} {len(data)}\n'.encode()+data);p.stdin.flush()
        counts[status]+=1
        if (i+1)%20==0:print(i+1,dict(counts),flush=True)
p.stdin.close()
if p.wait():raise RuntimeError('school receiver failed')
