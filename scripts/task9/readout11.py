"""Pick completed E20 work; keep bounded CPU capacity independent of the GPU."""
import concurrent.futures,fcntl,json,os,subprocess,time
from pathlib import Path
from weekend11 import BACKFILL,JOBS,J4_JOBS,ID17,ABCD19,TG1_TASK15
from mask20 import ARMS as MASK20, NEW_ORDER
from continuation13 import ID_REPLICAS
from seed12 import IDENTITY, REFERENCES
from task21 import ABLATIONS, SUP, JOBS as TASK21
D=Path(__file__).resolve().parent
lock=(D/'task11-cpu.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def run(tag, only_pair=False):
    dest=D/'eval'/tag
    dest.mkdir(exist_ok=True)
    with (dest/'task11-cpu.log').open('a') as log:
        extra = ('identity13.py',) if tag in ('ID1a','ID1b',*ID_REPLICAS,*ID17) else ()
        if tag in ABCD19 and tag not in REFERENCES:
            extra = ('task19/audit.py',)
        if tag in J4_JOBS:
            extra = ('j4_pair_readout.py',)
        finish=('task20_metrics.py',) if tag in MASK20 else ('seed12_metrics.py',) if tag in REFERENCES else (
               ('task21_metrics.py',) if tag in ABLATIONS else ())
        scripts=('../task10a/compare_n1.py',) if only_pair else ('evaluate.py',*extra,'../task10a/compare_n1.py',*finish)
        for script in scripts:
            if script=='evaluate.py' and (dest/'complete.json').exists():continue
            flags=['--directional'] if tag==IDENTITY and script=='identity13.py' else []
            proc=subprocess.run(['bash',str(D/'run.sh'),script,tag,*flags],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            if proc.returncode:
                if script=='j4_pair_readout.py':
                    (dest/'joint-pca-failed.json').write_text(json.dumps(dict(code=proc.returncode)))
                    continue
                (dest/'task11-cpu-failed.json').write_text(json.dumps(dict(script=script,code=proc.returncode)))
                break
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    active={}
    while True:
        for tag in list(active):
            if active[tag].done():active.pop(tag).result()
        priority=(*TG1_TASK15,*(tag for tag in ID17 if tag not in REFERENCES),*NEW_ORDER,*REFERENCES,*TASK21)
        for tag in (*priority,*(j for j in BACKFILL+JOBS if j not in priority)):
            if len(active)>=2:break
            if tag==SUP:continue
            paired=(D.parent/'task10a'/(tag+'-E20-controls.json')).exists()
            complete=(paired and (tag not in MASK20 or (D/'eval'/tag/'task20-summary.json').is_file())
                      and (tag not in REFERENCES or (D/'eval'/tag/'seed12-summary.json').is_file())
                      and (tag not in ABLATIONS or (D/'eval'/tag/'task21-summary.json').is_file()))
            if tag in active or complete or (D/'eval'/tag/'task11-cpu-failed.json').exists():continue
            procs=subprocess.check_output(['ps','-eo','args='],text=True).splitlines()
            if any(any(cmd.endswith('/'+script+' '+tag) for script in
                       ('evaluate.py','compare_n1.py','identity13.py','task20_metrics.py')) for cmd in procs):continue
            if tag not in BACKFILL and not (D/'jobs'/tag/'train/done.json').exists():continue
            active[tag]=pool.submit(run,tag)
        lower='ID-C3ns-lambda0.001'
        first='ID-C3ns-lambda0.01'
        report=D.parent/'task10a'/(lower+'-E20-controls.json')
        if len(active)<2 and lower not in active and not (D/'eval'/lower/'task11-cpu-failed.json').is_file() and report.is_file() and (D/'eval'/first/'complete.json').is_file():
            if first not in json.loads(report.read_bytes()):
                active[lower]=pool.submit(run,lower,True)
        time.sleep(15)
