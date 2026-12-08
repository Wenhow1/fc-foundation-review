"""Admission controller only; GPU dispatch stays with the existing shared scheduler."""
import json,sys,time
from pathlib import Path
fc=Path('/root/autodl-tmp/fc');sys.path.insert(0,str(fc/'queue'))
from submit import submit
mode=sys.argv[1];run=fc/'runs'/('task'+mode)
def read(p):return json.loads(p.read_text())
def save(name,x):
    p=run/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
while True:
    conf=fc/'runs/task29/confirm';q=read(fc/'queue/state.json')
    if mode=='32':
        arms=['S1','S2','R0'];priority='P2'
        ready=all((run/(a+'_cpu.json')).is_file() for a in arms)
        gate=True  # enqueue now with a hard execution dependency below
        reserve=12500
    else:
        arms=['F0','F1','F1R'];priority='P3';reserve=6800
        p=run/'pca.json';ready=(run/'cpu23.json').is_file() and p.is_file()
        if ready and not read(p)['passed']:
            save('admission.json',dict(state='stopped',reason='nonpositive PCA',pca=read(p)));break
        gate=all('t29-confirm-V4-'+str(s) in q['active'] or q['finished'].get('t29-confirm-V4-'+str(s))==0 for s in [11,12,13])
        # Task 32 is requested ahead of the fusion screen.
        gate=gate and all((fc/'queue/jobs'/('t32-'+a+'.json')).is_file() for a in ('S1','S2','R0'))
    if ready and gate:
        if mode=='31':save('release.json',read(p))
        for a in arms:
            job=dict(id='t'+mode+'-'+a,priority=priority,cwd=str(fc),argv=['/bin/bash',str(fc/'ops'/('task'+mode)/'job.sh'),a],
                     reserve_mib=reserve,requires_file=str(fc/'runs/task29/reports/multiview_c5/confirm/final.json'),pace_file=str(run/a/'pace.json') if mode=='32' else None,reference_seconds=None)
            submit(job)
        save('admission.json',dict(state='submitted',jobs=arms,priority=priority));break
    save('admission.json',dict(state='waiting',cpu_passed=ready,dependency_passed=gate))
    time.sleep(30)
