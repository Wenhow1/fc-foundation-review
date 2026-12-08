"""Record the two existing background schedules through Beijing noon, without dispatching jobs."""
import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

BJT=dt.timezone(dt.timedelta(hours=8))
END=dt.datetime(2026,12,3,12,tzinfo=BJT).timestamp()
HERE=Path(__file__).resolve().parent
SCHOOL=Path('/data2/project-user/neurostorm_2d/fc_foundation')
AUTO=Path('/root/autodl-tmp/fc/runs')


def selected(root,rel,fields):
    path=root/rel
    if not path.is_file():return None
    try:
        v=json.loads(path.read_bytes())
        return {k:v[k] for k in fields if k in v}
    except (ValueError,OSError):return {'read':'unavailable'}


def snapshot(host):
    if host=='school':
        result={t:selected(SCHOOL,f'task6/knowledge-frozen-1203/r2/formal/{t}/status.json',('phase','complete','people','time')) for t in ('asd','adhd','ucla')}
        result['prep']=selected(SCHOOL,'abide2_fmriprep_admission/v21_0_1/prep_status.json',('stage','time','completed','active','pending','review'))
        result['calibration']=selected(SCHOOL,'task6/calibration20/audit-design/status.json',('completed','total','time'))
        result['retry']=selected(SCHOOL,'abide2_fmriprep_admission/oom30/status.json',('stage','time'))
        result['school_gpu']=selected(SCHOOL,'task6/regional-negative-weight025-1203/ops/infonce/status.json',('state','time','mode'))
    else:
        result={'budget':selected(AUTO,'task6-abcd-budget1203/ops/state.json',('phase','time','pending_gpu_jobs')),
                'three_tasks':selected(AUTO,'task6-dev20-abcd-budget4660/ops/status.json',('state','checkpoint_sha256','tasks')),
                'full_width':selected(AUTO,'task6-fullwidth-followup1203/abcd-budget4660/status.json',('state','aggregate_sha256')),
                'rest2':selected(AUTO,'task6-budget-rest2-1203/aggregate.json',('people','views_per_person','updates_per_arm'))}
        for path in ('task6-depth-lr1203','task6-profile-mask50-1203'):
            for p in (AUTO/path/'train/design-region-v1/design-clean').glob('*/progress.json'):
                result[p.parent.name]=selected(AUTO,p.relative_to(AUTO),('epoch','updates','time'))
    result.update(host=host,checked=dt.datetime.now(BJT).isoformat(timespec='seconds'))
    return result


def main(host):
    os.umask(0o077)
    while True:
        now=time.time()
        obj=snapshot(host)
        with (HERE/'samples.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
        if now>=END:
            p=HERE/'noon.json'
            tmp=p.with_suffix('.tmp')
            tmp.write_text(json.dumps(obj,indent=2)+'\n')
            tmp.replace(p)
            return
        time.sleep(min(600,max(0,END-time.time())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host',choices=('school','autodl'))
    main(p.parse_args().host)
