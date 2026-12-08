"""School fMRIPrep priority queue. Publish aggregate status, keep cases on the host."""

from collections import Counter
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission')
SZ = Path('/disk2/processed_data/SZ_BIDS/fmri/task7_S2_20261203')
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE/'oom30'), str(BASE/'code'), str(SZ/'priority4'), str(SZ)]
import design_pool as legacy
import pool as sz_pool
import timing

prep = legacy.prep
w = prep.w
GIB = 2**30
TIERS = ('abide_external', 'sz_pilot', 'sz_first', 'abide_development')
EXPECTED = dict(abide_external=112, sz_pilot=1, sz_first=349, abide_development=784)
PREFIX = 'fc-prep1206-'


def inventory():
    entry = w.read(SZ/'priority4/jobs.private.json')
    rows = {t: entry[t] for t in ('abide_external', 'sz_first', 'abide_development')}
    rows['sz_pilot'] = [None]
    assert all(len(rows[t]) == EXPECTED[t] for t in TIERS)
    assert Counter(r['site'] for r in rows['abide_external']) == {'BNI_1': 58, 'EMC_1': 54}
    people = [int(r['person'][4:]) for t in ('abide_external', 'abide_development') for r in rows[t]]
    assert len(set(people)) == len(people)
    return rows


def report_flag(folder):
    about = list((folder/'derivatives').glob('sub-*/figures/*desc-about_T1w.html'))
    if len(about) != 1:
        return None
    report = about[0].read_text()
    if 'fMRIPrep command:' not in report:
        return None
    return bool(re.search(r'\S\s--fs-no-reconall(?=\s|<)', report))


def verify_inputs(rows):
    old, extra = legacy.rows()
    known = {int(r['person'][4:]): r for r in old + list(extra.values())}
    ext_ids = {int(r['person'][4:]) for r in rows['abide_external']}
    dev_ids = {int(r['person'][4:]) for r in rows['abide_development']}
    assert set(known) == dev_ids | (ext_ids & set(known)) and len(ext_ids & set(known)) == 54
    for tier in ('abide_external', 'abide_development'):
        for row in rows[tier]:
            number = int(row['person'][4:])
            if number in known:
                assert all(Path(row[k]).samefile(known[number][k]) for k in ('t1','bold','json'))
            else:
                assert tier == 'abide_external' and row['site'] == 'BNI_1'
                for key in ('t1', 'bold', 'json'):
                    p = Path(row[key]).resolve(strict=True)
                    assert p.is_relative_to(w.BIDS) and ('ABIDEII-BNI_1' in p.parts)

    records = {}
    for tier in ('abide_external', 'abide_development'):
        flags = [report_flag(prep.PRIVATE/r['person']) for r in rows[tier]
                 if (prep.PRIVATE/r['person']/prep.RECEIPT).is_file()]
        assert None not in flags and all(flags), f'Inconsistent fMRIPrep provenance in {tier}'
        records[tier] = {'completed': len(flags), 'confirmed_fs_no_reconall': sum(flags)}
    return records


def markers(tier, row):
    if tier == 'sz_pilot':
        return ROOT/'sz-pilot-done.json', ROOT/'sz-pilot-review.json'
    if tier == 'sz_first':
        folder = sz_pool.folder(tier, row)
        return folder/'done.json', folder/'review.json'
    folder = prep.PRIVATE/row['person']
    return folder/prep.RECEIPT, folder/'prep_review.json'


def pilot():
    rows = w.read(SZ/'inputs.private.json')
    assert len(rows) == 2 and w.read(SZ/'approved_flag.json')['fs_no_reconall'] is True
    timing.state = lambda **info: w.dump(ROOT/'sz-pilot-progress.json', dict(time=time.time(), **info))
    extractor = sz_pool.extractor()
    for i, (row, arm) in enumerate(zip(rows, ('flag_on', 'pilot_second')), 1):
        timing.state(stage='working', pilot=i)
        f = SZ/arm
        timing_receipt = timing.prep(row, arm, True)
        assert timing_receipt['fs_no_reconall'] and timing_receipt['version'] == '21.0.1'
        assert timing_receipt['input_sha'] == {k:w.sha(Path(row[k])) for k in ('t1','bold','json')}
        qc = extractor(row, f)
        assert qc['frames'] == 210 and len(qc['confound_columns']) == 29 and set(qc['fc']) == {'AAL116','CC200'}
        w.dump(f/'pilot_fc_qc.json', dict(qc, fs_no_reconall=True, recipe='motion24_comp5', pipeline='fMRIPrep 21.0.1'))
    w.dump(ROOT/'sz-pilot-done.json', dict(n=2, fc=['AAL116','CC200'], confound_columns=29, fs_no_reconall=True))
    w.dump(SZ/'pilots_status.json', dict(stage='two_complete_review_QC_before_pool', time=time.time(), n=2))


def worker(tier, index):
    row = inventory()[tier][index]
    done, failed = markers(tier, row)
    if done.exists() or failed.exists():
        return
    try:
        if tier == 'sz_pilot':
            pilot()
        elif tier == 'sz_first':
            assert w.read(SZ/'approved_flag.json')['fs_no_reconall'] is True
            sz_pool.job(tier, index)
        else:
            # Keep the original ordinary preprocessing entry and the existing derivatives.
            mirror = legacy.EXTRA.parent/'raw-mirror'
            if Path(row['t1']).is_relative_to(mirror):
                w.BIDS = mirror
            w.eligible = lambda: [row]
            prepare = w.prepare

            def prepare_checked(r, folder, license_path):
                prepare(r, folder, license_path)
                assert report_flag(folder) is True

            w.prepare = prepare_checked
            prep.one(row['person'])
            assert report_flag(done.parent) is True
            record = w.read(done)
            w.dump(done, dict(record, fs_no_reconall=True, provenance='fMRIPrep participant report'))
    except Exception as exc:
        failed.parent.mkdir(parents=True, exist_ok=True)
        if not failed.exists():
            w.dump(failed, dict(error=type(exc).__name__, time=time.time(), stage=tier))
        raise


def active_workers():
    active = {cpu: (unit, int(budget), None) for cpu, (_, unit, budget) in legacy.running().items()}
    units = subprocess.check_output(['systemctl','--user','list-units','--state=active,activating',
                                     '--plain','--no-legend',PREFIX+'*.scope'],text=True)
    for line in units.splitlines():
        unit = line.split()[0]
        slot, tier, index = unit.removeprefix(PREFIX).removesuffix('.scope').split('-')
        cpu = prep.SLOTS[int(slot)]
        assert cpu not in active
        active[cpu] = (unit, int(legacy.unit_info(unit,'MemoryMax'))//GIB, (TIERS[int(tier)], int(index)))
    return active


def schedule():
    with (ROOT/'pool.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = inventory()
        children = {}
        while True:
            active = active_workers()
            for key, proc in list(children.items()):
                if proc.poll() is None:
                    continue
                if not any(key == v[2] for v in active.values()):
                    tier, index = key
                    done, failed = markers(tier, rows[tier][index])
                    if not done.exists() and not failed.exists():
                        failed.parent.mkdir(parents=True, exist_ok=True)
                        w.dump(failed, dict(exit_code=proc.returncode, time=time.time()))
                    del children[key]
            busy = {v[2] for v in active.values()} | set(children)
            status, pending_by_tier = {}, {}
            for tier in TIERS:
                counts = Counter()
                pending = []
                for i, row in enumerate(rows[tier]):
                    done, failed = markers(tier, row)
                    if done.exists():counts['completed'] += 1
                    elif failed.exists():counts['review'] += 1
                    elif (tier,i) in busy:counts['active'] += 1
                    else:pending.append(i)
                status[tier] = {k: counts[k] for k in ('completed','review','active')} | {'pending':len(pending)}
                pending_by_tier[tier] = pending
            stage = next((t for t in TIERS if status[t]['completed'] < .8*EXPECTED[t] or
                          status[t]['active'] or status[t]['pending']), None)
            w.dump(ROOT/'status.json', dict(time=time.strftime('%F %T %z'), stage=stage or 'complete', counts=status,
                   legacy_in_flight=sum(v[2] is None for v in active.values()), max_parallel=4, fs_no_reconall=True))
            if stage is None or not (pending_by_tier[stage] or status[stage]['active']):
                return

            avail = int(next(x for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:')).split()[1])/2**20
            for unit, budget, _ in active.values():
                cg = legacy.unit_info(unit,'ControlGroup')
                mm = Path('/sys/fs/cgroup')/cg.lstrip('/')/'memory.stat'
                anon = int(dict(x.split() for x in mm.read_text().splitlines()).get('anon', 0))/GIB if mm.exists() else 0
                avail -= max(0,budget-anon)
            budget = 16 if stage.startswith('sz_') else 13
            pending = iter(pending_by_tier[stage])
            for slot,cpu in enumerate(prep.SLOTS):
                if cpu in active:
                    continue
                i = next(pending,None)
                if i is None or avail < budget+8 or os.getloadavg()[0] > 32:
                    break
                if shutil.disk_usage(BASE).free/GIB < 90+15*(1+len(active)) or shutil.disk_usage(SZ).free/GIB <= 90:
                    break
                if not (BASE/'runtime/oci.ready').is_file() or w.installed_license() is None:
                    break
                unit = f'{PREFIX}{slot}-{TIERS.index(stage)}-{i}.scope'
                cmd=['systemd-run','--user','--scope','--quiet','--slice=fc-prepworkers.slice','--unit='+unit,
                     f'--property=MemoryMax={budget}G','--property=MemorySwapMax=0','nice','-n','15','ionice','-c','3',
                     'taskset','-c',cpu,sys.executable,'-u',str(Path(__file__).resolve()),'one',stage,str(i)]
                children[stage,i] = subprocess.Popen(cmd,env=dict(os.environ,FMR_BUDGET_GIB=str(budget)))
                avail -= budget
            time.sleep(15)


if __name__ == '__main__':
    os.umask(0o077)
    mode = sys.argv[1]
    if mode == 'check':
        report = verify_inputs(inventory())
        w.dump(ROOT/'provenance.json', dict(preexisting=report, priority=TIERS, fs_no_reconall=True, version='21.0.1'))
        print(report)
    elif mode == 'one':
        worker(sys.argv[2],int(sys.argv[3]))
    elif mode == 'pool':
        schedule()
