"""Task 22 registration and dispatch conditions, fixed before scoring."""
from pathlib import Path
import json

D = Path(__file__).resolve().parent
Q = D.parent
OUT = D/'results'
MODEL = 'C3ns-s11-half'
ALLV = 'ALLV-C3ns-half'
SHORT = ('Z1-ABCDdemean','Z2-ABCDsplit')
Z3 = 'Z3-ABCDz'
Z5 = 'Z5-allz'
CAP25 = {'J6-cap25':4660, 'J6-cap25-eqClean':3717*20//12}
STANDARDIZED = (Z3,Z5)
ABCD_SHORT = (*SHORT,Z3)
LONG = tuple(tag+'-long' for tag in ABCD_SHORT)
Z_GATES = (*ABCD_SHORT,Z5,*CAP25)
RESTORE = ('2L-PFold','2L-NM0','2L-CoordLin','2L-lowLR')
CONTINUATIONS = {'C2-continue-half':'C2','2L-half-continue':'2L-half'}
DEPTH = ('2L-half',*RESTORE)
DEPTH_REPLICA = '2L-half-s12'
DEPTH_PAIRS = {'2L-half':'C3ns-s11-half', DEPTH_REPLICA:'C3ns-s12-half', ALLV:MODEL}
C2_FINAL_SHA = '9dc66a210c0ff18e40367de41d1791c3cdd44a3cca74c4498ce4984eda06e485'
C2_PARENT = D/'private'/'weights'/'C2-E20-last-copy.pt'
LR_RATES = {
    'C3ns-s11-lr2p5e-5':2.5e-5,
    MODEL:5e-5,
    'C3ns-s11-lr1e-4':1e-4,
    'C3ns-s11-lr2e-4':2e-4,
}
LR_JOBS = tuple(tag for tag in LR_RATES if tag!=MODEL)
JOBS = (*SHORT,*LONG,*STANDARDIZED,'2L-half',*CONTINUATIONS,*RESTORE,*LR_JOBS,*CAP25,ALLV)
G = ('NM50-C3ns-half','PFold-C3ns-half','CoordLin-C3ns-half')


def spec(tag):
    if tag in CAP25:
        return dict(cohort='design-abcd',people=12809,total=CAP25[tag],warm=233,
                    clean_per_batch=12,abcd_per_batch=4)
    expanded = tag in (*ABCD_SHORT,*LONG)
    long = tag in LONG
    return dict(cohort='design-abcd' if expanded else 'design-clean', people=12809 if expanded else 3717,
                total=16020 if long else 4660,warm=801 if expanded and long else 233)


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def job(tag):
    return Q/'jobs'/tag


def verdict(tag):
    return read(OUT/f'{tag}-gate.json')


def terminal_epoch(tag):
    return 40 if tag in CONTINUATIONS else 20


def status(tag):
    folder = job(tag)
    if (folder/'failed.json').is_file() or (folder/'train/status.json').is_file():
        return 'failed'
    if read(folder/'train/done.json').get('epoch')==terminal_epoch(tag):
        return 'complete'
    if (folder/'train/first-lr.json').is_file():
        return 'started'
    return 'queued'


def depth_order():
    branch = read(OUT/'depth-decision.json').get('branch')
    additional = RESTORE if branch=='restore' else ()
    return ('2L-half', *additional)


def allviews_measure_ready():
    return ((job(ALLV)/'smoke/restore-verified.json').is_file()
            and (OUT/'allviews20-sampling.json').is_file())


def allviews_train_ready():
    order=read(OUT/'allviews20-order.json')
    if not order or not allviews_measure_ready():
        return False
    for tag in order['ahead']:
        folder=job(tag)
        if not any((folder/p).is_file() for p in ('train/done.json','train/status.json','failed.json')):
            return False
    if status('2L-half')=='complete':
        gate=verdict('2L-half')
        if not gate and not (OUT/'2L-half-error.json').is_file():
            return False
        if gate.get('complete') and gate['rest']<25:
            return status('2L-half-continue') in ('complete','failed')
    return True


def eligible(tag):
    if not (job(tag)/'smoke/restore-verified.json').is_file():
        return False
    if not (OUT/'training-fc.json').is_file() or any(status(g)!='complete' for g in G):
        return False
    if tag==ALLV:
        return allviews_train_ready()
    if tag in CAP25:
        # Both tickets may run concurrently with existing work after admission.
        return (job('J5-eq-half')/'train/done.json').is_file() and tag in read(OUT/'cap25-schedule-audit.json')
    if tag in SHORT:
        return True
    if tag in LONG:
        return verdict(tag.removesuffix('-long')).get('promote') is True
    if any(status(t)!='failed' and not verdict(t).get('complete') for t in SHORT):
        return False
    if any(verdict(t).get('promote') and status(t+'-long')=='queued' for t in SHORT):
        return False
    if tag==Z3:
        return True
    if tag==Z5:
        return status(Z3) in ('complete','failed')
    if tag in CONTINUATIONS:
        if tag=='C2-continue-half':
            return status('2L-half') in ('complete','failed')
        result = verdict('2L-half')
        return status('2L-half')=='complete' and result.get('complete') is True and result['rest']<25.
    if tag in LR_JOBS:
        # Keep the existing first 2-layer ticket ahead of the scan.
        return status('2L-half') in ('started','complete','failed')
    order = depth_order()
    if tag not in order or any(verdict(t).get('stop') for t in DEPTH):
        return False
    return all(status(t)=='failed' or verdict(t).get('complete') for t in order[:order.index(tag)])
