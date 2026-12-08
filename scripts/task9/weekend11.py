"""Task 11 tags share the existing dispatcher's peak and restore gates."""
from pathlib import Path
import json
from mask20 import ARMS as MASK20, NEW_ORDER, eligible as eligible20
from abcd19 import ARMS as ABCD19, eligible as eligible19
from identity17 import ARMS as ID17, eligible as eligible17
from continuation13 import CONDITIONAL, read as read_continuation
from stability14 import JOBS as S14, UNCONDITIONAL, dispatched, terminal, eligible as stability_eligible
from seed12 import LONG, IDENTITY, REFERENCES
from task21 import JOBS as TASK21, SUP, eligible as eligible21

J4_PRIORITY = ('J4-half', 'J4-original')
T15_C3 = ('C3-s12-half', 'C3-s13-half')
T15_J4 = 'J4-s12-half'
T15 = (*T15_C3,T15_J4)
TG1_TASK15 = ('TG1-tgt-C3ns','TG1-tgt-C3')
J4_JOBS = (*J4_PRIORITY,T15_J4)
JOBS = (*J4_PRIORITY,'C3-s12','C3-s13','C3ns-s11','C2-s13','ID1a','J5-eq','J5-temp','ID1b','C3ns-s12','C3ns-s13',
        *CONDITIONAL,'P1a05-C-s12','P0-C-s12','P1a05-C-s13','P0-C-s13',*S14,*T15,*TG1_TASK15,
        *(t for t in ID17 if t not in REFERENCES),*NEW_ORDER,*REFERENCES,*TASK21)
BACKFILL = ('C2-s12','K1','K1-s12','P1a05-B-s12')

def train_entry(tag):
    if tag in TASK21:
        return 'task21_supervised.py' if tag == SUP else 'train_task21.py'
    if tag in MASK20:
        return 'train_mask20.py'
    if tag in ABCD19:
        return 'train_abcd19.py'
    if tag in ID17:
        return 'train_identity17.py'
    if tag in J4_JOBS:
        return 'train_j4_priority.py'
    if tag in T15_C3:
        return 'train15_c3.py'
    if tag in TG1_TASK15:
        return 'train_tg1_task15.py'
    if tag in UNCONDITIONAL:
        return 'train14_fill.py'
    if tag in S14:
        return 'train14.py'
    if tag in CONDITIONAL and Path(__file__).with_name('train13_next.py').is_file():
        return 'train13_next.py'
    return 'train11.py'

def eligible(tag):
    D=Path(__file__).resolve().parent
    if tag in TASK21:
        return eligible21(tag)
    if tag == IDENTITY:
        first=D/'jobs'/LONG
        if not any((first/s).is_file() for s in ('train/first-lr.json','train/done.json','train/status.json','failed.json')):
            return False
    if tag in MASK20:
        return eligible20(tag)
    if tag in ABCD19:
        return eligible19(tag)
    if tag in ID17:
        return eligible17(tag)
    if tag in TG1_TASK15:
        audit=D/'task15-tg1/audit.json'
        if not audit.is_file():return False
        check=json.loads(audit.read_bytes())
        return check['training_after']==3681 and all(check[k] is True for k in ('target_shuffle','linear_oracle','masked_zero'))
    if tag in T15:
        previous=('P0-C-s12-half','C3-s11-half','C3ns-s13-half','C3ns-s14-half')
        return all(terminal(j) for j in previous) and (tag in T15_C3 or all(dispatched(j) for j in T15_C3))
    if tag=='J4-original':
        return any((D/'jobs/J4-half'/f).is_file() for f in ('train/status.json','train/last.pt','failed.json','train/done.json')) or (
            (D/'queue.json').is_file() and json.loads((D/'queue.json').read_bytes())['active'].get('J4-half',[0,None])[1]=='train')
    if tag in S14:
        return stability_eligible(tag)
    if tag=='ID1b':
        proof=D/'id13-v2/repeat-ready.json'
        data=D/'id13-v2/data-summary.json'
        if not proof.exists() or not data.exists():return False
        p=json.loads(proof.read_bytes());audit=json.loads(data.read_bytes())
        w5=D/'jobs/J5-temp'
        w5_dispatched=any((w5/k).exists() for k in ('train/first-lr.json','failed.json','train/status.json'))
        return w5_dispatched and p['expected']==p['exported']==audit['native_repeat'] and not any(audit['exclusions'].values()) and (D/'jobs/ID1a/train/first-lr.json').exists()
    if tag in CONDITIONAL:
        result=read_continuation('continuation13.json').get('jobs',{}).get(tag,{})
        if tag.startswith('TG1') and not (D/'tg1-higham-audit'/f'{tag}-entry-verified.json').is_file():
            return False
        return result.get('state')=='pass' and result.get('owner')=='autodl'
    if tag not in ('C3ns-s12','C3ns-s13'):
        return True
    root=Path(__file__).resolve().parent/'eval'
    read=lambda t,n:json.loads((root/t/(n+'.json')).read_bytes())
    if not all((root/t/'complete.json').exists() for t in ('C3ns-s11','C3','B11')):
        return False
    return (read('C3ns-s11','reconstruction')['rest'] >= read('C3','reconstruction')['rest']-2
            and all(read('C3ns-s11',t)['auc'] >= read('B11',t)['auc']-.01 for t in ('asd','adhd','ucla')))
