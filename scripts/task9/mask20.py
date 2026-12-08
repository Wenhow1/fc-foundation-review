"""Task 20 registration and ordering shared by training, admission and reporting."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NM0, P1B, NM30 = ARMS = ('NM0-C3ns-half', 'P1b10-C3ns-half', 'NM30-C3ns-half')
BASELINE = 'C3ns-s11-half'
MASK_SPECS = {NM0:(0., 0.), P1B:(.2, .10), NM30:(.3, 0.)}
NEW_ORDER = ('J5-eq-half', NM0, 'C3ns-long-half', P1B, 'J5-full-half', NM30)


def dispatched(name):
    root = ROOT/'jobs'/name
    return any((root/f).is_file() for f in
               ('train/first-lr.json','train/done.json','train/status.json','failed.json'))


def eligible(name):
    if not all((ROOT/'jobs'/name/'train/done.json').is_file()
               for name in ('TG1-tgt-C3ns','TG1-tgt-C3')):
        return False
    prerequisites = {NM0:('J5-eq-half',), P1B:('J5-eq-half',NM0),
                     NM30:('J5-eq-half',NM0,P1B,'J5-full-half')}
    return all(dispatched(tag) for tag in prerequisites[name])
