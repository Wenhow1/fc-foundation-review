"""Task 19 registry. GPU admission opens after both TG1 E20 receipts."""
from pathlib import Path
from seed12 import LONG

D=Path(__file__).resolve().parent
ARMS={
    'J5-eq-half': dict(cohort='design-abcd',people=12809,total=4660,warm=233),
    'C3ns-long-half': dict(cohort='design-clean',people=3717,total=16020,warm=233),
    'J5-full-half': dict(cohort='design-abcd',people=12809,total=16020,warm=801),
}
ARMS[LONG] = ARMS['C3ns-long-half'].copy()
BASELINE='C3ns-s11-half'


def eligible(tag):
    complete=all((D/'jobs'/x/'train/done.json').is_file() for x in ('TG1-tgt-C3ns','TG1-tgt-C3'))
    first=D/'jobs/J5-eq-half'
    return complete and (tag=='J5-eq-half' or any((first/s).exists() for s in
                         ('train/first-lr.json','train/done.json','failed.json','train/status.json')))
