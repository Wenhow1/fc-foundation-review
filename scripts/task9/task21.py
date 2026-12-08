"""Approved order and fixed references for Task 21."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NM50, PFOLD, COORD, SUP = JOBS = ('NM50-C3ns-half','PFold-C3ns-half','CoordLin-C3ns-half','E4-sup')
ABLATIONS = JOBS[:3]
BASELINE = 'C3ns-s11-half'


def eligible(tag):
    return all(any((ROOT/'jobs'/earlier/p).is_file() for p in
                   ('train/first-lr.json','train/done.json','train/status.json','failed.json'))
               for earlier in JOBS[:JOBS.index(tag)])
