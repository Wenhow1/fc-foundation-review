"""Preregistered Task 17 tickets and reference choices."""
from pathlib import Path
from seed12 import IDENTITY, REFERENCES

D = Path(__file__).resolve().parent
ARMS = {
    'ID-C3ns-lambda0.01': (0.01, 'C3ns-s11-half', ('C3ns-s11-half',)),
    'ID1a-lambda0.01': (0.01, 'ID1a', ('ID1a', 'C2')),
    'ID-C3ns-lambda0.001': (0.001, 'C3ns-s11-half', ('C3ns-s11-half', 'ID-C3ns-lambda0.01')),
}
MAIN = {'ID-C3ns-lambda0.01': 'C3ns-s11-half', 'ID1a-lambda0.01': 'C2',
        'ID-C3ns-lambda0.001': 'C3ns-s11-half'}
_weight, _base, _ = ARMS[REFERENCES[IDENTITY]]
ARMS[IDENTITY] = (_weight, _base, (REFERENCES[IDENTITY],))
MAIN[IDENTITY] = REFERENCES[IDENTITY]


def eligible(tag):
    higher = list(ARMS)[:list(ARMS).index(tag)]
    return all(any((D/'jobs'/t/file).is_file()
                   for file in ('train/first-lr.json','train/done.json','train/status.json','failed.json'))
               for t in higher)
