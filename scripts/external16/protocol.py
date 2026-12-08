"""Fixed task 16 registration. Model tags bind to completed E20 checkpoints."""
from pathlib import Path
import hashlib
import json

GROUPS = {
    'B': ('B11', 'B12', 'B13'),
    'C2 去 SimSiam': ('C2', 'C2-s12', 'C2-s13', 'C2-s14'),
    'C3 一层': ('C3', 'C3-s12', 'C3-s13'),
    'C3-half': tuple(f'C3-s{s}-half' for s in (11, 12, 13)),
    'C3ns-half': tuple(f'C3ns-s{s}-half' for s in (11, 12, 13, 14)),
    'J4 半学习率': ('J4-half', 'J4-s12-half'),
    'J4 原学习率': ('J4-original',),
    'P0-C 留出 CC200': ('P0-C', 'P0-C-s12', 'P0-C-s13'),
    'P1a05-C 留出 CC200': ('P1a05-C', 'P1a05-C-s12', 'P1a05-C-s13'),
    'TG1-tgt-C3ns': ('TG1-tgt-C3ns',),
    'TG1-tgt-C3': ('TG1-tgt-C3',),
    '原始 Pearson': ('Pearson',),
    '切空间': ('Tangent',),
}
TASKS = {
    'asd': ('ASD UM_1 + YALE', 160),
    'adhd': ('ADHD OHSU + NI', 127),
    'nyu': ('ADHD NYU', 216),
    'ucla': ('SZ COBRE', 127),
    'hcp': ('HCP-Aging 重建', 73),
    'asd-cc': ('ASD 未见 CC200 × 未见站点', None),
}
PRIMARY = ('asd', 'adhd', 'nyu', 'ucla')
BASELINES = ('Pearson', 'Tangent')
FREEZE = 1796616000
MODELS = tuple(tag for tags in GROUPS.values() for tag in tags)
LEAVEOUT = GROUPS['P0-C 留出 CC200'] + GROUPS['P1a05-C 留出 CC200']
METRICS = ('auc', 'acc', 'balanced_acc', 'sensitivity', 'specificity')
TRAIN_COUNTS = {'asd': 757, 'adhd': 277, 'ucla': 171}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.next')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(key):
    ds, person = key.split('/', 1)
    person = person.removeprefix('sub-')
    if ds in ('ABIDE-I','ABIDE-II'):
        return 'ABIDE', int(person)
    return ds, int(person) if ds == 'ADHD-200' else person


def verified_manifest(path):
    obj = read(path / 'manifest.private.json')
    for filename, expected in obj['sha256'].items():
        assert Path(filename).name == filename and digest(path / filename) == expected
    return obj
