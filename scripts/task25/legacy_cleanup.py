"""Remove single-link intermediates of the completed legacy design runs only."""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

os.umask(0o077)
root = Path('/root/autodl-tmp/fc')
ops = root / 'ops/task25-1208'
plan = ops / 'delete-plan-legacy.json'
items, held = [], []
for family in ('task6', 'task6-architecture02', 'task6-depth-lr1203', 'task6-repair1202'):
    for terminal in (root/'runs'/family/'train').rglob('epoch_020.pt'):
        folder = terminal.parent
        if not (folder/'metrics.json').exists() or not (folder/'done.json').exists():
            held.append(str(folder))
            continue
        for path in folder.glob('*.pt'):
            if path.name != 'last.pt' and not re.fullmatch(r'epoch_0(0[1-9]|1[0-9])\.pt', path.name):
                continue
            stat = path.lstat()
            if path.is_symlink() or stat.st_nlink != 1:
                held.append(str(path))
                continue
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            items.append(dict(path=str(path), size=stat.st_size, ino=stat.st_ino,
                              mtime=stat.st_mtime_ns, blocks=512*stat.st_blocks, sha256=digest))
with plan.open('x') as stream:
    json.dump(dict(items=items, held=held), stream)
    stream.flush()
    os.fsync(stream.fileno())
for row in items:
    path = Path(row['path'])
    stat = path.lstat()
    assert (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_nlink) == (row['ino'], row['size'], row['mtime'], 1)
    path.unlink()
    with (ops/'removed-legacy.jsonl').open('a') as journal:
        print(json.dumps(row), file=journal)
(ops/'cleanup4.json').write_text(json.dumps(dict(count=len(items), held=len(held), freed={'B':sum(r['blocks'] for r in items)}, after=shutil.disk_usage(root).free)))
