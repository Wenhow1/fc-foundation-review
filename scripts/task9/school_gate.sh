#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
job=$1
case "$job" in
 P2plain-B-s12|P1a05-B-s12) entry=entry.py; out="jobs/$job/smoke" ;;
 TV-B) entry=../task10/temporal.py; out="jobs/$job/smoke" ;;
 C2-s12) entry=c2_replica.py; out="jobs/$job/smoke" ;;
 J4-s12|K1-s12) entry=extra.py; out="../task7-k/$job/smoke" ;;
 *) exit 2 ;;
esac
mkdir -p "$out"
exec 9>"$out/gate.lock"
flock 9
test ! -f "$out/restore-verified.json" || exit 0
export CUDA_VISIBLE_DEVICES=
for epoch in 1 2; do
 THROUGH=$epoch bash school_profile.sh "$entry" "$job" smoke
done
if [[ "$job" == J4-s12 ]]; then
 /home/project-user/neurostorm_2d/.venv/bin/python - "$out" <<'PY'
import json, sys, torch
from pathlib import Path
p=Path(sys.argv[1])
history=json.loads((p/'metrics.json').read_text())
assert len(history)==2 and all(r['seed']==12 and r['n_validation']==1 for r in history)
for name, epoch in [('epoch_001',1),('epoch_002',2),('last',2),('best',min(history,key=lambda r:r['validation_mse'])['epoch'])]:
 ck=torch.load(p/(name+'.pt'),map_location='cpu',weights_only=False,mmap=True)
 assert ck['optimizer']['state'] and ck['model'] and ck['history']==history[:epoch]
assert json.loads((p/'done.json').read_text())==history[-1]
(p/'restore-verified.json').write_text(json.dumps(dict(epochs=2,seed=12)))
PY
else
 bash school_profile.sh verify_smoke.py "$(cd "$out" && pwd)"
fi
