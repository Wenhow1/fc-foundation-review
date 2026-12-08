#!/bin/bash
set -eu
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
arm=$1
while [[ ! -f "$b/$arm/train/done.json" ]]; do sleep 45; done
if [[ $arm == E12 ]]; then
  cd "$R/queue"
  python - <<'PY'
import json
from pathlib import Path
from submit import submit
b=Path('/root/autodl-tmp/fc/runs/arch25')
p=json.loads((b/'E12/measure/capacity.json').read_text())['peak_MiB']
cap=int((p*1.2+640)//128+1)*128
submit(dict(id='arch25b-E12-adapt',priority='P3',reserve_mib=cap+1536,cwd=str(b),argv=['bash',str(b/'ext/run.sh'),'E12','adapt',str(cap)],requires_file=None,pace_file=None,reference_seconds=None))
PY
fi
bash "$b/code/readout.sh" "$arm"
bash "$b/code/sites_full.sh" "$arm"
