#!/usr/bin/env bash
set -euo pipefail
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
q="$R/runs/task6"
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" V2_GPU_BUDGET_MIB=14000
export PYTHONPATH="$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
for arm in bn region vicreg; do
 if [[ "$arm" == vicreg ]] && python -c 'import json,sys;sys.exit(not any(json.load(open(p))["passes_diagnostic"] for p in sys.argv[1:]))' "$q"/anticollapse/{bn,region}/run/done.json; then break; fi
 for epoch in 1 2; do nice -n 15 python -u "$q/anticollapse.py" "$arm" smoke --through "$epoch"; done
 for mode in measure run; do
  while [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -1) -lt 16048 ]]; do sleep 30; done
  nice -n 15 python -u "$q/anticollapse.py" "$arm" "$mode"
 done
done
