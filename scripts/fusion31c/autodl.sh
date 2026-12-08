#!/bin/bash
set -eu
r=/root/autodl-tmp/fc
a=$1
export MOVE_CAP=5242880000
mkdir -p "$r/runs/task31c/$a"
cd "$r"
bash ops/fusion31c/ref.sh "$a" cuda "$r/runs/task31c/$a/gpu_check.json"
envs/fc310/bin/python - "$a" <<'PY'
import json,numpy as np,sys
a=sys.argv[1]
x,y=[json.load(open(p))['losses'] for p in (f'runs/task31c/{a}/gpu_check.json',f'ops/school_move/smoke/{a}.json')]
np.testing.assert_allclose(x,y,rtol=.001,atol=.00001)
PY
exec bash ops/fusion31c/job.sh "$a"
