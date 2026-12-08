#!/bin/bash
# Run on AutoDL after staging the two school checkpoints and starting the pilot.
set -euo pipefail
umask 077
cd /root/autodl-tmp/fc/runs/task33_downstream
exec 8>start.lock
flock -n 8 || exit 0
trap 'echo "{\"state\":\"preflight_failed\",\"check\":\"logs/batch.log\"}" > status.json' ERR
echo '{"state":"preflight"}' >status.json
for tick in $(seq 1 360); do
  if [[ -f ckpt/random_11.pt && -f ckpt/V0_12.pt && -f private/V4_11/sz_cobre/fold4.npz ]]; then break; fi
  sleep 5
done
test -f ckpt/random_11.pt && test -f ckpt/V0_12.pt
/root/autodl-tmp/fc/envs/fc310/bin/python code/check_pilot.py
bash code/batch.sh
