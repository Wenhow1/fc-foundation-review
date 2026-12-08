#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/fc/runs/task33_depth
umask 077
exec 9>batch.lock
flock -n 9 || exit 0
trap 'echo "{\"state\":\"failed\"}" > status.json' ERR
echo '{"state":"running","expected_folds":25}' > status.json
printf '%s\n' asd adhd sz_cobre sz_ucla sz_pooled | xargs -P2 -n1 bash -ec 'bash code/run.sh extract "$1"; bash code/run.sh fit "$1"' worker
bash code/run.sh score
