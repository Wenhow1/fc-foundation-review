#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/fc/runs/task33_downstream
cd "$base"
exec 9>batch.lock
flock -n 9 || exit 0
sha256sum -c code/source.sha256
trap 'echo "{\"state\":\"failed\",\"check\":\"logs/batch.log\"}" > status.json' ERR
echo '{"state":"running","expected_folds":225}' > status.json
for s in 11 12 13; do
 for family in V4 V0 random; do
  for t in asd adhd sz_cobre sz_ucla sz_pooled; do
   echo "${family}_${s} $t"
  done
 done
done | xargs -n2 -P3 bash -ec 'bash code/run.sh extract "$1" "$2" && bash code/run.sh fit "$1" "$2"' worker
bash code/run.sh report
