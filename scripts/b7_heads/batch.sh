#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/fc/runs/b7_heads
exec 9>batch.lock
flock -n 9 || exit 0
echo '{"state":"running"}' > status.json
bash code/env.sh run prepare >logs/prepare.log 2>&1 & prep=$!
bash code/env.sh run svm >logs/svm.log 2>&1 & svm=$!
bash code/env.sh run mlp >logs/mlp.log 2>&1 & mlp=$!
ok=1
for pid in "$prep" "$svm" "$mlp"; do wait "$pid" || ok=0; done
if [[ "$ok" == 1 ]] && bash code/env.sh report_b7 >logs/report.log 2>&1; then exit 0; fi
echo '{"state":"incomplete","detail":"consult prepare.json, svm.json, mlp.json and logs"}' > status.json
exit 1
