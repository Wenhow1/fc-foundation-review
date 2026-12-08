#!/bin/bash
# Run on the Mac that already holds the AutoDL SSH connection and Git credentials.
set -eu
umask 077
: "${SEED_REPORT_REMOTE:?Set the authenticated git remote URL}"
: "${SEED_SERVER:?Set the AutoDL SSH destination}"
: "${SEED_PORT:?Set the SSH port}"
: "${SEED_SOCKET:?Set the existing SSH master socket}"
: "${SEED_RESULTS:?Set the AutoDL seed report directory}"
work=$(mktemp -d)
local_git=(git)
if [[ -n "${SEED_GIT_PROXY:-}" ]]; then local_git+=(-c "http.proxy=$SEED_GIT_PROXY"); fi
mkdir "$work/files"
until ssh -o BatchMode=yes -o ConnectTimeout=5 -S "$SEED_SOCKET" -p "$SEED_PORT" "$SEED_SERVER" "test -s '$SEED_RESULTS/tables/seeds.csv' && test -s '$SEED_RESULTS/three-seed-results.json'"; do sleep 60; done
for name in seeds.md seeds.csv all.md all.csv; do
    scp -q -o BatchMode=yes -o ControlPath="$SEED_SOCKET" -P "$SEED_PORT" "$SEED_SERVER:$SEED_RESULTS/tables/$name" "$work/files/"
done
scp -q -o BatchMode=yes -o ControlPath="$SEED_SOCKET" -P "$SEED_PORT" "$SEED_SERVER:$SEED_RESULTS/three-seed-results.json" "$work/files/"
python3 - "$work/files" <<'PY'
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=list(csv.DictReader((root/'seeds.csv').open()))
assert len(rows)==12 and {r['Model / Readout'] for r in rows}=={'E2','D512-2L'}
assert {r['Evaluation'] for r in rows}=={'5-fold','UM_1+YALE'}
assert all('±' in r[m] for r in rows for m in ('AUC ↑','ACC ↑','SEN ↑','SPE ↑'))
assert set(json.loads((root/'three-seed-results.json').read_text()))=={'11','12','13','paired_seed_summary'}
PY
"${local_git[@]}" clone -q --filter=blob:none --no-checkout --depth=1 --branch main "$SEED_REPORT_REMOTE" "$work/repo"
cd "$work/repo"
tables=docs/meetings/2026-11-29/tuesday
"${local_git[@]}" sparse-checkout set "$tables" reports/d1127/verified
"${local_git[@]}" checkout -q main
cp "$work/files/"*.md "$work/files/"*.csv "$tables/"
cp "$work/files/three-seed-results.json" reports/d1127/verified/
printf '\n三种子复核已完成。[逐任务均值与种子间标准差](seeds.md) · [CSV](seeds.csv) · [各个种子的成对差值](../../../../reports/d1127/verified/three-seed-results.json)\n' >> "$tables/README.md"
printf '\nE2 与 D512-2L 的三种子训练和冻结读出已齐。[周二三种子表](meetings/2026-11-29/tuesday/seeds.md)\n' >> docs/status.md
git add "$tables" reports/d1127/verified/three-seed-results.json docs/status.md
git commit -qm 'Publish verified three-seed frozen classification tables'
"${local_git[@]}" pull --rebase origin main
"${local_git[@]}" push origin HEAD:main
git rev-parse HEAD
