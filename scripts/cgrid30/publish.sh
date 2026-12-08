#!/bin/bash
# Run on a host holding the project's ordinary Git and AutoDL connections.
set -eu
umask 077
: "${READOUT_HOST:?}" "${READOUT_PORT:?}" "${READOUT_SOCKET:?}" "${READOUT_REPO:?}" "${READOUT_ROOT:?}"
src=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
g=(git)
if [[ -n ${READOUT_PROXY:-} ]]; then g+=(-c "http.proxy=$READOUT_PROXY"); fi
while :; do
    state=$(ssh -o ConnectTimeout=5 -o BatchMode=yes -S "$READOUT_SOCKET" -p "$READOUT_PORT" "$READOUT_HOST" "cat '$READOUT_ROOT/status.json'" 2>/dev/null || true)
    case "$state" in *'"verified"'*) break;; *'"needs attention"'*) echo "$state"; exit 1;; esac
    sleep 30
done
"${g[@]}" clone -q --depth 1 --filter=blob:none --sparse "$READOUT_REPO" "$scratch/repo"
cd "$scratch/repo"
d=docs/meetings/2026-11-29/tuesday
"${g[@]}" sparse-checkout set "$d" scripts/cgrid30
cp "$src/node.py" "$src/node_smoke.py" "$src/aggregate_cgrid.py" "$src/publish.sh" scripts/cgrid30/
for file in cgrid.md cgrid.csv; do
    scp -q -o BatchMode=yes -o ControlPath="$READOUT_SOCKET" -P "$READOUT_PORT" "$READOUT_HOST:$READOUT_ROOT/public/$file" "$d/$file"
done
python3 - "$d" <<'PY'
import csv,sys
from pathlib import Path
d=Path(sys.argv[1])
def rows(file):
    with (d/file).open() as f:return list(csv.DictReader(f))
data=rows('cgrid.csv')
assert len(data)==len({(r['Task'],r['Evaluation'],r['Readout'],r['Head']) for r in data})==108
old={(r['Task'],r['Evaluation'],r['Readout']):r for r in rows('heads.csv') if r['Head']=='LR'}
for r in data:
    if r['Head']=='LR3' and r['Readout']!='mean':
        ref=old[r['Task'],r['Evaluation'],r['Readout']]
        assert all(ref[k]==r[k] for k in ['N','Test AUC ↑','ACC ↑','SEN ↑','SPE ↑','Train AUC','Train − test AUC'])
PY
printf '\n[扩展 LR 正则网格与 PCA 对照](cgrid.md) · [CSV](cgrid.csv)\n' >> "$d/README.md"
printf '\nD1024-2L 的 LR 正则扩展与 PCA 对照已核验 108 行（含 60 行逐脑区 PCA），包括同折三值基线。[结果表](meetings/2026-11-29/tuesday/cgrid.md)\n' >> docs/status.md
git add "$d" docs/status.md scripts/cgrid30
git commit -qm 'Publish matched R4 logistic grid and fold-local and shared node PCA results'
"${g[@]}" pull --rebase origin main
"${g[@]}" push origin HEAD:main
git rev-parse HEAD
