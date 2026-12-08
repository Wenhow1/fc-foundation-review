#!/bin/bash
set -eu
export GIT_TERMINAL_PROMPT=0
cd "$(dirname "$0")/../.."
git pull --rebase origin main
/usr/bin/python3 scripts/arch25/publish.py
files=(docs/meetings/2026-11-24/{architecture_screen,sealed_downstream,readout_any_atlas}.md)
if [[ -f docs/meetings/2026-11-24/any_atlas_aggregate.tsv ]]; then files+=(docs/meetings/2026-11-24/any_atlas_aggregate.tsv); fi
git add -- "${files[@]}"
if ! git diff --cached --quiet; then
 git diff --cached --check
 git commit -m "Refresh verified aggregate architecture and sealed evaluation tables"
fi
git push origin HEAD:main
