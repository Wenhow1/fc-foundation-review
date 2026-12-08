#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
code="$R/runs/task6-dev20-week/code"
exec 9>"$code/queue.lock"
flock -n 9
for variant in matched-noSim matched-full abcd-full noNodeMask sameAtlas; do
    export FC_DEV20_VARIANT="$variant"
    case "$variant" in
        abcd-full) dir="$R/runs/task6/train/design-region-v1/design-abcd/full-b16-w0.1" ;;
        matched-*) dir="$R/runs/task6-repair1202/train/${variant#matched-}-half-tanh" ;;
        *) dir="$R/runs/task6/train/design-region-v1/design-clean/$variant-b16-w0.1" ;;
    esac
    while [[ ! -f "$dir/done.json" ]]; do sleep 30; done
    export FC_DEV20_CHECKPOINT_SHA
    FC_DEV20_CHECKPOINT_SHA=$(sha256sum "$dir/epoch_020.pt" | cut -d' ' -f1)
    job="$R/runs/task6-dev20-$variant"
    if [[ "$variant" == matched-noSim ]]; then job="$job-r1"; fi
    mkdir -p "$job/ops"
    if [[ -f "$job/ops/status.json" ]] && python -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["state"]!="complete")' "$job/ops/status.json"; then continue; fi
    nice -n 19 python -Bu "$code/dev20_cpu.py" --job "$job" >>"$job/ops/dispatcher.log" 2>&1 || echo "$variant failed, see $job/ops/status.json" >&2
done
