#!/usr/bin/env bash
set -euo pipefail
umask 077
job=/root/autodl-tmp/fc/runs/task6-design-gated-head-1203
runtime=/root/autodl-tmp/fc/envs/fc310/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$job/code"
exec 9>"$job/lane.lock"
flock -n 9 || exit 0
sha256sum -c release.sha256
for phase in smoke1 smoke2 train; do
    for task in ucla adhd asd; do
        printf '%s %s %s\n' "$(date -Iseconds)" "$phase" "$task" > "$job/phase.next"
        mv "$job/phase.next" "$job/phase"
        "$runtime" -Bu gated_region_head.py "$task" "$phase"
    done
done
printf '%s complete\n' "$(date -Iseconds)" > "$job/phase.next"
mv "$job/phase.next" "$job/phase"
