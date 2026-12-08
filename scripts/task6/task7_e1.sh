#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
cd "$R/runs/task7-stable"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$R/runs/task6-dev20-full/code:$PYTHONPATH"
for source in full base1e-4-2L; do
    case "$source" in
      full) weights="$R/runs/task6/train/design-region-v1/design-clean/full-b16-w0.1/epoch_020.pt";;
      *) weights="$R/runs/task6-depth-lr1203/train/design-region-v1/design-clean/full-b16-w0.1/epoch_020.pt";;
    esac
    export E1_CHECKPOINT_SHA=$(sha256sum "$weights" | cut -d' ' -f1)
    for task in ucla adhd asd; do
        nice -n 15 python -Bu dev20_fullwidth.py "$task" "$R/runs/task6-dev20-$source"
    done
done
