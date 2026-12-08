#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"; d="$b/task5"; repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FC_SCHAEFER116=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$b/cgrid30:$b/d1127:$b/code:$R/runs/nov24_grid/code:$R/runs/any_atlas/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$R/runs/task37/code:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:${PYTHONPATH:-}"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
while [[ ! -f "$d/a0/passed.json" || ! -f "$d/228/index.json" ]]; do sleep 10; done
for task in sz_cobre sz_ucla sz_pooled adhd asd; do nice -n 15 python -u "$d/region_heads.py" "$task"; done
