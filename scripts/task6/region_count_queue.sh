#!/usr/bin/env bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd "$R/runs/task6-region-count1203"
exec 9>ops/queue.lock
flock -n 9
trap 'echo "{\"stage\":\"failed\",\"line\":${LINENO},\"time\":$(date +%s)}" >ops/queue.tmp; mv ops/queue.tmp ops/queue.json' ERR
for stage in extraction readout; do
    echo "{\"stage\":\"$stage\",\"time\":$(date +%s)}" >ops/queue.tmp
    mv ops/queue.tmp ops/queue.json
    if test "$stage" = extraction; then
        python -Bu region_count_extract.py formal >>ops/extraction.log 2>&1
    else
        python -Bu region_count_readout.py >>ops/readout.log 2>&1
    fi
done
echo "{\"stage\":\"complete\",\"time\":$(date +%s)}" >ops/queue.tmp
mv ops/queue.tmp ops/queue.json
