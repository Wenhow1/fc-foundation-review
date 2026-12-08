#!/usr/bin/env bash
# Call on the school host, after installing a verified image export in tools/.
set -euo pipefail
umask 077
task=/data2/project-user/neurostorm_2d/fc_foundation/task28_expansion
site=/data2/project-user/neurostorm_2d/fc_foundation/hcp_wm_behavior_20261114/null_cpu/site
cd "$task"
test -f tools/oci.ready
# Bubblewrap mounts only this participant's files below the otherwise empty inputs.
mkdir -p tools/cpac-bundle/rootfs/{inputs,outputs,dev,proc,sys/devices/system/cpu}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$site"
exec nice -n 15 ionice -c 3 taskset -c 0-23 python3 -u code/queue28.py --parallel
