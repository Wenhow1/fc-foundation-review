#!/bin/bash
# Run inside the dedicated experiment directory. published.json is delivered by
# the GitHub observer only after verifying a main-branch selection artifact.
set -euo pipefail
umask 077
v=../gps_baseline_v1_gpu_20261117
export PYTHONPATH="scripts:$v/deps:$v/scripts:../coordinate_b_20261117/scripts:../glasser_matched_epoch10_20261112/src:../project_20261111/vendor:../abide_raw_glasser_power_436_20261112:../abide_fusion_people5_20261111/stage_probe_436:../abide_fusion_people5_20261111:../line_a_20261116"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p="$HOME/neurostorm_2d/.venv/bin/python"
nice -n 12 "$p" -u scripts/gps_capacity_queue.py
"$p" scripts/gps_capacity_report.py
