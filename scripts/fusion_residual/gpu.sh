#!/bin/bash
set -euo pipefail
umask 077
cd /root/autodl-tmp/fc/runs/fusion_residual
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec ../../envs/fc310/bin/python test_fusion.py cuda .
