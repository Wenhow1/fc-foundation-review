#!/bin/bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export FC_DATA_ROOT="$(dirname "$PWD")"
export PYTHONPATH="$PWD/ops:$PWD/src:$PWD/scripts:$PWD/scripts/downstream24:$FC_DATA_ROOT/project_20261111/vendor"
py=/home/project-user/neurostorm_2d/.venv/bin/python
# Resolve torch/transformers from the pre-existing lab environment, then add the verified task-25 scientific stack.
exec "$py" -u -c 'import sys,os,runpy; sys.path.append(os.environ["FC_DATA_ROOT"]+"/task25_knowledge/env/lib/python3.10/site-packages"); p=sys.argv.pop(1); sys.argv[0]=p;runpy.run_path(p,run_name="__main__")' "ops/$1.py" "${@:2}"
