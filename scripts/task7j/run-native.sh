set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -d /root/autodl-tmp/fc/ops ]]; then
 source /root/autodl-tmp/fc/ops/paths.sh
 b=$R/runs/arch25
 source <(sed -n '/^export FC_SCALE_RUN=/,/^cd /p' "$R/runs/task7-stable/v2_run.sh")
 py=python
else
 py=/home/project-user/neurostorm_2d/.venv/bin/python
fi
exec nice -n 15 "$py" -Bu "$here/native.py" "$1"
