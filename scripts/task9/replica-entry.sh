set -eu
umask 077
jdir=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$jdir/../task7-stable" && pwd)
if [[ -d /root/autodl-tmp/fc/ops ]]; then
 source /root/autodl-tmp/fc/ops/paths.sh
 py=python
else
 R=/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132
 export FC_V2_RUNTIME="$R" FC_RUNTIME_ROOT="$R" FC_DATA_ROOT="${R%/*}" FC_MV_MATRICES="$R/ops/task23/radius10-b98c841/matrices"
 export PYTHONPATH="$R/runs/arch25/ext:$R/ops/task31:$R/ops/task32:$R/ops/task23/radius10-b98c841:$R/repo/scripts:$R/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
 py=/home/project-user/neurostorm_2d/.venv/bin/python
fi
b="$R/runs/arch25"
source <(sed -n '/^export FC_SCALE_RUN=/,/^cd /p' "$here/v2_run.sh")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$here:$PYTHONPATH"
if [[ "$J_VARIANT" == D0 ]]; then entry=depth.py;decoder=tanh;else entry=replica.py;decoder=linear;fi
exec nice -n 12 "$py" -Bu "$jdir/$entry" "$1" --stable --cohort design-clean --arm full --seed "$TASK9_SEED" --batch 16 --decoder "$decoder" --through "${2:-20}"
