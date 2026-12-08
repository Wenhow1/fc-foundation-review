set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
base="$R/runs/b7_heads"
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$R/runs/task40:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:${PYTHONPATH:-}"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 19 python -u "$base/code/$1.py" "${@:2}"
