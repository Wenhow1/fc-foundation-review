set -eu
source /root/autodl-tmp/fc/ops/paths.sh
repo="$R/runs/task30/repo"; base="$R/runs/nov24"; export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$R/runs/task40:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 19 python -u "$base/code/$1.py" "${@:2}"
