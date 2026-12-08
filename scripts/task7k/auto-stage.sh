set -eu
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 V2_GPU_BUDGET_MIB=12288 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 9>auto-stage.lock
flock -n 9 || exit 0
wait_capacity() {
 while true; do
   read -r free temp < <(nvidia-smi --query-gpu=memory.free,temperature.gpu --format=csv,noheader,nounits -i 0 | tr -d ,)
   if [[ $free -ge 14336 && $temp -lt 80 && -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then break; fi
   sleep 30
 done
}
until [[ -s released-after-R2.json && ( -s ../task7-j/R1/train-residual-v2/done.json || -s ../task7-j/R1/train-residual-v2/status.json ) ]]; do sleep 30; done
for arm in J4 K1; do
 [[ -s "$arm/train/done.json" || -s "$arm/train/status.json" ]] && continue
 test -s "$arm/smoke/done.json"
 wait_capacity
 if [[ "$arm" == J4 ]]; then bash run.sh cross_train.py train 20
 else bash run.sh proto.py train --stable --cohort design-clean --arm full --seed 11 --batch 16 --decoder tanh --through 20 || test -s K1/train/status.json
 fi
done
