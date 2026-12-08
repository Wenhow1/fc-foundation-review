set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
source /root/autodl-tmp/fc/ops/paths.sh
b=$R/runs/arch25
source <(sed -n '/^export FC_SCALE_RUN=/,/^cd /p' "$here/../task7-stable/v2_run.sh")
export PYTHONPATH="$here/../task7-stable:$PYTHONPATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for variant in R1 R2; do
 export J_VARIANT=$variant
 for epoch in 1 2; do
  nice -n 15 python -Bu "$here/residual.py" smoke --decoder linear --stable --arm full --batch 16 --seed 11 --cohort design-clean --through "$epoch"
 done
 python - "$here/$variant/smoke-residual-v2" <<'PY2'
import sys,json,torch
from pathlib import Path
d=Path(sys.argv[1])
for name,epoch in [('last.pt',2),('epoch_001.pt',1),('epoch_002.pt',2),('best.pt',None)]:
 v=torch.load(d/name,map_location='cpu',weights_only=False);assert epoch is None or v['epoch']==epoch
assert len(json.loads((d/'metrics.json').read_text()))==2
(d/'resume_verified.json').write_text(json.dumps({'last_epoch':2,'steps':v['history'][-1]['updates'] if name!='best.pt' else json.loads((d/'metrics.json').read_text())[-1]['updates']}))
PY2
done
