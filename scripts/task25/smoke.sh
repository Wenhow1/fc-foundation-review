set -eu
cd /root/autodl-tmp/fc/runs/task9
for tag in D1-row25 Y0-noYale25 Y1-noYaleABCD25; do
  for epoch in 1 2; do CUDA_VISIBLE_DEVICES='' THROUGH="$epoch" bash run.sh task25/arms25.py "$tag" smoke; done
done
