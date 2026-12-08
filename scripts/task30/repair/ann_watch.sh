#!/usr/bin/env bash
set -u
umask 077
d=/root/autodl-tmp/fc/runs/task30/repair
cd "$d"
exec 9>ann.lock
flock -n 9 || exit 0
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg GLOG_minloglevel=2
while [[ ! -f diagnosis/cc200_preparation.json ]]; do sleep 15; done
while [[ ! -x caffe_cpu/bin/python || ! -e caffe_cpu/conda-meta/history ]]; do
  if ! pgrep -f '^/root/miniconda3/bin/python /root/miniconda3/bin/conda create .*caffe_cpu' >/dev/null; then
    echo '{"state":"native_environment_failed","details":"see caffe37.log; default CPU Caffe environment could not be installed"}' > diagnosis/ann_failed.tmp
    mv diagnosis/ann_failed.tmp diagnosis/ann_failed.json
    exit 1
  fi
  sleep 15
done
if [[ -d "$d/native_lib43/lib" ]]; then
    export LD_LIBRARY_PATH="$d/native_lib43/lib:$d/caffe_cpu/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ -f diagnosis/ann_failed.json ]]; then
    mv diagnosis/ann_failed.json "diagnosis/ann_failed_previous_$(date +%s).json"
fi
script=../repo/scripts/task30/repair/ann_native.py
export GLOG_minloglevel=2
if nice -n 15 caffe_cpu/bin/python -u "$script" --smoke && nice -n 15 caffe_cpu/bin/python -u "$script"; then
  if grep -q '"diverged"' diagnosis/ann_author.json; then
    if ! nice -n 15 caffe_cpu/bin/python -u "$script" --lower-lr; then
      echo '{"state":"sensitivity_run_failed","details":"see ann.log"}' > diagnosis/ann_lower_failed.json
    fi
  fi
  exit 0
fi
echo '{"state":"native_execution_failed","details":"see ann.log and last saved curve"}' > diagnosis/ann_failed.tmp
mv diagnosis/ann_failed.tmp diagnosis/ann_failed.json
exit 1
