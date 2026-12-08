#!/usr/bin/env bash
# Stage the three signed Python files under the private code/ directory before launch.
set -euo pipefail
umask 077
root=/data2/project-user/neurostorm_2d/fc_foundation/task6/school-v2-readouts
py=/home/project-user/neurostorm_2d/.venv/bin/python
if [[ ! -d "$root" ]]; then mkdir -m 700 "$root"; fi
[[ ! -L "$root" && -O "$root" ]]
chmod 700 "$root"
setfacl -k "$root"
cd "$root/code"
sha256sum -c <<'DIGESTS'
9b619b086c5e9d5efeb6438e5c7c1f372db189fa07e84c92fa268ddc4999798d  school_e20_readouts.py
df54e5e3653240a8d6ef0ddb8a4894c8bcabd807e71e00f06df1f0d7e7ca8539  dev20_features.py
dcd62e19bc12198e58f695e261a67e74350ce682cd3dd176b747c6778e52460a  dev20_h1.py
DIGESTS
for arm in profile-mask-30 pretrain-1L; do
    mkdir -p "$root/$arm/ops"
    nohup nice -n 19 ionice -c3 "$py" -Bu "$root/code/school_e20_readouts.py" lane "$arm" >>"$root/$arm/ops/lane.log" 2>&1 </dev/null &
done
