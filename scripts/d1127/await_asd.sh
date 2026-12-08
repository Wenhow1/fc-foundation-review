#!/bin/bash
set -eu
cd /root/autodl-tmp/fc/runs/arch25
arm=$1
py=/root/autodl-tmp/fc/envs/fc310/bin/python
until "$py" -c "import json,pathlib; p=pathlib.Path('slots45/output/partial-index.json'); assert 'ABIDE-I/AAL116' in json.loads(p.read_text())" 2>/dev/null; do sleep 120; done
# The signed atlas file is required even if an older matrix index exists.
echo '40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2  slots45/d45ref/aal.nii.gz' | sha256sum -c -
exec bash d1127/readout45.sh "$arm" asd
