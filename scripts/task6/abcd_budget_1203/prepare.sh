#!/usr/bin/env bash
# After uploading this folder plus the five registered dev20_*.py readers under readout/.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
here="$PWD"
orig="$(dirname "$here")/task6"
mkdir -p ops
for p in deps-2216 private freeze.json split-design split-2216; do
    if [[ ! -e "$p" ]]; then ln -s "$orig/$p" "$p"; fi
    [[ "$(readlink -f "$p")" == "$(readlink -f "$orig/$p")" ]]
done
if [[ ! -e v2_train.py ]]; then
    test "$(sha256sum "$orig/v2_train.py" | cut -d' ' -f1)" = 0d20849b3f3bc7efd0a7082cb76bbd4f9716caf797fdac030dc5f92228d234a5
    patch -s -o v2_train.new "$orig/v2_train.py" < original-trainer.patch
    mv v2_train.new v2_train.py
fi
test "$(sha256sum v2_train.py | cut -d' ' -f1)" = e63c720f055ecb3289a83a9e37c9aeecaeaf6d9a8152e5e07e58946b5276a2dd
test "$(sha256sum budget_schedule.py | cut -d' ' -f1)" = a9b2f946afff5f61e3bbd8f641f0220f778b8cfe6a8304316a41fd9f0f93923e
for p in v2_model.py v2_release.py formal_bn.py anticollapse.py v2_run.sh v2_device.py; do
    if [[ ! -e "$p" ]]; then cp "$orig/$p" "$p"; fi
    cmp "$p" "$orig/$p"
done
