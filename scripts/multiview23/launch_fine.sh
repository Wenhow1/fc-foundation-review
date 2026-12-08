#!/bin/bash
set -eu
entry=/root/autodl-tmp/fc/ops/task23/radius10-b98c841/launch_radius10.sh
if [ "${1:-queue}" = check ]; then exec bash "$entry" fine-check; fi
exec bash "$entry" queue
