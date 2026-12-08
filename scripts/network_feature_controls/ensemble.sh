#!/bin/bash
set -eu
cd /root/autodl-tmp/fc/runs/network_feature_controls
export CUDA_VISIBLE_DEVICES=""
for t in asd adhd sz_cobre sz_ucla sz_pooled; do bash code/run.sh ensemble "$t"; done
bash code/run.sh summarize ensemble
