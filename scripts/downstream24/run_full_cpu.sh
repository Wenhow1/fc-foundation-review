#!/usr/bin/env bash
# Run the 12 CPU jobs and verify the 25 cohort-by-model summaries in a fresh directory.
set -eu
umask 077
output=${1:?Specify a new server-side output directory}
mkdir -m 700 "$output"
repo=$(cd "$(dirname "$0")/../.." && pwd)
export FC_DATA_ROOT="${FC_DATA_ROOT:-/data2/project-user/neurostorm_2d/fc_foundation}"
export PYTHONPATH="$repo/src:$repo/scripts:$FC_DATA_ROOT/project_20261111/vendor:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin="${FC_PYTHON:-$HOME/neurostorm_2d/.venv/bin/python}"
for model in raw 11 12 13; do
    pids=()
    for group in asd adhd sz_pooled; do
        nice -n 15 "$python_bin" -u "$repo/scripts/downstream24/full_cpu.py" \
            "$group" "$model" "$output/${group}_${model}" > "$output/${group}_${model}.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ "$failed" == 1 ]]; then
        echo "A CPU worker failed. See the group logs in $output." >&2
        exit 1
    fi
done
nice -n 15 "$python_bin" "$repo/scripts/downstream24/full_cpu_report.py" "$output" "$output/aggregate"
