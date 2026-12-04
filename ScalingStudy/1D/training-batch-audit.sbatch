#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout path required}
archive=${2:?pilot archive path required}
case_name=${3:?use l16-mott, l48-bkt or l64-sf}
output=${4:?new Lustre output JSON required}
shift 4
threads=${SLURM_CPUS_PER_TASK:?request CPUs}
python="$archive/torch-cpu-6652940/bin/python"
python_lib=$(dirname -- "$(readlink -f -- "$python")")/../lib
[[ -r "$python_lib/libstdc++.so.6" ]]
export LD_PRELOAD="$python_lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$python" -B "$repo/ScalingStudy/1D/training_batch_audit.py" \
    --archive "$archive" --case "$case_name" --output "$output" --threads "$threads" "$@"
