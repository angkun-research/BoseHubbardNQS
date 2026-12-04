#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout required}
archive=${2:?pilot archive required}
case_name=${3:?l16-d4, l32-d4, or l32-d5 required}
output=${4:?new Lustre JSON required}
: "${SLURM_JOB_ID:?submit with sbatch}"
python="$archive/torch-cpu-6652940/bin/python"
runtime_lib="$(dirname "$(realpath "$python")")/../lib/libstdc++.so.6"
[[ -r $runtime_lib ]]
export LD_PRELOAD="$runtime_lib${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1
exec "$python" -B "$repo/ScalingStudy/1D/mott_unit_pair_contribution.py" \
    --archive "$archive" --case "$case_name" --output "$output"
