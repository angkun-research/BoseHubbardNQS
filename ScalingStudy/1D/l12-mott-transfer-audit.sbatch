#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout required}
archive=${2:?pilot archive required}
reference=${3:?certified reference directory or reference.json required}
output=${4:?new Lustre report JSON required}
shift 4
: "${SLURM_JOB_ID:?submit with sbatch}"
threads=${SLURM_CPUS_PER_TASK:?request CPUs}
python="$archive/torch-cpu-6652940/bin/python"
runtime_lib="$(dirname "$(realpath "$python")")/../lib/libstdc++.so.6"
[[ -r $runtime_lib ]]
export LD_PRELOAD="$runtime_lib${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1
exec "$python" -B "$repo/ScalingStudy/1D/l12_mott_transfer_audit.py" --archive "$archive" \
    --reference "$reference" --output "$output" --threads "$threads" "$@"
