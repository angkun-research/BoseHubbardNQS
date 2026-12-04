#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout required}
archive=${2:?pilot archive required}
prefix=${3:?new Lustre output directory prefix required}
device=${4:?use cpu or cuda}
shift 4
threads=${SLURM_CPUS_PER_TASK:?request CPUs}
case "${SLURM_ARRAY_TASK_ID:?submit with --array=0-1}" in
    0) width=12 ;;
    1) width=34 ;;
    *) printf 'Expected task 0 or 1\n' >&2; exit 2 ;;
esac
case "$device" in
    cpu) env_dir=torch-cpu-6652940 ;;
    cuda) env_dir=torch-cu124-6658551 ;;
    *) printf 'Expected cpu or cuda\n' >&2; exit 2 ;;
esac
python="$archive/$env_dir/bin/python"
runtime_lib="$(dirname "$(realpath "$python")")/../lib/libstdc++.so.6"
[[ -r $runtime_lib ]]
export LD_PRELOAD="$runtime_lib${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1
exec "$python" -B "$repo/ScalingStudy/1D/l12_mott_width_fidelity.py" --archive "$archive" \
    --width "$width" --device "$device" --threads "$threads" --output "$prefix-w$width" "$@"
