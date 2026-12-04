#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout required}
archive=${2:?pilot archive required}
prefix=${3:?new Lustre report path prefix required}
shift 3
threads=${SLURM_CPUS_PER_TASK:?request CPUs}
case "${SLURM_ARRAY_TASK_ID:?submit with --array=0-2}" in
    0) branch=exact-fidelity ;;
    1) branch=exact-energy ;;
    2) branch=sampled-energy ;;
    *) printf 'Expected array index 0, 1, or 2\n' >&2; exit 2 ;;
esac
python="$archive/torch-cpu-6652940/bin/python"
runtime_lib="$(dirname "$(realpath "$python")")/../lib/libstdc++.so.6"
[[ -r $runtime_lib ]]
export LD_PRELOAD="$runtime_lib${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1
exec "$python" -B "$repo/ScalingStudy/1D/l12_mott_opt_diagnostic.py" --archive "$archive" \
    --branch "$branch" --threads "$threads" --output "$prefix-$branch.json" "$@"
