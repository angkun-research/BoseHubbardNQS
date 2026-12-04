#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout required}
archive=${2:?pilot archive required}
work=${3:?new Lustre study directory required}
stage=${4:?choose prep, train, eval, or report}
: "${SLURM_JOB_ID:?submit with sbatch}"
python="$archive/torch-cpu-6652940/bin/python"
runtime_lib="$(dirname "$(realpath "$python")")/../lib/libstdc++.so.6"
[[ -r $runtime_lib ]]
export LD_PRELOAD="$runtime_lib${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONNOUSERSITE=1
source_code="$work/source/ScalingStudy/1D"
helper="$source_code/dilation5_control.py"
run="$work/run"
case "$stage" in
    prep)
        "$python" -B "$repo/ScalingStudy/1D/dilation5_control.py" prepare "$work" --repo "$repo" --archive "$archive"
        exec "$python" -B "$helper" preflight "$work"
        ;;
    train)
        "$python" -B "$helper" check "$work"
        exec bash "$source_code/adaptive-vmc.sbatch" "$work/source" "$run" train --index 0
        ;;
    eval)
        "$python" -B "$helper" check "$work"
        exec bash "$source_code/adaptive-vmc.sbatch" "$work/source" "$run" eval
        ;;
    report)
        exec "$python" -B "$helper" report "$work"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
