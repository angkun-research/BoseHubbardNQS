#!/usr/bin/env bash
# Run a larger adaptive VMC point only after a verified physical miss.
set -euo pipefail

repo=${1:?absolute checkout required}
archive=${2:?absolute archive required}
source_report=${3:?prior capacity report required}
root=${4:?new absolute Lustre output root required}
stage=${5:?choose plan, train, eval, or report}
shift 5

case "$stage" in
    plan)
        python="$archive/torch-cpu-6652940/bin/python"
        outcome=$(PYTHONPATH="$repo/ScalingStudy/1D" "$python" -B -c '
from pathlib import Path
import sys
from capacity_summary import read_points, reconcile_cohorts
from ed_fidelity import require_compute_node

require_compute_node()
issues = []
cohorts = reconcile_cohorts(read_points([Path(sys.argv[1])], None, issues))
if not cohorts:
    print("source_report_unavailable")
else:
    print(cohorts[0]["status"])
' "$source_report")
        if [[ "$outcome" == miss ]]; then
            exec "$python" -B "$repo/ScalingStudy/1D/adaptive_vmc.py" plan --archive "$archive" --output "$root" "$@"
        fi
        (set -o noclobber
         jq -n --arg status "$outcome" --arg report "$source_report" \
             '{status:"skipped", prerequisite_outcome:$status, prerequisite_report:$report}' > "$root.skipped.json")
        cat "$root.skipped.json"
        ;;
    train|eval|report)
        if [[ -s "$root.skipped.json" ]]; then
            cat "$root.skipped.json"
            exit
        fi
        exec bash "$repo/ScalingStudy/1D/adaptive-vmc.sbatch" "$repo" "$root" "$stage" "$@"
        ;;
    *)
        printf 'Unknown stage: %s\n' "$stage" >&2
        exit 2
        ;;
esac
