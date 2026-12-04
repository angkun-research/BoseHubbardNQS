#!/usr/bin/env bash
set -euo pipefail

repo=${1:?absolute checkout required}
root=${2:?absolute planned Lustre output root required}
stage=${3:?choose train, eval, fit-eval, or report}
shift 3
if [[ $repo != /* || $root != /* ]]; then
    printf 'Pass absolute checkout and output paths\n' >&2
    exit 2
fi
case "$stage" in
    train|eval|fit-eval|report) ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac

python=$(jq -er .python "$root/manifest.json")
export PYTHONNOUSERSITE=1
exec "$python" -B "$repo/ScalingStudy/1D/adaptive_vmc.py" "$stage" "$root" "$@"
