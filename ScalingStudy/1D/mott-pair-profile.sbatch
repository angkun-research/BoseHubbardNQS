#!/usr/bin/env bash
set -euo pipefail
repo=${1:?checkout path required}
archive=${2:?pilot archive path required}
output=${3:?new Lustre output directory required}
shift 3
: "${SLURM_JOB_ID:?submit this script with sbatch}"
reuse_reference=0
if [[ ${1:-} == --reuse-reference ]]; then
    reuse_reference=1
    shift
fi
lengths=("$@")
if (( ${#lengths[@]} == 0 )); then lengths=(16); fi
output=$(realpath -m -- "$output")
[[ $output == /lustre/* && -d $(dirname -- "$output") ]]
declare -A seen=()
for length in "${lengths[@]}"; do
    [[ $length == 16 || $length == 24 || $length == 32 ]]
    [[ ! ${seen[$length]+exists} ]]
    seen[$length]=1
done
if (( reuse_reference )); then
    [[ -d "$output" ]]
else
    mkdir -- "$output"
    source /etc/profile.d/modules.sh
    module load julia/1.11.3
    depots=${BHNQS_GUIDED_DEPOTS:-/lustre/isaac24/scratch/awu14/CriticalBehavior}
    export JULIA_DEPOT_PATH="$depots/julia-generic:$depots/julia-depot:$HOME/.julia:"
    export JULIA_CPU_TARGET=generic
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$archive/torch-cpu-6652940/bin/python"
python_lib=$(dirname -- "$(readlink -f -- "$python")")/../lib
[[ -r "$python_lib/libstdc++.so.6" ]]
code="$repo/ScalingStudy/1D"
failed=0
for length in "${lengths[@]}"; do
    case "$length" in
        24) ref_dir="$archive/dmrg-refine-6666253" ;;
        *) ref_dir="$archive" ;;
    esac
    reference="$ref_dir/correlations-periodic-L$length-U8-n6-chi256.toml"
    probe="$output/mps-L$length.toml"
    if (( ! reuse_reference )) && ! julia --startup-file=no --project="$repo/CriticalBehavior" --threads=1 \
            --compiled-modules=existing --pkgimages=existing "$code/mott_pair_mps.jl" \
            "$repo" "$reference" "$length" "$probe" >"$output/mps-L$length.log" 2>&1; then
        printf 'L%s DMRG reference failed. See %s\n' "$length" "$output/mps-L$length.log" >&2
        failed=1
        continue
    fi
    if ! LD_PRELOAD="$python_lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" \
            "$python" -B "$code/mott_pair_profile.py" --archive "$archive" --reference "$probe" \
            --length "$length" --output "$output/profile-L$length.json"; then
        printf 'L%s checkpoint comparison failed\n' "$length" >&2
        failed=1
    fi
done
exit "$failed"
