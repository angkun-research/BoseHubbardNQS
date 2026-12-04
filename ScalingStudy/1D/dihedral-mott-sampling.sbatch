#!/usr/bin/env bash
set -euo pipefail

repo=${1:?absolute checkout required}
archive=${2:?absolute pilot archive required}
root=${3:?absolute output root required}
initial_burn_in=${4:-0}
mode=${5:-screen}
threads=${SLURM_CPUS_PER_TASK:?}
task=${SLURM_ARRAY_TASK_ID:?}
array=${SLURM_ARRAY_JOB_ID:?}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"

python="$archive/torch-cpu-6652940/bin/python"
seed=101
sampler_seed=11101
case "$mode" in
    screen) ;;
    confirm)
        seeds=(101 202 303)
        (( task < ${#seeds[@]} && initial_burn_in > 0 ))
        seed=${seeds[task]}
        sampler_seed=$((21000 + seed))
        task=0
        ;;
    *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac
trial="$archive/convolution-20261202/ed-l10-screen/DihedralConv1D-split/confirmation/DihedralConv1D/seed-$seed/mott"
checkpoint="$trial/best.pt"
width=$(jq -er '.config.width' "$trial/result.json")
walkers=(64 256 1024)
flags=(--init-checkpoint "$checkpoint")
lr=.0001
case "$task" in
    0)
        if (( initial_burn_in == 0 )); then flags+=(--exact-energy); fi
        label=warm-512
        ;;
    1) label=warm-2048 ;;
    2) label=warm-8192 ;;
    3) flags=(--exact-energy); lr=.003; label=random-512 ;;
    *) printf 'Unknown task: %s\n' "$task" >&2; exit 2 ;;
esac
if (( initial_burn_in > 0 )); then
    [[ $label == warm-* ]]
    flags+=(--initial-burn-in "$initial_burn_in")
fi
output="$root/mott-dihedral-$array/$label"
if [[ $mode == confirm ]]; then output="$output/seed-$seed"; fi

exec "$python" -B "$repo/ScalingStudy/1D/ed_vmc_bridge.py" train --arch DihedralConv1D \
    --length 10 --phase mott --width "$width" --seed "$seed" --sampler-seed "$sampler_seed" --lr "$lr" \
    --steps 64 --score-every 8 --walkers "${walkers[task % 3]}" --burn-in 32 --sample-steps 8 \
    --threads "$threads" --output "$output" "${flags[@]}"
