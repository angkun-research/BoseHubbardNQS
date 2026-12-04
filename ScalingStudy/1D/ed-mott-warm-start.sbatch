#!/usr/bin/env bash
set -euo pipefail

mode=${1:?specify smoke, production, or a lower-rate diagnostic}
repo=${2:?absolute checkout path required}
archive=${3:?absolute pilot archive path required}
work=${4:?absolute Lustre output root required}
python=${5:-"$archive/torch-cpu-6652940/bin/python"}
for path in "$repo" "$archive" "$work" "$python"; do
    if [[ $path != /* ]]; then
        printf 'Expected an absolute path, got %s\n' "$path" >&2
        exit 2
    fi
done

job=${SLURM_JOB_ID:?run this launcher with sbatch}
threads=${SLURM_CPUS_PER_TASK:?request CPUs with --cpus-per-task}
export PYTHONNOUSERSITE=1
study="$repo/ScalingStudy/1D"
seeds=(101 202 303)
lr=0.003

case "$mode" in
    smoke)
        if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
            printf 'Submit the smoke as a single job without --array\n' >&2
            exit 2
        fi
        seed=${seeds[0]}
        steps=1
        score_every=1
        ;;
    lr-3e-4|lr-1e-4)
        seed=${seeds[0]}
        lr=${mode#lr-}
        steps=8
        score_every=1
        ;;
    production)
        task=${SLURM_ARRAY_TASK_ID:?submit production with --array=0-2}
        if [[ ! $task =~ ^[0-2]$ ]]; then
            printf 'Expected a production array index from 0 to 2, got %s\n' "$task" >&2
            exit 2
        fi
        job=${SLURM_ARRAY_JOB_ID:?production requires a Slurm array}
        seed=${seeds[task]}
        steps=256
        score_every=32
        ;;
    *)
        printf 'Unknown experiment mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac

checkpoint="$archive/ed-l10-screen/ConvTransformer-split/confirmation/ConvTransformer/seed-$seed/mott/best.pt"
sampler_seed=$((11000 + seed))
base="$work/$mode-$job/ConvTransformer/seed-$seed"
"$python" -B "$study/ed_vmc_bridge.py" train --length 10 --phase mott --arch ConvTransformer --width 40 \
    --init-checkpoint "$checkpoint" --seed "$seed" --sampler-seed "$sampler_seed" --lr "$lr" --steps "$steps" \
    --walkers 64 --burn-in 32 --sample-steps 8 --score-every "$score_every" \
    --threads "$threads" --chunk-size 256 --device cpu --exact-energy --output "$base/batch-512"

if [[ $mode == production ]]; then
    "$python" -B "$study/vmc_evaluate.py" --checkpoint "$base/batch-512/vmc-000256.pt" \
        --length 10 --phase mott --nmax 6 --seed "$((sampler_seed + 500000))" --distances 2 3 5 \
        --chains 16 --burn-in 256 --steps 256 --block-sizes 8 16 32 --threads "$threads" \
        --chunk-size 256 --device cpu --output "$base/frozen-eval-512"
fi
