#!/usr/bin/env bash
set -euo pipefail

archive=${1:?pilot archive required}
repo=${2:?repository required}
arm=${3:?arm required}
mode=${4:?train, eval or report required}
study="$repo/ScalingStudy/1D"
python="$archive/torch-cpu-6652940/bin/python"
threads=${SLURM_CPUS_PER_TASK:?}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
seeds=(101 202 303)
proposal=()

case "$arm" in
    sf-width24)
        length=48 phase=sf width=24 updates=256 every=64 burn=32
        eval_burn=6144 snapshots=4096 stride=8 eval_seed_base=91300
        reference="$archive/dmrg-l48-sf-vmc-reference-6667583.json"
        ;;
    bkt-burn64|bkt-mix10)
        seeds=(303)
        length=32 phase=bkt width=20 updates=512 every=256 burn=32
        eval_burn=8192 snapshots=6144 stride=16 eval_seed_base=93000
        reference="$archive/dmrg-l32-bkt-vmc-reference-6667650.json"
        if [[ $arm == bkt-burn64 ]]; then
            burn=64
        else
            proposal=(--nonlocal-transfer-fraction 0.10)
        fi
        ;;
    *) printf 'Unknown arm: %s\n' "$arm" >&2; exit 2 ;;
esac

base="$PWD/gapless-followup/$arm"
case "$mode" in
    train)
        task=${SLURM_ARRAY_TASK_ID:?}
        array=${SLURM_ARRAY_JOB_ID:?}
        (( task < ${#seeds[@]} ))
        seed=${seeds[task]}
        "$python" -B "$study/vmc_train.py" --length "$length" --phase "$phase" --arch ConvTransformer --width "$width" \
            --screen-l8 "$archive/ed-l8-screen/ConvTransformer-split/report.json" \
            --screen-l10 "$archive/ed-l10-screen/ConvTransformer-split/report.json" \
            --seed "$seed" --sampler-seed "$((10000 + seed))" --optimizer sr --lr .03 --sr-lambda .01 \
            --sr-jacobian-chunk 32 --sr-workspace-mib 4096 --walkers 256 --sample-steps 8 --burn-in "$burn" \
            --steps "$updates" --checkpoint-every "$every" --threads "$threads" --chunk-size 256 --device cpu \
            --output "$base/train-$array/seed-$seed" "${proposal[@]}"
        ;;
    eval)
        task=${SLURM_ARRAY_TASK_ID:?}
        array=${SLURM_ARRAY_JOB_ID:?}
        train=${5:?training array job ID required}
        (( task < 2 * ${#seeds[@]} ))
        seed=${seeds[task / 2]}
        evaluation_seed=$((eval_seed_base + 10000 * (task % 2) + seed))
        fit="$base/train-$train/seed-$seed"
        printf -v checkpoint '%s/vmc-%06d.pt' "$fit" "$updates"
        [[ -s "$fit/result.json" && -s "$checkpoint" ]]
        distances=("$((length / 4))" "$((length / 2))")
        "$python" -B "$study/vmc_evaluate.py" --checkpoint "$checkpoint" --length "$length" --phase "$phase" --nmax 6 \
            --distances "${distances[@]}" --number-blocks "${distances[@]}" --seed "$evaluation_seed" \
            --chains 128 --steps "$snapshots" --retain-every "$stride" --burn-in "$eval_burn" \
            --block-sizes 32 64 128 --threads "$threads" --chunk-size 256 --device cpu \
            --output "$base/eval-$array/seed-$seed/eval-$evaluation_seed"
        ;;
    report)
        train=${5:?training array job ID required}
        evaluation=${6:?evaluation array job ID required}
        "$python" -B "$study/vmc_gapless_report.py" "$base" "$train" "$evaluation" "$reference" "${seeds[@]}"
        ;;
    *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 2 ;;
esac
