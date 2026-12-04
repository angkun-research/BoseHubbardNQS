#!/usr/bin/env bash
set -euo pipefail

repo=${1:?absolute checkout required}
archive=${2:?absolute pilot archive required}
campaign=${3:?absolute campaign output directory required}
stage=${4:?campaign stage required}
study="$repo/ScalingStudy/1D"
python="$archive/torch-cpu-6652940/bin/python"
threads=${SLURM_CPUS_PER_TASK:?}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
mkdir -p -- "$campaign"
cd -- "$campaign"

reference="$archive/dmrg-coverage.json"
models=(FCNet Conv1DNet DihedralConv1D)
seeds=(101 202 303)
equivariant=DihedralConv1D
screen8="$campaign/ed-l8-screen/$equivariant-split"
screen10="$campaign/ed-l10-screen/$equivariant-split"

case "$stage" in
    smoke)
        "$python" -B "$study/dihedral_conv_smoke.py"
        "$python" -B "$study/ed_fidelity.py" trial --length 6 --nmax 6 --phase bkt --arch "$equivariant" \
            --width 8 --seed 123 --max-steps 2 --max-flops 1000000000000 --threads "$threads" \
            --output "$campaign/smoke-$SLURM_JOB_ID"
        exit
        ;;
    ed8|ed10)
        operation=${5:?screen stage required}
        length=${stage#ed}
        previous=()
        if [[ $length == 10 ]]; then
            if ! jq -e --arg model "$equivariant" '.l8_screen[$model].l8_all_three_pass' "$screen8/report.json" >/dev/null; then
                printf 'L=10 screen skipped because the L=8 ED gate did not pass.\n'
                exit 0
            fi
            previous=("$screen8/confirmation-0.json")
        fi
        exec bash "$study/ed-screen-split.sbatch" "$repo" "$python" "$equivariant" "$operation" "$length" "${previous[@]}"
        ;;
    report)
        "$python" -B "$study/convolution_campaign.py" report "$campaign" "$reference" --archive "$archive"
        exit
        ;;
esac

task=${SLURM_ARRAY_TASK_ID:?array index required}
case "$stage" in
    tune) model=${models[task / 4]} ;;
    train) model=${models[task / 3]} ;;
    eval) model=${models[task / 6]} ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
case "$model" in
    FCNet)
        gate8="$archive/ed-l8-screen/FCNet-6653047/report.json"
        gate10="$archive/ed-l10-screen/FCNet-split/report.json"
        ;;
    Conv1DNet)
        gate8="$archive/ed-l8-screen/Conv1DNet-6653080/report.json"
        gate10="$archive/ed-l10-screen/Conv1DNet-split/report.json"
        ;;
    DihedralConv1D)
        gate8="$screen8/report.json"
        gate10="$screen10/report.json"
        if [[ ! -s $gate10 ]] || ! jq -e --arg model "$model" '.l10_screen[$model].l10_all_three_pass' "$gate10" >/dev/null; then
            printf '%s did not qualify at both ED sizes.\n' "$model"
            exit 0
        fi
        ;;
esac

base="$campaign/vmc/$model"
phase=${5:-bkt}
case "$phase" in sf|bkt) ;; *) printf 'Unknown phase: %s\n' "$phase" >&2; exit 2 ;; esac
case "$stage" in
    tune)
        rates=(0.015 0.015 0.03 0.03)
        ridges=(0.01 0.03 0.01 0.03)
        setting=$((task % 4))
        width=$("$python" -B "$study/convolution_campaign.py" width "$model")
        lr=${rates[setting]}
        damping=${ridges[setting]}
        seed=707
        steps=128
        fit="$base/tune-$setting/fit"
        ;;
    train)
        selection=$("$python" -B "$study/convolution_campaign.py" select "$base" "$reference")
        read -r width lr damping <<< "$selection"
        seed=${seeds[task % 3]}
        steps=256
        fit="$base/$phase/seed-$seed/fit"
        ;;
    eval)
        seed=${seeds[(task % 6) / 2]}
        eval_seed=$((250000 + 10000 * (task % 2) + seed))
        fit="$base/$phase/seed-$seed/fit"
        # Submit with afterany so a failed fit cannot block other seeds' measurements.
        if [[ ! -s "$fit/result.json" ]]; then
            printf 'Evaluation skipped for %s %s seed %s: no completed training result at %s\n' \
                "$model" "$phase" "$seed" "$fit/result.json"
            exit 0
        fi
        exec "$python" -B "$study/vmc_evaluate.py" --checkpoint "$fit/vmc-000256.pt" \
            --length 16 --phase "$phase" --distances 4 8 --number-blocks 4 8 --seed "$eval_seed" \
            --chains 128 --burn-in 2048 --steps 4096 --retain-every 8 --block-sizes 32 64 128 \
            --threads "$threads" --output "$base/$phase/seed-$seed/eval-$eval_seed"
        ;;
esac

"$python" -B "$study/vmc_train.py" --screen-l8 "$gate8" --screen-l10 "$gate10" \
    --length 16 --phase "$phase" --arch "$model" --width "$width" --optimizer sr --lr "$lr" --sr-lambda "$damping" \
    --seed "$seed" --sampler-seed "$((10000 + seed))" --walkers 256 --burn-in 32 --sample-steps 8 \
    --steps "$steps" --checkpoint-every "$steps" --threads "$threads" --output "$fit"

if [[ $stage == tune ]]; then
    "$python" -B "$study/vmc_evaluate.py" --checkpoint "$fit/vmc-000128.pt" --length 16 --phase bkt \
        --distances 4 8 --seed 250707 --chains 32 --burn-in 1024 --steps 512 --retain-every 8 \
        --block-sizes 16 32 64 --threads "$threads" --output "$base/tune-$setting/eval"
fi
