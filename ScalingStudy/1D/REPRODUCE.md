# Reproduce the 1D scaling runs

See the [study overview](README.md) for model conventions, current results, and
the acceptance criteria. The [run ledger](pilot-run.md) identifies the settings
and inputs for each archived campaign.

## Entrypoints

The launchers target ISAAC-NG. Use Slurm compute nodes with explicit
account, partition, QoS, time, and resource requests. Set absolute paths
for the checkout, a writable Lustre work directory, and a validated
Python environment with PyTorch, NumPy, SciPy, and Matplotlib. For DMRG,
prepare the pinned Julia project and the ITensor depots expected by
the [DMRG launcher](dmrg.sbatch).

| Stage | Entrypoint and inputs |
| --- | --- |
| DMRG observations | [`dmrg.sbatch`](dmrg.sbatch) reads one-based rows from a [cap manifest](dmrg-pilot.tsv). Run it from a Lustre directory. Set `BHNQS_DMRG_SEED` or `BHNQS_DMRG_MAX_SWEEPS` for same-cap stability checks. |
| ED fidelity | [`ed_fidelity.py`](ed_fidelity.py) generates tuning and confirmation manifests and summarizes their results. The [CPU screen launcher](ed-screen.sbatch) runs both stages at $L=8$ for the requested architecture. |
| ED-to-VMC bridge | [`ed_vmc_bridge.py`](ed_vmc_bridge.py) runs sampled and exact-energy fits from matched initializations. |
| VMC fit | [`vmc_train.py`](vmc_train.py) requires the corresponding completed $L=8$ and $L=10$ qualification reports. Set `--device cuda` only in a GPU allocation. |
| Frozen evaluation | [`vmc_evaluate.py`](vmc_evaluate.py) reads a saved weight checkpoint and writes chain-aligned series. `--steps` counts retained snapshots per chain, and `--retain-every` sets the proposal stride. |
| Capacity sweeps | [Adaptive planner](adaptive_vmc.py) and [Slurm launcher](adaptive-vmc.sbatch) run training, frozen evaluation, and report stages. [Capacity summary](capacity_summary.py) aggregates verified reports. |
| Reference and target reports | [`dmrg_report.py`](dmrg_report.py) loads local measurements and the optional DMRG archive. [`vmc_targets.py`](vmc_targets.py) supplies the shared threshold check and the report CLI for the original FCNet pilot. |

The ED screen and retest use `ed_fidelity.py` and the
[retest launcher](ed-retest.sbatch). For MPS reporting, use the reference
reader and [MPS plotting tool](plot_dmrg.py). The
[run ledger](pilot-run.md) records historical diagnostics and launch settings.

For the production VMC runs, SR preconditions the sampled energy
gradient and the learning rate scales its direct parameter update.
Adam is used for the supervised ED screen. A VMC update uses samples
from multiple walkers, which are parallel Markov chains. A retained
step per walker contributes a configuration to the sample budget.

For a DMRG smoke run, set `study_account` to an eligible account,
`study_dir` to an existing Lustre work directory, and `study_depots`
to the parent of the Julia depots. Submit the first manifest row from
the checkout root.

```bash
repo=$(pwd -P)
sbatch --account="$study_account" --partition=short --qos=short --time=00:30:00 \
  --cpus-per-task=1 --mem=4G --chdir="$study_dir" --array=1 \
  "$repo/ScalingStudy/1D/dmrg.sbatch" "$repo" \
  "$repo/ScalingStudy/1D/dmrg-pilot.tsv" "$study_depots"
```

Check the returned job ID with `squeue -j JOB_ID` and use
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed` and the log to
verify completion.

## Parameter sweeps

The capacity sweep caps FCNet, Conv1DNet, DihedralConv1D, and the later
TranslationConv1D control at 1,000,000 trainable parameters each. The
[run ledger](pilot-run.md#capacity-sweep-with-a-one-million-parameter-ceiling)
records job IDs, recipes, and the measured brackets.

Run [the planner](adaptive_vmc.py) on a Slurm compute node. Set `repo` to
the absolute checkout, `archive` to the Lustre run archive, and `point` to a
new absolute Lustre output path. The example selects a plain Conv1D width
near 2,500 parameters and validates the ED qualification and DMRG reference.

```bash
python -B "$repo/ScalingStudy/1D/adaptive_vmc.py" plan \
  --archive "$archive" --output "$point" --model Conv1DNet \
  --length 24 --phase sf --band 2500 --optimizer sr --lr 0.03 \
  --sr-lambda 0.01 --steps 512 --burn-in 48 --eval-burn-in 8192 \
  --retain-every 16 --threads 3
```

For the translation-only control use `--model TranslationConv1D` and pass
its own `--screen-l8`, `--screen-l10`, and matched `--reference` files.
`--band 1000000` selects width 406 with 999,167 parameters at `Nmax=6`.
The ceiling runs used direct SR with 512 walkers and eight draws per walker
per update. The float64 SR Jacobian requires about 31 GiB at that width.
For the one-seed comparison use `--diagnostic --diagnostic-seed 707`, train
index 0, and frozen evaluation indices 0 and 1.

For the standalone Gutzwiller–Jastrow control, use `--model GutzwillerJastrow`.
The archived standalone tests used `--diagnostic --allow-unqualified` to
evaluate the fixed parameterization with its ED gate status recorded.

Pass the absolute checkout, point directory, and stage to the
[Slurm launcher](adaptive-vmc.sbatch). Use index 0 for a one-seed
`fit-eval` plan or indices 0–2 for the three-seed plan. With separate
allocations, use `train` at those same indices and `eval` at indices
0–1 or 0–5, respectively, after training. Use `--device cuda --eval-device cpu`
to train on a GPU and evaluate on CPUs. Run `report` after evaluation.
Reports retain numerical failures, independent frozen evaluations,
and per-observable scores.
[The capacity summary](capacity_summary.py) turns verified reports
into a PDF and JSON with cold-start brackets at each update budget.

For a weight-only continuation, pass `--continue-from` with the original
three-seed run directory, plus fresh `--continuation-sampler-seed-base`
and `--continuation-eval-seed-base` values. Feed the resulting reports
to `capacity_summary.py` with one `--continuation-report` per report.
The summary groups results by their two-stage recipes. For capped
SPRING runs, set `--optimizer spring` with `--sr-lambda`,
`--spring-momentum`, and `--spring-step-cap`. Their capacity results
are reported alongside the standard runs with the optimizer identified.

## TranslationConv1D cluster restart

**Planned as of December 17, 2026.** No jobs have been submitted for this fresh campaign.

Start in a new Lustre directory with a clean checkout. Regenerate the inputs
on ISAAC-NG and initialize all three fits from scratch. The December 13
and [workstation runs](pilot-run.md#december-17-workstation-closeout-and-isaac-ng-restart)
are historical comparisons. No checkpoint or data transfer is needed.

Set `repo`, `work` and `python` to absolute paths for the checkout, new
Lustre directory and cluster Python executable. Use `study="$repo/ScalingStudy/1D"`.
Run the following independent preparations in parallel.

- **ED.** Run `ed-screen-split.sbatch` in `$work` with arguments
  `"$repo" "$python" TranslationConv1D STAGE LENGTH`. For each size, run
  `tuning` and then `confirmation` as separate arrays 0–8, followed by a
  single `report` job. Complete L8 first. Append
  `"$work/ed-l8-screen/TranslationConv1D-split/confirmation-0.json"`
  to the L10 tuning arguments. Verify both reports pass.
- **DMRG.** Create a four-column manifest (length, physical U/t, cutoff,
  bond cap) with the six rows below. Submit `dmrg.sbatch` as array 1–6
  from `$work` with `BHNQS_DMRG_MAX_SWEEPS=42` exported. Use the existing
  periodic solver with truncation cutoff 1e-12. After all six jobs finish,
  run `"$python" "$study/dmrg_report.py" "$work" --output "$work/reference.json"`.
  Verify sweep convergence, reference cap 1,024 and accepted energy and
  correlation margins for each point before training.

```text
48 2     6 384
48 2     6 1024
64 2     6 512
64 2     6 1024
64 3.275 6 512
64 3.275 6 1024
```

### Fresh training plans

On a compute node, set `train_device` to `cpu` or `cuda` and `threads` to
the CPU count per task available in both the training and evaluation
allocations. For CUDA training, request a GPU with room for the 31 GiB
Jacobian, solver and activations. Use a Python environment that works
on both node types. The following plans retain the width-406 ceiling
and the local SR schedule for three independent cold starts.

```bash
set -eu
study="$repo/ScalingStudy/1D"
for row in "sf 48 32768" "sf 64 4096" "bkt 64 4096"; do
  read -r phase length steps <<< "$row"
  "$python" -B "$study/adaptive_vmc.py" plan \
    --archive "$work" --python "$python" --output "$work/$phase-$length" \
    --model TranslationConv1D --length "$length" --phase "$phase" \
    --screen-l8 "$work/ed-l8-screen/TranslationConv1D-split/report.json" \
    --screen-l10 "$work/ed-l10-screen/TranslationConv1D-split/report.json" \
    --reference "$work/reference.json" --band 1000000 --diagnostic --diagnostic-seed 707 \
    --optimizer sr --steps 1024 --walkers 512 --sample-steps 8 --burn-in 48 \
    --lr 0.01 --sr-lambda 0.1 --sr-lambda-final 0.001 --sr-lambda-decay-after 256 \
    --sr-workspace-mib 40960 --checkpoint-every 32 --threads "$threads" \
    --device "$train_device" --eval-device cpu --eval-chains 128 \
    --eval-steps "$steps" --eval-burn-in 8192 --retain-every 16
done
```

Submit the three points independently with `adaptive-vmc.sbatch`.
For each point, run `train --index 0`, then two CPU `eval` jobs with
indices 0 and 1, then `report`. Use Slurm `afterok` dependencies within
each point. Check both frozen results against the same final checkpoint
and the new reference. Retain the manifests, job IDs and reports.
