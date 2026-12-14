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
