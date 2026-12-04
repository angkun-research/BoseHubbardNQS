# 1D Bose–Hubbard capacity scaling

This pilot compares how much matrix-product-state (MPS) and neural quantum
state (NQS) capacity is needed to reproduce the ground-state energy and
long-distance one-body correlations of periodic, unit-filled rings. The
three couplings are $U/t=2$ (superfluid), $3.275$ (BKT), and $8$
(deep Mott), with $t=1$ and inclusive occupation cutoff `Nmax=6`.
Here $U$ multiplies $n_i(n_i-1)/2$. The legacy VMC code takes $U/2$.

- [Study design and literature](plan.md)
- [Run history, job IDs, and detailed verification](pilot-run.md)
- [Original pilot snapshot](results/pilot-summary.json) and [MPS figure](results/mps-brackets.pdf)
- [Critical coupling and independent DMRG checks](../../CriticalBehavior/RESULTS.md)

## Accuracy criteria

The supervised ED screen uses median infidelity $1-F\le10^{-3}$ over
three seeds in each phase at both $L=8$ and $L=10$. The VMC and MPS
comparisons use the same physical thresholds against verified DMRG
references. The tolerances are $10^{-3}t$ for energy per site and
$0.05|G_{1,\mathrm{ref}}(r)|+5\times10^{-4}$ for $G_1(r)$ at
$r=L/4,L/2$, with an additional signal-bearing distance in the Mott
phase when applicable. A VMC configuration qualifies when at least two
of three training seeds pass. Each pass requires two independent
frozen-checkpoint evaluations whose simultaneous 95% intervals,
expanded for reference uncertainty, satisfy every threshold.

## MPS baseline

The brackets give the tested failing lower cap and passing upper cap
after checking sweep stability. They apply to the tolerances above.

| Sites | Superfluid | BKT | Deep Mott |
| ---: | ---: | ---: | ---: |
| 16 | (20, 24] | (20, 24] | (20, 24] |
| 24 | (24, 28] | (28, 32] | (24, 28] |
| 32 | (28, 32] | (28, 32] | (24, 28] |
| 48 | (32, 40] | (32, 40] | (20, 24] |
| 64 | (32, 40] | (40, 44] | (16, 24] |

Mott stayed at or below a cap of 28 throughout the grid. The superfluid
and BKT feasible power-law slope ranges through $L=48$ overlap.
The $L=64$ lower-cap checks were planned after earlier exploratory
upper-cap results were available. The measured split at $L=64$
leaves the two asymptotic exponents unresolved.

## Current NQS results

The active sweep compares FCNet, plain Conv1D, and DihedralConv1D,
each capped at one million trainable parameters. The table lists
selected reproducibly passing points, with ring length followed by
parameter count. The points use different training budgets. See the
matched-protocol brackets before comparing parameter scaling.

| Architecture | Superfluid | BKT | Deep Mott |
| --- | --- | --- | --- |
| FCNet | $L=16$ at 1,951, $L=24$ at 7,453, $L=32$ at 239,625 | $L=16$ at 4,005 | Open |
| Conv1DNet | $L=16$ at 721, $L=24$ at 2,641, $L=32$ at 5,721, $L=48$ at 30,601, $L=64$ at 239,609 | $L=16$ at 1,841, $L=24$ at 5,761, $L=32$ at 60,201 | Open |
| DihedralConv1D | $L=16$ at 184, $L=24$ at 583, $L=32$ at 969 | $L=16$ and $L=24$ at 969, $L=32$ at 30,038 | Open |

All three architectures have passing points in both gapless phases.
BKT coverage varies by architecture. At $L=48$, the
236,881-parameter plain Conv1D BKT cohort still has two unresolved
$G_1(24)$ checks and one energy miss after longer frozen
evaluations. The 959,963-parameter FCNet BKT probe at $L=24$ passed
both correlations and missed energy on its single training seed.
The [run ledger](pilot-run.md) records the recipes and limits of
these comparisons.

### Deep Mott diagnostics

The $L=12$ exact reference gives $G_1(6)=0.06326158$ at $U/t=8$.
With a 2,029-parameter dihedral model and 192 matched updates,
exact-fidelity, exact-energy, and sampled-energy training gave
$G_1(6)=0.08599$, 0.09224, and 0.09781. The sampled run reached
99.715% fidelity while overestimating the half-ring correlation
by about 55%. The miss persisted with exact energy gradients at
this training budget.

The later 256-update exact-fidelity run at the same width and a
learning rate of 0.003 reached infidelity 0.001205, energy error
$0.001375t$ per site, and $G_1(6)=0.07540$. The 14,723-parameter
arm passed the check for a matched initial wavefunction and timed
out on V100S before writing a final report. Its saved checkpoints
contain the initial weights. The width comparison remains open.

At $L=32$, increasing the last dihedral dilation from four to
five at fixed parameter count improved isolated-pair amplitudes.
Both frozen evaluations still missed the long-distance correlation.
Decomposing $G_1(16)$ showed that most of the excess comes from
transitions between configurations with multiple particle–hole
defects. The standard capacity brackets use the shared accuracy
criteria. The [study plan](plan.md) describes the proposed
complementary Mott-specific score.

### Sampling and archived results

Most production VMC updates retained 2,048–4,096 configurations,
with some runs using 8,192. Fixed-checkpoint audits extended up
to 32,768. Longer initial equilibration brought the large-ring
observables closer to their frozen estimates, while sampled
energy-gradient directions still varied across independent
streams. These audits used fresh chains and measured the gradient
before SR preconditioning.

On ISAAC-NG, the archive is
`/lustre/isaac24/scratch/awu14/BoseHubbardNQS/scaling-1d-20261123`.
The following paths are relative to its `capacity-20261202/` directory.

| Results | Archive path |
| --- | --- |
| Capacity reports and accounting | `summary-1d-morning-20261204/` |
| Two-stage capacity results | `summary-1d-two-stage-l48-precision-20261204-recovered/` |
| Particle–hole profiles and sampling audits | `fixed-checkpoint-mott-and-sampling-20261204-32k.json` |
| $L=32$ dilation comparison | `diagnostic-l32-mott-dilation5-20261204/diagnostic-report.json` |
| $L=12$ ED reference and recovered eigenvector | `ed-l12-deep-mott-reference-20261204-recovered/` |
| $L=12$ completed narrow width diagnostic | `mott-l12-width-fidelity-20261204-w12/diagnostic-report.json` |

### Earlier architecture pilot

The original three VMC comparison slots were FCNet, InvariantConv1D, and
ConvTransformer. FCNet was the dense baseline. The invariant convolution
qualified after a fresh $L=10$ Mott fidelity retest. ConvTransformer
had the lowest worst-phase-and-size median infidelity among the
eligible attention models. Its centered stochastic reconfiguration
runs produced the confirmed crossings below at the stated budgets.
FCNet and InvariantConv1D did not certify at the tested $L=16$
BKT settings. The invariant convolution used ConvTransformer's SR
settings without a separate optimizer calibration.

| Phase | Largest passing cohort | Boundary of the tested protocol |
| --- | --- | --- |
| Superfluid | $L=32$, 16,701 parameters, 256 updates, 2 of 3 seeds | All three $L=48$ seeds missed at 256 updates. A one-seed replay to 512 updates also missed. |
| BKT | $L=24$, 13,501 parameters, 512 updates, 3 of 3 seeds | At $L=32$, one seed passed, one correlation interval still overlapped tolerance, and the third had nonstationary chains. |
| Deep Mott | No certified cohort at the tested $L=16$ budgets | Longer fits, a wider model, and optimizer and proposal changes left the long-distance correlation outside tolerance. |

The $L=16$ superfluid and BKT cohorts and the $L=24$ superfluid
cohort each passed all three seeds.

At $L=24$ BKT, width 20 passed one seed at 256 updates and all
three after 512 updates. A separate width-24 cohort at 256 updates
passed one seed after independent precision checks. The $L=32$ BKT
mixed-training control reduced drift from the same initialization and
still missed energy and $G_1(16)$. It remains a one-seed diagnostic.
The two-point slope diagnostic for the passing $L=24$ BKT cohort was
0.140–0.306 higher than the DMRG slope. The VMC trace measures block
number fluctuations about the unit-filling mean. For a state with
nonuniform mean density, this includes a contribution from the spatial
variation in mean block number. The DMRG reference uses connected
block variances. The slope diagnostic remains outside the acceptance
criteria.

On an A40 at $L=16$ BKT, SR batches of 512 and 2,048 each passed
two of three seeds in roughly 315–328 training-update seconds per
seed. The remaining seed missed at 512 and was inconclusive at 2,048.
The 2,048-sample setting remained the pilot default after passing
all three CPU confirmation seeds.
The 8,192-sample SR arm was inconclusive at its shorter update cap,
and Adam at 2,048 missed all three seeds. The numerical summary
records measured runtime and estimated operation counts. ConvTransformer
has $Lw^2$ weights in its flattened readout, so even a fixed width
$w$ changes the allocated parameter count as the ring grows. The
pilot leaves neural capacity and compute exponents unresolved.

## Rerun individual stages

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
| Mott diagnostics | [Width comparison](l12-mott-width-fidelity.sbatch), [pair profiles](mott-pair-profile.sbatch), and [sampling audit](training-batch-audit.sbatch) use pinned reference and checkpoint evidence. The [dilation control](dilation5-control.sbatch) replays the verified baseline source from the archive. |
| Reference and target reports | [`dmrg_report.py`](dmrg_report.py) loads local measurements and the optional DMRG archive. [`vmc_targets.py`](vmc_targets.py) supplies the shared threshold check and the report CLI for the original FCNet pilot. |

The ED recovery and retest launchers preserve historical replay
recipes. [`vmc-gpu-calibrate.sbatch`](vmc-gpu-calibrate.sbatch) is the
early FCNet GPU calibration. The later A40 study, DMRG refinements,
and size-specific VMC runs have launch records in the cluster archive.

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

For example, the $L=24$ BKT width-20 fit used
`--arch ConvTransformer --length 24 --phase bkt --width 20 --optimizer sr
--lr .03 --sr-lambda .01 --walkers 256 --sample-steps 8 --burn-in 32
--steps 512 --checkpoint-every 256`. The three training seeds were
101, 202, and 303, with sampler seeds 10101, 10202, and 10303.
The final frozen evaluations used 128 chains, 2,048 burn-in proposals
per chain, 4,096 retained snapshots at stride eight, blocking at
32, 64, and 128 retained steps, and correlations at distances 6 and
12. Each evaluation used a fresh seed. The [run ledger](pilot-run.md)
identifies the exact late-run reports, launcher provenance, and the
cluster-local archive for weights and raw chain series.

## Follow-up experiments

### Reproduce the original Mott warm-start bridge

The [warm-start launcher](ed-mott-warm-start.sbatch) uses the supervised
`best.pt` files under
`ed-l10-screen/ConvTransformer-split/confirmation/ConvTransformer/seed-<seed>/mott/`
in the pilot archive. It loads the same weights into both energy arms,
each with a fresh Adam optimizer. The bridge records the checkpoint path,
SHA-256, supervised seed, step, and infidelity in `config.json` and
`result.json`. The common step-zero score and the per-arm trajectories
include full-sector fidelity, energy, and the full `G1` profile.

Submit from the checkout root. Both examples use the archived CPU
environment. Pass an absolute Python executable as a fifth launcher
argument to use another validated environment.

```bash
repo=$(pwd -P)
lustre=/lustre/isaac24/scratch/awu14/BoseHubbardNQS
archive="$lustre/scaling-1d-20261123"
work="$lustre/scaling-1d-mott-warm-start"
launcher="$repo/ScalingStudy/1D/ed-mott-warm-start.sbatch"

sbatch --account=acf-utk0011 --partition=short --qos=short --time=00:10:00 \
  --cpus-per-task=3 --mem=10G --chdir="$lustre" --output="$lustre/ed-mott-warm-smoke-%j.log" \
  "$launcher" smoke "$repo" "$archive" "$work"

sbatch --account=acf-utk0011 --partition=short --qos=short --time=01:00:00 \
  --cpus-per-task=3 --mem=10G --chdir="$lustre" --array=0-2 --output="$lustre/ed-mott-warm-%A_%a.log" \
  "$launcher" production "$repo" "$archive" "$work"
```

The smoke uses seed 101 and one update per arm. Production uses seeds
101, 202, and 303 and matches the 256-update settings and frozen sampled
evaluation of the random-start array 6666736. Compare each job's
`batch-512/result.json` and `frozen-eval-512/result.json` against
`ed-l10-mott-bridge/production-6666736/` in the archive. The archived
cohort summary is `ed-l10-mott-bridge/production-6666736-verified-report.json`.
Use `squeue -j JOB_ID`, `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`,
and the job logs to verify completion.

The [summary CLI](ed_mott_warm_start_summary.py) verifies all three
seed pairs and the recorded initialization against the archived
checkpoint. It writes JSON to stdout with the common step-zero scores,
intermediate scores at updates 32 through 224, terminal scores at 256,
and absolute errors against ED for energy per site and `G1(2,3,5)`.
It reports the `1e-3` infidelity gate per score and on the terminal
three-seed median for each arm and initialization.

To submit it as a dependent job, set `warm_array` to the production
array ID and reuse `repo`, `lustre`, `archive`, and `work` from above.

```bash
sbatch --dependency="afterok:$warm_array" --account=acf-utk0011 \
  --partition=short --qos=short --time=00:05:00 --cpus-per-task=1 --mem=1G \
  --chdir="$lustre" --output="$work/summary-$warm_array-%j.json" \
  --error="$work/summary-$warm_array-%j.err" \
  --wrap="'$archive/torch-cpu-6652940/bin/python' -B '$repo/ScalingStudy/1D/ed_mott_warm_start_summary.py' --archive '$archive' --warm-root '$work/production-$warm_array'"
```

### Parameter sweeps

The December 2 sweep uses FCNet, Conv1DNet, and DihedralConv1D with
at most 1,000,000 trainable parameters each. The
[run ledger](pilot-run.md#capacity-sweep-with-a-one-million-parameter-ceiling)
records job IDs, recipes, and the measured brackets.

Run [the planner](adaptive_vmc.py) on a Slurm compute node with an
absolute Lustre archive and a new point directory. This command
selects a plain Conv1D width near 2,500 parameters and validates the
ED qualification and DMRG reference.

```bash
python -B "$repo/ScalingStudy/1D/adaptive_vmc.py" plan \
  --archive "$archive" --output "$point" --model Conv1DNet \
  --length 24 --phase sf --band 2500 --optimizer sr --lr 0.03 \
  --sr-lambda 0.01 --steps 512 --burn-in 48 --eval-burn-in 8192 \
  --retain-every 16 --threads 3
```

Use
`--device cuda --eval-device cpu` when the fit and frozen evaluations
run in separate GPU and CPU allocations.

Submit [the launcher](adaptive-vmc.sbatch) as a three-task
`fit-eval` array using the absolute checkout, the point directory,
and the stage as its arguments. For split execution, use `train`
with indices 0–2 and `eval` with indices 0–5. Run the `report`
stage after the array terminates. Reports retain numerical failures,
independent frozen evaluations, and per-observable scores.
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
