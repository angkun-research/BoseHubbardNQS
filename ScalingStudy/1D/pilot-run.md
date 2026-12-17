# 1D scaling run ledger

See the [study overview](README.md) for the current results and acceptance
criteria. This ledger records the archived runs in order, including the
protocol in effect at the time of each campaign.

See the [pilot summary](README.md) for the final findings and workflow
entry points. This ledger preserves the order of the runs and checks.

Artifact names in this ledger are relative to the ISAAC-NG Lustre
run directory `scaling-1d-20261123`. It holds checkpoint weights,
per-chain traces, launch records, and logs. The early CPU submissions
used partition `short` with QoS `short`. Later entries record
changes in partition and resources.

| Slurm ID | Work |
| --- | --- |
| 6652940 | Exact-fidelity $L=6$ smoke across eight adjustable candidates. Completed with exit code 0. |
| 6652957 | Exact-fidelity $L=8$ timing calibration using the validated smoke environment. All eight trials completed with exit code 0. |
| 6653003 | DMRG backend check at $L=16$, $U_{\rm phys}/t=2$, and $\chi_{\max}=16$. Completed with exit code 0 and converged sweeps. |
| 6653005 | Lower-bond DMRG array after the backend check. |
| 6653004 | Higher-bond DMRG references and cutoff checks after the backend check. |
| 6653227 | DMRG coverage report after both arrays reach a terminal state. |
| 6653007 | $L=8$ ED-to-VMC bridge smoke with sampled and exact-energy arms and a frozen-checkpoint reload. Completed with exit code 0. |
| 6653047 | $L=8$ FCNet screen. Completed and passed all three phases, with median infidelities $7.67\times10^{-5}$, $4.77\times10^{-5}$, and $5.25\times10^{-5}$ in SF, BKT, and MI order. |
| 6653048 | $L=8$ RBMNet screen. Completed and passed SF, with median infidelity $3.80\times10^{-4}$. The BKT and MI medians were $1.20\times10^{-3}$ and $6.77\times10^{-3}$. The MI miss exceeds the retest ceiling, so this RBM variant does not advance. |
| 6653055 | Frozen-checkpoint VMC observable-evaluation smoke at $L=8$. Completed with exit code 0. |
| 6653080 | $L=8$ legacy Conv1DNet screen. Completed and passed all three phases, with median infidelities $6.89\times10^{-5}$, $9.76\times10^{-5}$, and $1.85\times10^{-4}$ in SF, BKT, and MI order. |
| 6653091 | $L=8$ translation-invariant convolution screen. |
| 6653092 | $L=8$ Conv1DPoolNet screen. |
| 6653093, 6653094, 6653095 | $L=8$ TransformerNet, ConvTransformer, and ViTNet tuning arrays. |
| 6653132 | TransformerNet confirmation array after tuning. |
| 6653136 | ConvTransformer confirmation array after tuning. |
| 6653137 | TransformerNet screen report. All three $L=8$ medians passed the tight target, at $4.28\times10^{-5}$, $4.45\times10^{-5}$, and $5.95\times10^{-5}$ in SF, BKT, and MI order. |
| 6653167 | ViTNet confirmation array after tuning. |
| 6653168 | ConvTransformer screen report. All three $L=8$ medians passed the tight target, at $7.41\times10^{-5}$, $3.85\times10^{-5}$, and $9.51\times10^{-5}$ in SF, BKT, and MI order. |
| 6653169 | ViTNet screen report after confirmation. |
| 6653228 | Interim DMRG coverage and reporter verification while the arrays run. |
| 6653177 | Combined $L=8$ gate report after the architecture-specific confirmations. |
| 6653182 | FCNet $L=10$ tuning after the $L=8$ pass. |
| 6653229, 6653230 | FCNet $L=10$ confirmation and gate report after tuning. |
| 6653233 | First $L=16$ FCNet VMC and frozen-evaluation pilot, conditional on a pass in all three $L=10$ phases. |
| 6653286 | Longer-sweep DMRG reruns at lower bond caps to tighten the $L=16,32$ threshold brackets. |
| 6653326 | Joint physical target report after the converged DMRG report and conditional FCNet VMC pilot. |
| 6653331 | Standalone DMRG bond-dimension figure after the coverage report. |
| 6653336 | Interim DMRG report and figure after the lower-cap refinement array. |
| 6653381 | Legacy Conv1DNet $L=10$ small-system tuning for comparison with the invariant convolution. |
| 6653437, 6653439, 6653441 | ConvTransformer $L=10$ tuning, confirmation, and gate report. |
| 6653484, 6653485 | Legacy Conv1DNet $L=10$ confirmation and gate report. |
| 6653567, 6653568, 6653569 | TransformerNet $L=10$ tuning, confirmation, and gate report. |
| 6653707 | Longer lower-cap sweeps at $L=32,64$ for the two gapless points. |

The first DMRG array, 6652933, used the default Julia depot and failed to
load ITensors. The remaining tasks and its dependent report 6652951 were
cancelled. The retry uses the same Julia module and Lustre depots as the
prior [criticality study](../../CriticalBehavior/RESULTS.md).
The preview 6653170 failed because the compute node lacked the login node's
Python path. Its retry and the replacement for the queued report 6653006
use the validated Python environment on Lustre.

The [DMRG manifest](dmrg-pilot.tsv) uses one-based row numbers for the array.
The [ED smoke](ed-smoke.sbatch), [timing calibration](ed-calibrate.sbatch)
and [per-architecture screen](ed-screen.sbatch) run on CPU compute nodes.
The [split screen](ed-screen-split.sbatch) runs each attention tuning
band as its own Slurm task and uses disjoint seeds for confirmation.
Use `squeue -j JOB_ID` for queue state and
`sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed` with the job logs to
verify outcomes.

## Interim MPS result

Preview job 6653336 completed with exit code 0 and produced
`dmrg-preview-6653336.json` and `dmrg-preview-6653336.pdf`.
These are threshold brackets over tested caps at the selected energy and
correlation tolerances. See the [final bracket table](README.md#historical-mps-baseline)
for the resolved values after the additional cap and sweep checks.

| Ring length | Superfluid | BKT | Mott insulator |
| --- | --- | --- | --- |
| 16 | $16<\chi_\star\le32$ | $16<\chi_\star\le32$ | $16<\chi_\star\le32$ |
| 32 | $\chi_\star\le64$ | $\chi_\star\le64$ | $16<\chi_\star\le32$ |
| 64 | Reference pending | Reference pending | $16<\chi_\star\le32$ |

The matched superfluid cutoff checks at cap 256 found absolute shifts from
`Nmax=6` to `Nmax=8` below $3.2\times10^{-9}t$ in energy per site and
$7.2\times10^{-7}$ in the checked correlations at $L=16,32$.
The gapless upper bounds at $L=32$ leave smaller caps unresolved at this
snapshot. Report 6653227 waits for the wider brackets and high-cap references.

## November 24 scheduler recovery

The grouped $L=10$ tuning arrays timed out. Their confirmation jobs could
never satisfy their `afterok` dependencies, and their report jobs were
waiting behind those confirmations. Recovery retains all 69 completed
tuning results and runs only the 39 missing trials with
one trial per Slurm task (`ed-screen-recover.sbatch`). Interrupted trial
directories are retained under sibling names ending in
`.interrupted-JOB_ID`. Confirmation also uses one trial per task, with
longer allocations on `campus` for the three attention models. Both
downstream stages use `--kill-on-invalid-dep=yes`.

| Model | Missing tuning trials | Replacement tuning | Confirmation | Report |
| --- | ---: | ---: | ---: | ---: |
| ConvTransformer | 13 | 6655431 | 6655454 | 6655459 |
| TransformerNet | 7 | 6655432 | 6655455 | 6655460 |
| InvariantConv1D | 2 | 6655433 | 6655456 | 6655461 |
| ViTNet | 17 | 6655434 | 6655457 | 6655462 |

The eight obsolete confirmation and report jobs were cancelled. FCNet
completed its $L=10$ gate and its first $L=16$ VMC pilot. Legacy Conv1DNet
also completed its $L=10$ confirmation array.

## Verified completion

The submitting user's queue was empty at the November 24 check. All 39 replacement
tuning tasks, all 36 confirmation tasks, and all four replacement reports
completed with Slurm exit code 0.

FCNet, Conv1DNet, and ConvTransformer passed the $L=10$ fidelity gate in all
three phases. InvariantConv1D, TransformerNet, and ViTNet missed only the
Mott threshold and are eligible for the bounded retest. Their Mott median
infidelities were $1.43\times10^{-3}$, $1.59\times10^{-3}$, and
$1.23\times10^{-3}$, respectively.

The completed DMRG report and figure are `dmrg-coverage.json` and
`dmrg-bond-dimension.pdf`. The smallest passing achieved bond dimensions
at $L=16,32,64$ were $32,32,64$ at both gapless points and $32,32,32$ in
the deep Mott phase. The first FCNet $L=16$ VMC pilot completed and
missed the joint physical target in all three phases.

## Fidelity diagnosis and VMC calibration

All nine Mott confirmations for the three near misses stopped at 3,000
updates at the approximately 8,000-parameter band. The 32,000-parameter
tuning trials reached their FLOP cap after fewer updates, so they do not
settle the capacity question. The bounded retest holds the width, learning
rate, seeds, and original compute hosts fixed. It replays each original
trajectory, verifies its checkpoint scores, and extends to at most 6,000
updates. The replay cost is reported separately.

| Slurm ID | Work |
| --- | --- |
| 6658550 | Generated and validated the nine-trial Mott retest manifest. |
| 6658553–6658561 | Same-width Mott replay and extension. |
| 6658564 | Original merged report, cancelled after a failed prerequisite. |
| 6658551 | V100S VMC calibration at BKT. Completed with exit code 0. Sampling and 100 updates took 8.37, 15.77, and 50.99 seconds at 512, 2,048, and 8,192 retained configurations per update. The original three-CPU run took 3.70 seconds at 512. |
| 6658565 | Three-CPU BKT VMC control with 1,000 updates at the pilot's width and sampling settings. Completed with exit code 0. The two frozen energy estimates were approximately $-0.959t$ per site versus $-0.951t$ after 100 updates and $-1.055t$ for DMRG. The evaluation intervals overlap across the two budgets. |
| 6658598 | Fixed-width, fixed-update BKT GPU comparison at 512, 2,048, and 8,192 retained configurations per update. Completed with exit code 0. The 8,192-sample run reached about $-0.993t$ and $-1.000t$ per site in frozen evaluations, versus $-1.055t$ for DMRG. It still missed the joint target. |
| 6661843 | InvariantConv1D seed 101 retry. Failed with exit code `2:0` after 16m 55s. The original-host retry reproduced the first replay attempt's step-750 infidelity of `0.00970051035255`, which differs from the archived `0.00969435725363`. |
| 6661844 | TransformerNet seed 303 retry after wall-time expiration, with a 10.5-hour allocation requested. |
| 6661845 | First replacement summary. Cancelled while pending after the condo replacement was accepted. |
| 6663940 | Strict-replay summary on `condo-cbatist2`. Cancelled when the four remaining campus replays were replaced with fresh fits. |
| 6663967_0–6663967_5 | Fresh $L=10$ Mott fits on `condo-cbatist2` with QoS `condo`. Tasks 0–2 are TransformerNet and 3–5 are ViTNet, each with seeds 101, 202, and 303. All six completed with exit code `0:0`. |
| 6663976 | Fresh-fit summary. Completed with exit code `0:0` and wrote `ed-l10-mott-fresh-fit-report.json`. |

The original $L=16$ FCNet VMC pilot used three CPU threads, 100 Adam
updates, and 64 batched walkers with eight retained steps per walker
per update. The independent frozen evaluations already put its energy
error well above tolerance. The new CPU control isolates the update
budget while the GPU calibration measures runtime across sampling batches.

Four of the nine strict retest trials completed successfully. Slurm rejected
the four pending fixed-host replays on `condo-cbatist2`. The required original
hosts were `clr0825` and `clr0821` for ViTNet and `ber0726` for TransformerNet.
On November 25, after the condo accepted the replacement array, the worker
cancelled the four pending campus jobs and their dependent summary.
The two completed InvariantConv1D extensions individually crossed the
Mott fidelity threshold. The merger requires every planned seed for an
architecture to produce a validated result, so the repeated seed 101
mismatch leaves its official retest classification pending.

The condo runs start from the same seeded initialization and use the same
width, learning rate, objective, CPU thread count, and extended FLOP and
update ceilings. Each uses one uninterrupted optimizer trajectory with a
score at update 3,000 and a cap of 6,000 updates, subject to the existing
early-stop rule. Read the within-run scores and each fresh three-seed cohort
separately from the archived exact replays. The task manifest is
`ed-l10-mott-fresh-fit-manifest.json` and outputs are under
`ed-l10-mott-fresh-fit/` in the existing Lustre run directory.

All six fresh fits reached 6,000 updates. Both cohorts passed the Mott
threshold on the median best recorded infidelity by 6,000 updates.

| Architecture | Median $1-F$ at 3,000 | Median best $1-F$ through 6,000 | Seeds at or below $10^{-3}$ |
| --- | ---: | ---: | ---: |
| TransformerNet | $1.592\times10^{-3}$ | $7.218\times10^{-4}$ | 2/3 |
| ViTNet | $1.228\times10^{-3}$ | $4.882\times10^{-4}$ | 3/3 |

TransformerNet seed 202 reached its best $1-F=0.06296$ at update 3,000
and ended at $1-F=0.47715$. The other two seeds crossed the gate at the
same width. ViTNet crossed the gate on all three seeds. These results show
that extending the update budget is sufficient to meet the cohort threshold
at the tested width in this Mott case.

## BKT bridge and invariant-convolution confirmation

ConvTransformer is the attention finalist under the worst-median rule.
Its worst median across the two ED sizes and three phases was
$1.384\times10^{-4}$. The corresponding worst median for ViTNet was
$4.882\times10^{-4}$ after the fresh Mott extension. FCNet anchors the
VMC comparison. InvariantConv1D gets a complete fresh Mott cohort to
resolve its eligibility for the invariant convolution slot.

The fresh InvariantConv1D cohort completed with Mott infidelities
$8.35\times10^{-4}$, $8.75\times10^{-4}$, and $8.57\times10^{-4}$.
With the original SF and BKT confirmations, its fresh qualification
report `ed-l10-invariant-fresh-vmc-qualification-report.json` passes
the three-phase $L=10$ gate. The fixed-host replay history remains
available in its original artifacts.

| Slurm ID | Work |
| --- | --- |
| 6666223_0–6666223_2 | Fresh InvariantConv1D $L=10$ Mott fits on `condo-cbatist2`, with the original seeds and fixed-width extended budget. All three completed with exit code `0:0`. |
| 6666224_0–6666224_1 | Eight-update $L=10$ BKT bridge timing on `short` for FCNet and ConvTransformer. Both tasks completed with exit code `0:0`. |
| 6666226 | Fresh InvariantConv1D summary on `condo-cbatist2`. Completed with exit code `0:0` and wrote `ed-l10-mott-invariant-fresh-fit-report.json`. |
| 6666235_0–6666235_5 | Paired $L=10$ BKT bridge on `short`, with sampled Adam at 512 retained configurations per update and exact-sector Adam from the same initial weights. All six completed with exit code `0:0`. |
| 6666236_0–6666236_5 | Sampled-only bridge control on `short`, with 8,192 retained configurations per update and the same initializations as the paired bridge. All six completed with exit code `0:0`. |
| 6666252 | Centered SR CPU checks on `short`. Completed with exit code `0:0`; primal and dual solves agreed within $8.1\times10^{-14}$ in the smoke cases. |
| 6666251 | V100S SR validation and short matched $L=16$ training smoke. Cancelled while pending after an earlier GPU route became available. |
| 6666253_1–6666253_11 | Periodic DMRG reference fits at $L=24,48$ and caps 256 and 384 on `short`, reusing the archived $L=24$ BKT cap-256 fit. All 11 tasks completed with exit code `0:0`. |
| 6666269, 6666271 | High-batch and paired bridge summaries on `short`. Both completed with exit code `0:0` and wrote `high-6666236-report.json` and `production-6666235-report.json` under `ed-l10-bkt-bridge/`. |
| 6666270 | DMRG reference summary. Completed with exit code `0:0` and wrote `dmrg-l24-l48-reference-report-6666253.json`. |
| 6666281 | ConvTransformer Jacobian smoke on CPU. Completed with exit code `0:0`; the vectorized and individual Jacobians agreed within $2.38\times10^{-7}$. |
| 6666282 | ConvTransformer Jacobian and training smoke on V100S. Cancelled while pending after an earlier GPU route became available. |
| 6666321_0–6666321_9 | $L=16$ BKT optimizer calibration on `short` with seed 707, 2,048 samples per update, and 96 updates. All ten completed with exit code `0:0`. |
| 6666336 | Optimizer calibration summary. Completed with exit code `0:0` and wrote `vmc-l16-bkt-sr-calibration-6666321-report.json`. |
| 6666341, 6666342 | Supplemental verification reports for the paired and high-batch bridge arrays. Both completed with exit code `0:0`. |
| 6666363_0–6666363_11 | $L=16$ BKT physical confirmation of the fixed Adam and SR settings on Cascade Lake CPUs in `short`. All 12 tasks completed with exit code `0:0`. |
| 6666380 | CPU confirmation summary on `short`. Completed with exit code `0:0` and wrote `vmc-l16-bkt-cpu-confirm-6666363-report.json`. |
| 6666422_0–6666422_5 | Fixed-optimizer width comparison on `short`. Uses FCNet width 82 and ConvTransformer width 24, with three SR seeds per model. All six completed with exit code `0:0`. |
| 6666429_0–6666429_5 | Fresh higher-precision frozen evaluations of all three original ConvTransformer width-16 SR checkpoints, with two evaluation seeds per checkpoint. All six completed with exit code `0:0`. |
| 6666438 | Summary of the width comparison and its additional training cost. Completed with exit code `0:0` and wrote `vmc-l16-bkt-cpu-wide-sr-6666422-report.json`. |
| 6666439 | Standalone higher-precision summary. Completed with exit code `0:0` and wrote `vmc-l16-bkt-ct16-sr-stage2-6666429-report.json`. |
| 6666466_0–6666466_5 | Matched higher-precision frozen evaluations of the three width-24 ConvTransformer SR checkpoints. All six completed with exit code `0:0`. |
| 6666477 | Standalone higher-precision summary for width 24. Completed with exit code `0:0` and wrote `vmc-l16-bkt-ct24-sr-stage2-6666466-report.json`. |
| 6666478 | FCNet width-82 same-setting training budget diagnostic with seed 101 and 768 updates. Completed with exit code `0:0`. |
| 6666490_1–6666490_18 | DMRG threshold bracket runs for $L=24,48$ at caps 16, 32, and 64 in all three phases. All 18 completed with exit code `0:0`. |
| 6666491_1, 6666501 | $L=48$ superfluid cap-256 stability repeat and its summary. Both completed with exit code `0:0`. |
| 6666502 | FCNet width-82 training budget diagnostic summary. Completed with exit code `0:0` and wrote `vmc-l16-bkt-fc82-sr-768-6666478-report.json`. |
| 6666505 | DMRG threshold bracket summary for the two additional lengths. Completed with exit code `0:0` and wrote `dmrg-l24-l48-brackets-6666490.json`. |
| 6666564_0–6666564_5 | ConvTransformer width-24 SR confirmation in the $L=16$ superfluid and Mott phases, three seeds per phase. All six completed with exit code `0:0`. |
| 6666570 | Summary of the two new phases under the same joint acceptance rule. Completed with exit code `0:0` and wrote `vmc-l16-ct24-sr-sf-mott-6666564-report.json`. |
| 6666622_1–6666622_10 | Same-cap 28-sweep stability checks for ten unresolved $L=24,48$ lower-cap runs. All ten completed with exit code `0:0`. |
| 6666633 | Updated MPS threshold report after the same-cap checks. Completed with exit code `0:0` and wrote `dmrg-l24-l48-brackets-6666622.json` and its PDF. |
| 6666646_0–6666646_2 | InvariantConv1D width-66 SR at $L=16$ BKT, with the ConvTransformer width-24 training and frozen evaluation settings. All three completed with exit code `0:0`. |
| 6666649 | InvariantConv1D width-66 gate and cost summary. Completed with exit code `0:0` and wrote `vmc-l16-bkt-inv66-sr-6666646-report.json`. |
| 6666655_0–6666655_3 | Single-seed ConvTransformer width-24 Mott SR calibration of learning rate and damping, with the original optimizer setting as a matched control. All four completed with exit code `0:0`. |
| 6666659 | Mott calibration summary. Completed with exit code `0:0` and wrote `vmc-l16-ct24-mott-sr-calibration-6666655-report.json`. |
| 6666678_1–6666678_12 | Midpoint MPS cap tests through $L=48$, using cap 24 inside the $(16,32]$ brackets and cap 48 in the $(32,64]$ gapless brackets. All 12 completed with exit code `0:0`. |
| 6666689 | First midpoint summary. Failed with exit code `1:0` because its reader expected a different reference metadata schema. |
| 6666766 | Corrected midpoint summary using the existing DMRG outputs. Completed with exit code `0:0` and wrote `dmrg-l16-l48-midpoint-report-6666678.json`. |
| 6666736_0–6666736_2 | Paired $L=10$ Mott ConvTransformer bridge, with exact-sector and sampled 512-configuration Adam arms on the same three initializations. All three completed with exit code `0:0`. |
| 6666741 | Paired Mott bridge summary and comparison with the archived ED fits. Completed with exit code `0:0` and wrote `ed-l10-mott-bridge/production-6666736-verified-report.json`. |
| 6666744, 6666750 | InvariantConv1D width-66 single-seed Mott diagnostic with the local sampler and its summary. Both completed with exit code `0:0`. |
| 6666746 | Mixed-proposal Slurm smoke. Completed with exit code `0:0`. The enumerated 19-state sector verified a symmetric proposal and detailed balance to $2.17\times10^{-19}$. |
| 6666747, 6666751 | ConvTransformer width-24 single-seed Mott diagnostic with mixed training proposals and its summary. Both completed with exit code `0:0`. |
| 6666773_1–6666773_6, 6666779 | Six 28-sweep midpoint stability repeats and their combined summary. All completed with exit code `0:0`. The report is `dmrg-l16-l48-midpoint-report-6666773.json`. |
| 6666804_0–6666804_5, 6666814 | ConvTransformer width-20 SF and BKT $L=24$ size pilot and its summary. All completed with exit code `0:0`. The report is `vmc-l24-ct20-gapless-sr-6666804-report.json`. |
| 6666819_0–6666819_1, 6666821 | Matched seed-707 Mott ConvTransformer training budget checks to 768 updates with the local and mixed proposals, and their summary. All completed with exit code `0:0`. |
| 6666824_1–6666824_12 | Final pre-holdout MPS bisection through $L=48$, with caps 20, 28, 28, and 40 for SF/BKT and 20, 28, 28, and 20 for Mott. |
| 6666836, 6666873_1–6666873_6 | Final bisection preliminary summary and six same-cap stability repeats. All completed with exit code `0:0`. |
| 6666879 | Final pre-holdout MPS analysis. Completed with exit code `0:0` and wrote `dmrg-l16-l48-pre-holdout-6666873.json` and its PDF. |
| 6666903, 6666904 | Replacement SR and ConvTransformer GPU validation jobs on A40 in `campus-gpu-bigmem`. Both completed with exit code `0:0`. |
| 6666936 | Six matched A40 profiling arms. Completed with exit code `0:0` and wrote `vmc-l16-ct24-a40-calibration-6666936/report.json`. |
| 6667009_0–6667009_1, 6667012 | Initial final-Mott jobs. Slurm completed them, but the launcher omitted `--mix-nonlocal`, so the validator excluded them from the intended mixed-sampler comparison. |
| 6667248_0–6667248_1, 6667250 | Corrected mixed-proposal Mott diagnostics and summary. All completed with exit code `0:0`. The launcher validates the mixture in the dry run and saved configuration. The report is `vmc-l16-mott-final-triage-6667248-report.json`. |
| 6667064, 6667069, 6667077 | Planned-time A40 training grid, 24 independent CPU frozen evaluations, and their combined summary. All completed with exit code `0:0`. The report is `vmc-l16-bkt-a40-equal-time-6667064-report.json`. |
| 6667134_1–6667134_8 | Prospective $L=64$ lower-cap MPS runs after recording fit predictions, at caps 32/40/44 in SF and BKT and 24/28 in Mott. |
| 6667157 | Evaluation of the first $L=64$ MPS lower-cap results. Completed with exit code `0:0` and wrote `dmrg-l64-holdout-report-6667134.json`. Four gapless cap cases need the prespecified same-cap checks. |
| 6667187_0–6667187_5, 6667195_0–6667195_5 | $L=32$ SF width-20 and $L=24$ BKT width-24 training and frozen evaluations. Both split arrays completed with exit code `0:0` for every task. |
| 6667204 | Joint split summary. Completed with exit code `0:0` and wrote `vmc-l32-sf-l24-bkt-ct-6667187-report.json`. SF had one pass, one miss and one inconclusive seed. All three BKT seeds were inconclusive. |
| 6667209, 6667214, 6667221 | Exploratory width-20 $L=24$ BKT seed-202 diagnostic extended to 512 updates. All completed with exit code `0:0`. The report is `vmc-l24-bkt-ct20-seed202-512-6667209-report.json`. |
| 6667283_1–6667283_4, 6667287 | Same-cap 28-sweep checks at $L=64$ for caps 40 and 44 at each gapless coupling. All completed with exit code `0:0`. The final report is `dmrg-l64-holdout-report-6667283.json`. |
| 6667328 | Final MPS figure through $L=64$. Completed with exit code `0:0` and wrote `dmrg-l16-l64-final-brackets-6667283.pdf`. |
| 6667464, 6667466 | Retained-stride smoke attempts. Both stopped before assertions when the test imported Torch before SciPy and loaded a system C++ runtime without `GLIBCXX_3.4.29`. |
| 6667468 | Retained-stride smoke on Cascade Lake with the frozen evaluator's import order. Completed with exit code `0:0` and wrote `vmc-eval-stride-smoke-6667468.log` and `vmc-eval-stride-smoke-6667468/result.json`. |
| 6667478_0–6667478_7, 6667487 | Independent stride-8 frozen checks for three $L=24$ BKT width-24 checkpoints and the separate width-20 seed-202 checkpoint at update 512. All jobs exited `0:0`. The fresh width-24 stage had one pass, one miss and one inconclusive seed. The width-20 diagnostic passed both fresh evaluations. See `vmc-l24-bkt-stride8-stage-6667478-report.json`. |
| 6667524_0–6667524_1, 6667526 | Independent stride-8 checks of the archived $L=32$ SF width-20 seed-202 checkpoint. Both evaluations and the summary exited `0:0`. Seed 202 passed both, yielding two passes and one miss under the predeclared upgrade rule. See `vmc-l32-sf-seed202-stride8-6667524-report.json`. |
| 6667545_0–6667545_1, 6667547_0–6667547_3, 6667553 | $L=24$ BKT width-20 cohort at 512 updates. Every job exited `0:0`, all three update-256 prefixes matched bitwise and all three seeds passed the stride-8 terminal test. See `vmc-l24-bkt-w20-512-cohort-6667545-report.json`. |
| 6667583_0–6667583_2, 6667584_0–6667584_5, 6667590 | Split $L=48$ SF width-20 runs at 256 updates. Every job exited `0:0`. All three seeds missed energy in both terminal evaluations. See `vmc-l48-sf-w20-6667583-report.json`. |
| 6667597 | One-CPU analysis of saved BKT block-number variance. The finite-size two-point $K_{\rm eff}$ diagnostic completed with exit code `0:0` for all 18 evaluations. See `vmc-bkt-two-point-k-6667545-report.json`. |
| 6667650_0–6667650_2, 6667653_0–6667653_5, 6667655, 6667754 | Split $L=32$ BKT width-20 runs at 512 updates. All fits and evaluations exited `0:0`. The first summary used the wrong second seed filenames. Summary-only job 6667754 corrected the lookup and verified zero passes, one miss and two inconclusive seeds. See `vmc-l32-bkt-w20-512-6667650-verified-report.json`. |
| 6667740, 6667798_0–6667798_1, 6667799 | Exploratory $L=48$ SF width-20 seed-202 replay to 512 updates. Every job exited `0:0` and steps 0 and 256 matched bitwise. Both terminal evaluations missed energy. Parallel jobs replaced unstarted jobs 6667742 and 6667743 for scheduling only. See `vmc-l48-sf-w20-seed202-512-6667740-report.json`. |
| 6667760_0–6667760_3, 6667765 | Final independent stride-16 evaluations for the two inconclusive $L=32$ BKT width-20 checkpoints. All jobs exited `0:0`. Seed 202 passed both fresh tests and seed 101 remained inconclusive at $G_1(16)$. Seed 303 retains its formal miss with equilibrium unresolved. See `vmc-l32-bkt-stride16-6667760-report.json`. |
| 6667769 | Bounded fixed-checkpoint mixing diagnostic for $L=32$ BKT seed 303. It exited `0:0`. Independent local energies agreed, and the mixed-start tails had similar means but a wide difference interval and late-window drift. Equilibrium is unresolved and the original formal miss remains recorded. See `vmc-l32-bkt-seed303-mixing-6667769-report.json`. |
| 6667779 | Paired two-point $K_{\rm eff}$ analysis for $L=32$ BKT seeds 101 and 202 alongside the matched $L=24$ width-20 cohort. It exited `0:0` and all four $L=32$ signed intervals lay above zero. See `vmc-bkt-two-point-k-l32-stride16-6667760-report.json`. |
| 6667828, 6667830_0–6667830_1, 6667832, 6667834 | Single-seed $L=32$ BKT mixed-training diagnostic for seed 303. Every job exited `0:0`, the saved 25% mixture and bitwise step-0 match were verified, and both terminal local evaluations missed energy and $G_1(16)$. The matched-anchor comparison remains unresolved for equilibrium. See `vmc-l32-bkt-seed303-mixed-6667828-report.json`. |

The production bridge uses the archived ED widths, 146 for FCNet and 40
for ConvTransformer, with three matched training seeds per architecture
and 256 Adam updates at learning rate 0.003. Score all arms against ED
every 32 updates and independently evaluate the frozen sampled runs.
Both sampled arms use 64 walkers. They retain 8 or 128 steps per walker,
so the higher-batch control also changes the chain length per update.
The $L=16$ optimizer comparison will retain $N_{\max}=6$, hold sampler
settings fixed between Adam and SR, and record compute cost separately
from the matched-update comparison. The normalized SR solve uses a
centered log-amplitude Jacobian and a fixed damping convention.

Median terminal values at 256 updates across seeds 101, 202, and 303.
The ED energy per site is $-1.06212868t$.

| Architecture | Optimizer data | Median $1-F$ | Median $E/(Lt)$ | Median $\lvert\Delta G_1(5)\rvert$ |
| --- | --- | ---: | ---: | ---: |
| FCNet | 512 retained configurations | 0.16149 | -0.989576 | 0.14977 |
| FCNet | 8,192 retained configurations | 0.05358 | -1.037079 | 0.08776 |
| FCNet | Exact sector | 0.00394 | -1.058943 | 0.02004 |
| ConvTransformer | 512 retained configurations | 0.01060 | -1.054959 | 0.01835 |
| ConvTransformer | 8,192 retained configurations | 0.00898 | -1.058337 | 0.04651 |
| ConvTransformer | Exact sector | 0.00624 | -1.059216 | 0.03752 |

FCNet benefited from the larger sampled batch and from the full-sector
gradient at this budget. For ConvTransformer, the larger batch improved
median energy and fidelity, while the median long-distance correlation
error increased. ConvTransformer seed 101 in the 512-sample arm ended at
$1-F=0.06265$. The three-seed data support keeping both physical acceptance
observables and reporting seed variation and sampling diagnostics.

The $L=16$ calibration compares FCNet at width 49 (8,037 parameters)
and ConvTransformer at width 16 (6,705 parameters). For each architecture,
test Adam at learning rate 0.001 and centered SR at learning rates 0.01
and 0.03 crossed with damping 0.01 and 0.001. Hold the sampler fixed at
256 walkers, eight retained steps per walker, and 32 burn-in proposals
per walker per update. Use two independent frozen evaluations per setting
and rank stable SR settings by the worst normalized DMRG target error.
The CPU calibration ran while the GPU validation waited. CPU and GPU
timings will be compared within each backend.

The calibration selected SR learning rate 0.03 for both models, with
damping 0.001 for FCNet and 0.01 for ConvTransformer. The two frozen
energies per site were $-1.05232t$ and $-1.05102t$ for FCNet and
$-1.05500t$ and $-1.05323t$ for ConvTransformer, against DMRG
$-1.05479370t$. The $G_1(8)$ effective sample sizes ranged from about 86
to 154 for those four evaluations. Their intervals did not establish a
joint crossing. The calibration uses a single training seed and serves
to select fixed optimizer settings for confirmation.

The CPU physical confirmation uses 256 updates on three training seeds
per model and optimizer, with the calibration sampler unchanged. Use
the terminal checkpoint for the primary test. Each checkpoint gets two
independent evaluations with 64 chains, 2,048 burn-in proposals per chain,
and 4,096 retained configurations per chain. Blocks of 128, 256, and 512
preserve within-chain order. A training seed passes only if both frozen
evaluations clear the energy and both correlation thresholds, including
the DMRG reference margins. A configuration needs at least two of three
training seeds to pass.

The report verified bitwise-matched initial weights across all six
Adam/SR pairs. Both Adam cohorts had three misses. FCNet SR had two
misses and one inconclusive result. Its six frozen energy means were
between $-1.05174t$ and $-1.05102t$ per site. All three ConvTransformer
SR results were inconclusive. Its six frozen energy means were between
$-1.05445t$ and $-1.05373t$ per site. For seed 303, one energy interval
extended about $1.25\times10^{-5}t$ per site outside the tolerance after
the reference margin. Neither architecture has a certified $L=16$ BKT
crossing at the baseline width and 256-update budget.

The width comparison keeps the optimizer, sampler, updates, training
seeds, and terminal evaluation protocol fixed. Widths 82 and 24 give
16,155 FCNet and 14,665 ConvTransformer parameters respectively. Log
the extra train compute for the larger widths. Independently, the fresh
evaluation stage holds the three width-16 ConvTransformer checkpoints
fixed and uses two new seeds per checkpoint with 128 chains, 2,048
burn-in proposals, and 8,192 retained steps per chain. The two evaluation
stages produce separate classifications at the same physical thresholds.
The higher-precision stage certified ConvTransformer seed 303. Seeds
101 and 202 remained inconclusive on the energy tolerance, leaving the
width-16 cohort at one of three confirmed passes.

The wider FCNet had two misses and one inconclusive result at the same
256-update budget. All three wider ConvTransformer seeds remained
inconclusive in the original evaluation. Its six frozen energy means
were $-1.05426t$ to $-1.05413t$ per site, within the energy tolerance as
point estimates. Their intervals extended beyond the tolerance. The
wider ConvTransformer checkpoints will receive the same higher-precision
evaluation as the width-16 cohort.

The higher-precision width-24 cohort passed all three training seeds.
Both new frozen evaluations per seed met the energy, $G_1(4)$, and
$G_1(8)$ thresholds. This certifies the tested 14,665-parameter setting
at 256 updates and 2,048 retained configurations per update. It is the
smallest passing tested width so far. The 6,705-parameter case remains
inconclusive, so it does not supply a lower bound on the required
parameter count. The 256-update terminal checkpoint is the first
certified checkpoint, with earlier updates unverified at this precision.

The cross-phase confirmation reuses the certified BKT training setting
unchanged for $U/t=2$ and $8$. It applies the higher-precision frozen
evaluation from the start. Both phase references require $G_1(4)$ and
$G_1(8)$. The Mott reference at $r=8$ is still strong enough under the
planned signal check, so the same distances serve both phases at $L=16$.

At these fixed training settings, ConvTransformer passed all three SF
and BKT training seeds and missed all three Mott training seeds. The
six frozen Mott $G_1(8)$ means ran from 0.0524 to 0.0717, compared with
the DMRG reference 0.02491 and tolerance 0.00175. The miss persists
despite the higher-precision protocol. Two seeds had frozen Mott energy
estimates close to one another across evaluations but outside the energy
target. The third showed large energy uncertainty. A phase-specific
optimizer calibration will vary learning rate and damping at fixed
width and sampler before the larger-ring VMC runs.

All four held-out seed-707 Mott calibration settings missed after
256 updates. The lowest worst normalized interval error occurred at
learning rate 0.03 and damping 0.03. Its two frozen $G_1(8)$ estimates
were 0.0604 and 0.0754. The learning-rate and damping changes tested here
did not close the long-distance error. The follow-up compares exact
and sampled energy training in the $L=10$ Mott sector.

The $L=16$ follow-up keeps seed 707, SR learning rate 0.03 and damping
0.03, 256 updates, and the controlled proposal and evaluation budgets.
One ConvTransformer arm uses uniform distinct-site particle transfers
on 25% of training proposals and nearest-neighbor proposals otherwise.
Invalid transfers stay at the current occupations. The frozen
evaluator uses the original local proposals. One InvariantConv1D arm
tests the local sampler at nearly matched parameter count. Both are
single-seed diagnostics.

The mixed-proposal run missed, with frozen $G_1(8)$ of 0.0578 and 0.0662
versus 0.0604 and 0.0754 in its local ConvTransformer control. The local
InvariantConv1D run also missed, with frozen $G_1(8)$ of 0.0856 and
0.0796. Both proposal choices for ConvTransformer will receive the same
longer training budget in a controlled seed-707 comparison.

The two 768-update Mott trajectories reproduced their own archived
256-update checkpoints bitwise. The local arm gave frozen $G_1(8)$
of 0.0589 and 0.0552. The mixed arm gave 0.0474 and 0.0518, compared
with the DMRG value 0.02491. Both missed the joint target. The final
single-seed tests vary either damping after update 256 at width 24 or
width alone at fixed damping, with the same mixed proposal and budget.

The corrected Mott diagnostics both missed. The width-24 damping-decay
arm reproduced the fixed-damping mixed weights bitwise at update 256.
At update 768 its frozen $G_1(8)$ estimates were 0.0579 and 0.0694.
At width 32, the fixed-damping estimates were 0.0539 and 0.0587.
Width 32 improved the frozen energy estimates to $-0.48978t$ and
$-0.48926t$ per site, but the joint error was larger than for the
width-24 fixed-damping mixed control. The bounded Mott calibration
stops here with no certified crossing at the tested settings and
budgets. Larger-ring Mott VMC remains outside this pilot.

The $L=10$ Mott exact-energy Adam bridge reached median $1-F=0.01937$
at 256 updates, versus 0.02431 for sampled Adam and $1.38\times10^{-4}$
for the archived direct-fidelity fits. The corresponding terminal
median energies per site were $-0.46813t$ and $-0.46379t$ for the two
energy arms, compared with $-0.49236t$ from ED. The residual at this
budget persists with exact gradients in the same model.

The $L=24$ pilot advances the verified SF and BKT setups while Mott
calibration continues at $L=16$. ConvTransformer width 20 has 13,501
parameters at $L=24$, the closest supported width to the 14,665 tested
at $L=16$. The first size comparison holds the training sampler and SR
settings fixed and evaluates the $L=24$ energy and $G_1(6),G_1(12)$
against verified DMRG references.

At `Nmax=6`, the ConvTransformer parameter count at width $w$ is
$P(L,w)=(L+8)w^2+35w+1$. Its flattened readout alone contributes
$Lw^2$ weights, and full attention also increases the forward work
with $L$ at fixed width. These architectural size dependencies enter
the observed parameter and compute budgets.

At 13,501 parameters and 256 updates, ConvTransformer passed all three
$L=24$ SF seeds. At BKT it passed seed 303, with seeds 101 and 202
inconclusive. The latter cohort leaves the required capacity unresolved
at width 20. Advance SF to $L=32$ at width 20 (16,701 parameters) and
test width 24 at $L=24$ BKT (19,273 parameters) under the fixed training
and evaluation protocol.

The first $L=32$ SF cohort gave one pass (seed 101), one energy miss
(seed 303), and one inconclusive result (seed 202). For seed 202,
both $G_1(16)$ means, 0.70577 and 0.70430, are below the upper
tolerance near 0.71412, while the simultaneous upper bounds were
0.72081 and 0.71663. The other required intervals passed. The
precision follow-up remeasures only seed 202, keeping both other
statuses fixed. A pass requires both fresh independent ensembles to
meet the original criterion. The original intervals remain archived.

Both fresh seed-202 evaluations passed for $L=32$ SF. The $G_1(16)$
upper bounds were 0.70146 and 0.70389. The checkpoint passed energy
and $G_1(8)$ again, and the final width-20, 256-update cohort met the
two-of-three rule. Seeds 101 and 202 passed and seed 303 missed.
The $L=48$ SF size test keeps the width and training recipe fixed, so
the flattened readout raises total allocated parameters to 23,101.
Its two independent frozen evaluations per checkpoint increase
burn-in to 6,144 proposals per chain, which maintains the 128 lattice
sweeps used at $L=32$ SF.

At $L=48$ SF, the width-20 cohort missed the joint criterion on all
three seeds at 256 updates. All six energy intervals lay outside
the tolerance, with means between $-1.34183t$ and $-1.33921t$ per
site versus the verified DMRG value $-1.34439470t$. Seed 202 had the
smallest energy discrepancy across the two evaluations. Its
single-seed horizon diagnostic repeats the original settings at 512
updates, audits the step-0 and step-256 tensor prefixes, and scores
the terminal state with two independent frozen evaluations.

The horizon replay matched both archived tensor sets bitwise and
missed at update 512. Its two frozen means, $-1.34047t$ and
$-1.34090t$ per site, were farther from DMRG than the same seed's
update-256 means, $-1.34175t$ and $-1.34183t$. The energy ESS dropped
from about 24,000 to 2,839 and 5,534 under the same frozen settings.
The longer horizon remains a separate single-seed diagnostic. The
largest certified SF cohort size in this pilot is $L=32$.

The $L=24$ BKT width-24 cohort initially yielded three inconclusive
results. All six $G_1(12)$ means, 0.58715–0.59188, lie within the
allowed range around the DMRG reference 0.56605. All six upper
interval bounds extend past the upper tolerance near 0.59485.
Some energy intervals also overlap their threshold. A fresh frozen
stage uses two independent ensembles per checkpoint and classifies
all three width-24 seeds together with the same rule. The new
intervals use only the fresh data.

The width-20 BKT horizon diagnostic reproduced seed 202's archived
256-update weights bitwise. At update 512 both frozen energy and
$G_1(6)$ intervals pass. The first $G_1(12)$ interval passes and the
second overlaps the tolerance. The terminal checkpoint remains
inconclusive under that first frozen stage. Its precision follow-up
is reported independently from the width-24 cohort.

The stride smoke reproduces the previous stride-one output bitwise
and checks stride eight against the exact subsequence of the same
proposal trajectory. Final walkers and RNG state match, and local
estimators are measured only at retained states. Each fresh BKT
evaluation retains 4,096 snapshots on each of 128 chains, one
snapshot per eight proposal steps, after 2,048 burn-in proposals
per chain. The SF follow-up uses 4,096 burn-in proposals. The new
evaluations run four times as many measurement proposals as the first
stage and retain half as many snapshots. Blocks of 32, 64, and 128
retained steps correspond to 256, 512, and 1,024 proposal steps.
Compare the two stages by ESS and runtime after both finish.

The fresh $L=24$ BKT width-24 stage certified seed 101, left seed
202 inconclusive on its energy interval, and found an energy miss
for seed 303. The energy upper interval for one seed-202 evaluation
exceeded the allowed boundary by about $6\times10^{-6}t$ per site.
Both fresh width-20 seed-202 evaluations at update 512 passed the
joint test. Their upper $G_1(12)$ interval bounds were 0.59010 and
0.59008. This resolved the exploratory seed before the parallel
cohort follow-up.

The completed width-20, 512-update cohort passed all three $L=24$
BKT training seeds. For each seed, all 18 initialization and
update-256 tensors were bitwise equal to the original fit. This
certifies the tested 13,501-parameter setting with the longer horizon.
The original width-20 cohort at 256 updates had one pass and two
inconclusive results, and width 24 at 256 updates had one pass, one
miss, and one inconclusive result after the fresh precision stage.
The $L=32$ BKT size test retains width 20 and the 512-update training
recipe, raising allocated capacity to 16,701 parameters.

The first $L=32$ BKT terminal stage returned two inconclusive seeds
and one formal miss under the interval classifier. Seed 101 had
overlapping energy intervals and one overlapping $G_1(16)$
interval. Seed 202 had one overlapping $G_1(16)$ interval, with its
upper bound about $10^{-5}$ above tolerance. Both seeds had point
estimates within the joint tolerances. Their final precision check
uses two fresh local-kernel evaluations per checkpoint, with 128
chains, 8,192 burn-in proposals, and 6,144 retained steps at stride
16. The original evaluations stay archived.

The final stride-16 stage certified seed 202 in both fresh
evaluations. For seed 101, both energy and $G_1(8)$ intervals passed,
but one upper $G_1(16)$ interval edge was 0.55685 against the limit
near 0.55641. The local width-20 cohort therefore has one confirmed
pass, one inconclusive seed, and one formal miss with unresolved
equilibrium. No $L=48$ BKT cohort was promoted at this setting.

The two seed-303 ensembles showed nonstationary energy traces. Their
split-half energy means shifted from $-0.78795t$ to $-0.71434t$ and
from $-0.77426t$ to $-0.70813t$ per site. Chain means included groups
near $-1.048t$ and $-0.47t$, and the energy ESS estimates were 181
and 185. The formal energy-miss output stands as a description of
the interval calculation; the split-chain drift prevents certification
of an equilibrium energy. The separate mixed-proposal assessment
holds the frozen weights fixed and tests sensitivity to the proposal
kernel and the walkers' starting configurations.

The bounded diagnostic recovered valid Fock occupations in both
bands. Independent enumeration agreed with the batched local energy
within $6\times10^{-7}t$ per site on the eight anchors. The sampled
high-energy anchors had onsite energies of $1.23$–$1.43t$ per site,
compared with $0.51$–$0.61t$ for the low-energy anchors. Their frozen
log amplitudes overlapped and sometimes exceeded those of the
lower-energy anchors. In the last quarter of the local balanced-start
runs, the low- and high-start energy means were $-0.919t$ and $-0.552t$
per site. The corresponding means with the mixed kernel were
$-0.518t$ and $-0.528t$. The mixed-kernel interval for the difference
was $[-0.129,0.148]t$ per site, and one group's last quarter shifted
by $0.029t$ per site. The diagnostic confirms the local-energy
estimators on these states and shows access to the high-energy
configurations with both kernels. The equilibrium energy remains
unresolved at this budget.

The separate seed-303 mixed-training control used the same
initialization, verified bitwise across all 18 tensors, and the same
512-update budget. Only the proposal kernel changed. On the
resulting checkpoint, all eight archived anchors had independently
verified local energies. The previously high-energy anchors now had
centered log amplitudes from $-14.53$ to $-10.25$, compared with
$+11.84$ to $+13.11$ for the low-energy anchors. In the short
matched-start test, the last-quarter energy means of both groups
were near $-1.049t$ per site under either frozen kernel. The
short test still leaves equilibrium unresolved under its tail
interval and drift rule. These anchor results and the full
ordinary frozen evaluations belong to the separate mixed-training
diagnostic.

Both ordinary frozen evaluations of the mixed-trained checkpoint
missed energy and $G_1(16)$. The energy means were $-1.04825t$ and
$-1.04828t$ per site against $-1.05128t$ from DMRG. Their energy ESS
estimates were 13,336 and 16,513, and the absolute split-half shifts
were at most $3.46\times10^{-4}t$ per site. The observed drift was
much smaller than with local training from the same initialization.
This one-seed control documents improved sampling stability and
insufficient terminal accuracy at the tested training budget.

The width-24 stride-8 $G_1(12)$ ESS ranged from about 17,300 to
24,000, compared with 4,300 to 5,800 for the original measurements.
The new evaluations took 12m39s–13m42s each on Slurm. The original
two-evaluation tasks took about 55 minutes each. The settings change
the proposal path as well as the measurement cadence, so this
compares the cost and precision of the two evaluation schedules.

The two-point ring estimate $K_{\rm eff}=\pi^2[F(L/2)-F(L/4)]/
\log\sqrt{2}$ compares the same finite-size window for both methods.
The VMC trace $F(\ell)$ averages the second moment about $\ell$ over
all windows of length $\ell$. The DMRG reference averages connected
variances over the same windows. At uniform mean density these
definitions agree. Otherwise, the VMC trace includes the spatial
mean of the squared deviation of the window means from $\ell$.
Estimate its uncertainty using the paired per-snapshot difference
within each chain and the original time blocks, and expand each
signed interval by the DMRG numerical margin. At $L=16,24$, DMRG
gives 2.18466 and 2.16745, respectively. The six $L=24$ width-20
evaluations at update 512 yielded signed VMC differences of
0.140–0.306. Each pointwise 95% interval lay above zero after the
DMRG margin, with the closest lower bound at 0.017. At $L=24$ and
width 24 at update 256 the range was 0.271–0.316. At $L=16$ and
width 24 at update 256 it was 0.147–0.243, with four intervals
above zero and two including zero. These are finite-size block-variance
diagnostics alongside the prespecified energy and $G_1$ gate.

The matched-setting extension to $L=32$ uses the four final
local-kernel evaluations of seeds 101 and 202. The two-point DMRG
estimate is 2.15814, with a numerical margin of $1.40\times10^{-4}$.
The VMC estimates exceed it by 0.281–0.417, with all four pointwise
intervals above zero. The $L=24$ width-20 cohort uses the same
training width and horizon, with a shorter evaluation schedule and
one additional seed. Its bias range overlaps the $L=32$ range.
The comparison documents positive matched-window errors at both
lengths without determining their size dependence.

The near-matched parameter comparison at $L=16$ BKT tested
InvariantConv1D width 66 (14,653 parameters) with the same SR and
evaluation settings as ConvTransformer width 24 (14,665 parameters).
All three InvariantConv1D seeds missed the joint criterion. Its six
frozen energies per site ranged from $-1.05332t$ to $-1.05318t$ and
$G_1(8)$ ranged from 0.658 to 0.668. The comparison controls the exposed
settings and number of parameters, and the two models have different
per-amplitude compute costs and receptive fields.

The FCNet width-82 extension reproduced seed 101's archived weights
bitwise at update 256. The trailing 32-update sampled energy means at
updates 256, 512, and 768 were $-1.05148t$, $-1.05254t$, and $-1.05317t$
per site. At update 768, the two frozen evaluations gave $-1.05308t$ and
$-1.05310t$ per site. Both remain outside the frozen energy tolerance
under the joint test. This single-seed control documents improvement
with training budget and a miss at the tested endpoint.

The DMRG cap-256 and cap-384 reference pairs are ready for all three
phases at $L=24,48$. The largest reference energy margin is
$1.15\times10^{-6}t$ per site. At $L=48$ in the superfluid, the cap-384
run converged and the cap-256 check passed comparisons between 28 and
56 sweeps. The reference pair differs by $8.53\times10^{-7}t$ per site
and at most $3.34\times10^{-5}$ across the $G_1$ profile. The ten
lower-cap stability checks resolved the brackets at both added sizes.
Two bisections tightened the brackets before the new $L=64$ checks.

| $L$ | SF bracket | BKT bracket | Mott bracket |
| ---: | ---: | ---: | ---: |
| 16 | $20<\chi_\star\le24$ | $20<\chi_\star\le24$ | $20<\chi_\star\le24$ |
| 24 | $24<\chi_\star\le28$ | $28<\chi_\star\le32$ | $24<\chi_\star\le28$ |
| 32 | $28<\chi_\star\le32$ | $28<\chi_\star\le32$ | $24<\chi_\star\le28$ |
| 48 | $32<\chi_\star\le40$ | $32<\chi_\star\le40$ | $20<\chi_\star\le24$ |
| 64 | $32<\chi_\star\le40$ | $40<\chi_\star\le44$ | $16<\chi_\star\le24$ |

Both gapless cases show an increase across the measured lengths.
Their brackets differ at $L=24$ within the four fit sizes. Mott stays
bounded by 28 over the four fit sizes and varies
nonmonotonically on this grid. At cap 24 the Mott energy error stays
well inside tolerance, and $G_1$ sets the threshold; at $L=48$ the
binding $G_1(8)$ error is about 99.3% of its tolerance. A pure power law
through these four sizes is feasible for SF with slope 0.262–0.631
and BKT with slope 0.380–0.464. The intervals overlap, and omitting
$L=16$ brings the lower limit of the BKT slope to zero. The intervals
are feasibility bounds for this grid and physical target. A pure
monotonic power law is incompatible with the four Mott brackets.

The fit recorded $L=64$ predictions of 34.50–47.96 for SF and
40.65–44.14 for BKT before the new lower-cap submissions. Saturation
immediately after $L=48$ would keep either gapless threshold in
$(32,40]$. The earlier exploratory report had already revealed passing
upper caps at $L=64$, so the new lower-cap test is a partially observed
extension check.

The $L=64$ same-cap checks resolved the gapless brackets. At cap 40,
the binding energy error was 0.950 times tolerance for SF and 1.116
times tolerance for BKT, including the numerical checks. BKT passed
at cap 44 with normalized energy error 0.881. Mott passed at cap 24
with a binding $G_1(8)$ error 0.874 times tolerance. Both gapless
brackets overlap the recorded power-law predictions. Only SF overlaps
the immediate-plateau prediction from $L=48$. The finite-size split
is compatible with shared asymptotic exponents given the overlapping
fit-size slope intervals.

The V100S validation jobs reached one hour pending on priority near
21:09 and 21:15 Eastern on November 25. Dry runs with shorter requests
on eligible public and condo GPU partitions gave later estimates. The
earliest alternate estimate at the second check was 01:10 Eastern on
`ai-tenn-debug`, compared with 23:54 and 00:20 for the submitted jobs.
The jobs retained their `campus-gpu-large` positions while CPU work
continued in parallel.
At the third queue check an A40 slot opened earlier. The worker held
the two accepted replacements, cancelled the pending V100S copies,
then released both A40 jobs. Slurm placed them on `ilpa1209`.

The A40 checks passed. The attention Jacobian differed from individual
sample gradients by at most $2.98\times10^{-7}$. On a single A40, all
six profiling arms completed from matched initial weights at $L=16$
BKT and width 24. The medians below use updates 5 through 32.

| Retained per update | Adam s/update | SR s/update | SR peak GPU memory (GiB) |
| ---: | ---: | ---: | ---: |
| 512 | 0.185 | 0.331 | 0.197 |
| 2,048 | 0.432 | 1.214 | 0.596 |
| 8,192 | 1.667 | 8.061 | 2.459 |

At 8,192 samples, SR spent about 4.35 seconds per steady update on its
dense solve. These profiles measure hardware cost per update. The short
training horizon provides timing calibration for a fixed-time sample
comparison.

The planned-time grid targets about 310 steady A40 update-seconds
for each fixed update cap. At batches 512, 2,048, and 8,192, the SR
caps are 936, 256, and 38 updates. The Adam control uses 718 updates
at batch 2,048. Run three training seeds per arm and apply the same
independent frozen physics test to each terminal checkpoint. Log
actual update time, optimizer operations, and evaluation time to
show how closely the observed costs match the nominal budget.

| Optimizer and batch | Updates | Retained samples per seed | Actual A40 update seconds | Pass / miss / inconclusive |
| --- | ---: | ---: | ---: | ---: |
| SR, 512 | 936 | 479,232 | 315–328 | 2 / 1 / 0 |
| SR, 2,048 | 256 | 524,288 | 316–318 | 2 / 0 / 1 |
| SR, 8,192 | 38 | 311,296 | 308–311 | 0 / 0 / 3 |
| Adam, 2,048 | 718 | 1,470,464 | 322–332 | 0 / 3 / 0 |

The three SR arms used about $7.25\times10^{12}$,
$3.22\times10^{13}$, and $8.18\times10^{13}$ estimated solve FLOPs
per seed, respectively. The report records sampler-forward estimates
and Jacobian work alongside the solves. The 2,048-sample SR setting
remains the default because its CPU cohort passed all three seeds and
its A40 cohort passed two without a certified miss. The 512-sample
arm is a second verified setting at similar A40 runtime. The
8,192-sample arm remains inconclusive at its shorter update cap.

## Repository closeout

Validation job 6669553 checked the Python entry points, DMRG manifests,
and Slurm script syntax, then passed the CPU SR, attention Jacobian,
mixed proposal, and retained-stride smoke checks. Job 6669575 passed all
four existing 1D VMC regression tests on CPU. Evidence export job
6669573 recorded the final bracket and cohort data with source report
names, SHA-256 hashes, and originating job IDs. The local exports are
`results/pilot-summary.json` and `results/mps-brackets.pdf` inside the study's
Git-ignored results directory.

## December 1 follow-up submissions

These jobs use `acf-utk0011` on `short` with the `short` QoS and the
archived CPU environment. Training and frozen evaluations use Cascade
Lake nodes to match the pilot. The job logs are at the archive root
unless indicated otherwise. Reports depend on successful upstream jobs.

| Arm | Training or smoke | Frozen evaluations | Report |
| --- | --- | --- | --- |
| $L=10$ Mott one-update smoke, seed 101 | 6707924 | Full-sector scores in the bridge | Bridge result |
| $L=10$ Mott warm start, three paired seeds | 6707978 | Included in 6707978 | 6707981 |
| $L=10$ Mott eight-update Adam diagnostics, seed 101, learning rates $3\times10^{-4}$ and $10^{-4}$ | 6707979 and 6707980 | Full-sector scores in the bridge | Bridge results |
| $L=32$ BKT local proposals with 64 burn-in steps per update, seed 303 | 6707966 | 6707968 | 6707971 |
| $L=32$ BKT 10% nonlocal proposals with 32 burn-in steps per update, seed 303 | 6707965 | 6707972 | 6707977 |
| $L=48$ superfluid width 24, three matched seeds | 6707967 | 6707973 | 6707976 |

The Mott launcher (`ed-mott-warm-start.sbatch`) writes into
`mott-warm-start/`. Its smoke completed in 2m 54s with Slurm exit code
`0:0`. Both arms started from the supervised checkpoint with exact
infidelity $6.22\times10^{-5}$. After one Adam update at learning rate
$0.003$, exact infidelity was $0.0181$ for the sampled-gradient arm and
$0.2386$ for the exact-gradient arm. The two shorter, lower-rate jobs
score each update so the initial transient can be distinguished from the
256-update endpoint in the matched experiment.

Both lower-rate jobs completed in 1m 39s with exit code `0:0`. At
$10^{-4}$, all eight exact-gradient scores had infidelity below
$10^{-3}$, ending at $1.91\times10^{-4}$. The sampled arm exceeded that
gate by update five and ended at $2.25\times10^{-3}$. At $3\times10^{-4}$,
the exact and sampled arms ended at $1.22\times10^{-3}$ and
$1.71\times10^{-2}$, respectively. These are seed-101 diagnostics.

The gapless launcher (`vmc-gapless-followup.sbatch`) writes into
`gapless-followup/`. The BKT arms change one training setting each
against array 6667650 and use the same two frozen local-kernel
evaluations with stride 16. Seed 303 is a diagnostic selected from the
pilot. A promising arm requires three fresh training seeds to qualify.
The superfluid arm changes only width against array 6667583 and uses
the same 256 updates and frozen evaluation protocol. The reporter (`vmc_gapless_report.py`)
records target comparisons, effective sample sizes, blocking curves,
and split-chain means for the equilibrium review.
Preflight job 6708001 completed with exit code `0:0`, verifying the three
superfluid control configurations, both BKT control configurations and
their bitwise step-zero weights, and the Mott smoke checkpoint provenance.

## December 2 convolution campaign

The three families are FCNet, legacy Conv1DNet, and DihedralConv1D.
DihedralConv1D shares circular convolution weights across reflection
orientations, mixes those orientations in the hidden layers, and pools
over orientations and sites. Dilations 1, 2, and 4 give a receptive field
of 15 sites before wraparound. The [compute-node smoke](dihedral_conv_smoke.py)
checked the feature action, scalar invariance, gradients and SR Jacobian
for every rotation and reflection at $L=7,8,16$. Job 6710059 passed those
checks and a two-update ED training smoke with Slurm exit code `0:0`.

The campaign launcher (`convolution-campaign.sbatch`) uses the archived
ED gates for FCNet and Conv1DNet. The new model runs the existing ED
screen at $L=8$ and advances to $L=10$ only on a pass. Both ED gates
require median infidelity at most $10^{-3}$ in each of the three phases.
The $L=16$ VMC comparison matches approximately 15,000 trainable
parameters. FCNet has 15,055 at width 78, Conv1DNet has 15,121 at width
30, and DihedralConv1D has 14,723 at width 34. Estimated forward FLOPs
per amplitude are 29,796, 49,020, and 934,660 respectively. The matched
parameter and update budgets therefore come with different compute
costs, which the report records.

The four SR calibration settings per model cross learning rates 0.015
and 0.03 with damping 0.01 and 0.03. All use 128 updates at BKT on seed
707. Each qualified family then uses its own selected setting for three
256-update training seeds in each of the superfluid and BKT phases.
The superfluid uses the setting selected at BKT. Two independent
frozen evaluations per seed compare energy and $G_1(4),G_1(8)$ against
the existing DMRG references. The report (`convolution_campaign.py`)
includes parameter and compute accounting, target intervals, effective
sample sizes, and chain diagnostics. Review equilibration before
certifying a crossing or promoting a model to $L=24$.

All jobs use `acf-utk0011` and Cascade Lake CPU nodes. Most training
uses `short`; the $L=10$ ED stages and frozen evaluations use `campus`.
The longest dependency path requests about 12 hours of cumulative
wall-time limits. Queue waits can extend elapsed time. Run outputs
are under `convolution-20261202/` inside the pilot archive. Slurm logs
and `bhnqs-conv-report-6710091.json` are at the archive root.

| Stage | Slurm IDs |
| --- | --- |
| Final model smoke | 6710059 |
| Dihedral ED $L=8$ tuning, confirmation, report | 6710061, 6710062, 6710066 |
| Dihedral ED $L=10$ tuning, confirmation, report | 6710068, 6710069, 6710070 |
| FCNet and Conv1DNet BKT SR calibration | 6710060 |
| FCNet and Conv1DNet $L=16$ SF and BKT training | 6710064, 6710063 |
| FCNet and Conv1DNet $L=16$ SF and BKT frozen evaluations | 6710067, 6710065 |
| Gated dihedral BKT SR calibration | 6710071 |
| Gated dihedral $L=16$ SF and BKT training | 6710072, 6710073 |
| Gated dihedral $L=16$ SF and BKT frozen evaluations | 6710090, 6710089 |
| Aggregate report | 6710091 |

The eight baseline SR calibration tasks and all twelve baseline VMC
training tasks completed with exit code `0:0`. FCNet selected learning
rate 0.015 and Conv1DNet selected 0.03, both with SR damping 0.01.
Once the baseline frozen evaluations became eligible, `campus` reported
`Priority` with no start estimate. Both evaluation arrays (6710065 and
6710067) moved to `short`, retaining their job IDs and dependencies.
All 24 frozen evaluations and interim report job 6710142 completed
with exit code `0:0`. The report `bhnqs-conv-baseline-review-6710142.json`
records conditional target counts of 3/3 superfluid and 2/3 BKT passes
for Conv1DNet, with one unresolved BKT seed. FCNet missed in all three
seeds of both phases. Each pass satisfies both frozen evaluation
intervals under the reference margins.
Audit job 6710163 completed with exit code `0:0` and verified all 24
configurations, checkpoint digests, chain budgets, and seed pairings.
The passing Conv1DNet evaluations had energy effective sample sizes
above 125,000 and absolute split-half energy shifts below $8\times10^{-5}t$.
The interim review therefore certifies plain Conv1DNet at $L=16$ for
the tested superfluid and BKT settings.

DihedralConv1D passed its $L=8$ ED gate. All nine confirmation tasks
and report job 6710066 completed with exit code `0:0`. Median exact
infidelities were $2.45\times10^{-5}$ (SF), $4.59\times10^{-5}$ (BKT),
and $7.11\times10^{-5}$ (Mott). The $L=10$ tuning array became eligible
and reported `Priority` with no campus start estimate. The three $L=10$
jobs 6710068–6710070 moved to `short` with their dependencies preserved.

All $L=10$ ED tasks and report 6710070 completed with exit code `0:0`.
DihedralConv1D passed all three phases with median infidelities
$8.00\times10^{-5}$ (SF), $1.21\times10^{-4}$ (BKT), and
$4.07\times10^{-4}$ (Mott). At $L=16$ superfluid, the dihedral model
passed all three seeds at 14,723 parameters. Energy ESS exceeded
150,000 in all six frozen evaluations and the maximum absolute
split-half energy shift was below $4.5\times10^{-5}t$.

Dihedral BKT training seed 303 (6710073_8) failed at update 5 after
non-finite sampled wavefunction or energy values. Seeds 101 and 202
completed. The original array-wide dependency cancelled all BKT frozen
evaluations in 6710089, and report 6710091 closed with the BKT cell
incomplete. Recovery array 6713554 runs the four original evaluation
tasks for the two completed checkpoints. Report 6713555 follows it.
The launcher now logs and skips a seed without a complete training
result so an `afterany` evaluation dependency can preserve the valid
checkpoints. Slurm tasks 6713581_16 and 6713581_17 verified that behavior.

The separate seed-303 stability diagnostic, 6713609, kept the original
learning rate 0.03 and sampler settings and increased the SR ridge from
0.01 to 0.03. The first SR direction norm fell from 61.64 to 20.99. All
64 updates completed with exit code `0:0` in 3m 23s. The diagnostic
checks stability only. The original cohort retains the numerical failure
and the diagnostic checkpoint has no frozen accuracy evaluation.

All four recovery tasks and report 6713555 completed with exit code
`0:0`. Both evaluations for each of seeds 101 and 202 passed the energy,
$G_1(4)$, and $G_1(8)$ targets. Energy ESS was 131,447–162,458, and the
largest absolute split-half energy shift was $6.27\times10^{-5}t$.
This gives two passing seeds out of the three attempted under the
original protocol. The original seed-303 numerical failure remains
visible as the missing training artifact in
`bhnqs-conv-recovered-report-6713555.json`.

## Capacity sweep with a one-million-parameter ceiling

The VMC sweep caps each of FCNet, Conv1DNet, and DihedralConv1D at
1,000,000 trainable parameters. The archived small-ring ED qualification
remains the entry gate. Model-specific width grids use exact parameter
counts, and the two frozen-evaluation physical targets remain fixed.

Slurm job 6717201 requests one CUDA GPU for a dihedral equivariance,
SR Jacobian, and 12-update training smoke. At submission, the scheduler
listed `Priority`. CPU work proceeds during that wait.

The four-task $L=10$ deep-Mott diagnostic 6717202 compares warm-start
sampled Adam with 512, 2,048, and 8,192 configurations per update by
varying walkers. It holds the ED checkpoint, learning rate ($10^{-4}$),
and per-chain settings fixed. A paired exact-gradient arm uses the same
warm start. The random-start 512-sample arm uses the earlier bridge
learning rate (0.003) for both optimizers. All four tasks target 64
updates and score fidelity, energy, and $G_1$ against sparse ED.
Report job 6717207 aggregates the independent arms after the array.

Plan job 6717224 validated the exact widths, ED qualification files,
reference hashes, and planned SR workspace for thirteen points. The
gapless points use 256 updates, the prior family-specific learning rates
and ridge 0.01, and 32 or 48 burn-in moves at $L=16$ or $L=24$,
respectively. The larger FCNet points use diagnostic seed 707. The Mott
point uses one seed, 512 updates, ridge 0.03, and 10% nonlocal proposals.
Each task reserves CPU resources for its fit and two independent frozen
evaluations. The reporter runs even when a seed fails and retains
separate fit and evaluation records.

| Model and point | Phase | Fit/evaluation array | Report |
| --- | --- | --- | --- |
| Conv1DNet, $L=16$, 8,273 parameters | SF / BKT | 6717225 / 6717230 | 6717239 / 6717246 |
| DihedralConv1D, $L=16$, 8,126 parameters | SF / BKT | 6717236 / 6717226 | 6717250 / 6717237 |
| Conv1DNet, $L=24$, 14,401 parameters | SF / BKT | 6717227 / 6717234 | 6717240 / 6717248 |
| DihedralConv1D, $L=24$, 14,723 parameters | SF / BKT | 6717229 / 6717228 | 6717242 / 6717241 |
| FCNet, $L=16$, 59,947 parameters | SF / BKT | 6717232 / 6717238 | 6717243 / 6717249 |
| FCNet, $L=16$, 240,237 parameters | SF / BKT | 6717231 / 6717233 | 6717244 / 6717245 |
| DihedralConv1D, $L=16$, 14,723 parameters | Mott | 6717235 | 6717247 |

Several dihedral fits failed in the first few updates with non-finite
wavefunction or energy values. These are numerical failures and do not
establish a failing capacity threshold. Plan 6717269 and array tasks
6717270–6717277 compare two conservative SR settings on held-out seed
707 in the affected cells: learning rate 0.015 with ridge 0.03, and
learning rate 0.01 with ridge 0.1. Each runs 64 updates with inexpensive
frozen checks. Report 6717278 collects these diagnostic points separately
from full cohorts.

Combined fit/evaluation jobs exposed a C++ runtime conflict after Torch
was imported for fitting. The launcher now uses a fresh Python process
for each stage. Evaluation-only retries preserve the original task
record and reuse completed checkpoints. The recovered reports show that
plain Conv1D clears the $L=16$ targets at 8,273 parameters (SF 3/3,
BKT 2/3) and $L=24$ superfluid at 14,401 parameters (3/3). At the same
$L=24$ budget, BKT had one pass and two unresolved seeds. Follow-up
arrays test 4,000 parameters at $L=16$ (6717379 and 6717400), 24,000 at
$L=24$ BKT (6717403), 8,000 at $L=24$ SF (6717432), and 15,000 at
$L=32$ SF (6717435). The longer dihedral trials using the milder SR
setting run as 6717410, 6717413, and 6717416. A separate $L=16$ Mott
diagnostic uses that setting and 128 burn-in proposals per update
(6717419).

CUDA smoke 6717201 passed symmetry and Jacobian checks and completed
12 training updates on a Tesla V100S. It took 718 sampling/update
seconds for those 12 updates. The queued CPU grid remains the main
source for comparable measurements at the current widths.

All four deep-Mott diagnostic arms and report 6717207 completed.
Warm-start exact Adam stayed within the ED fidelity, energy and
correlation targets after 64 updates. The three sampled arms missed
at their endpoints. Fixed-checkpoint gradient array 6717317 compared
the same sparse local energies and gradient formula under IID draws
and local MCMC. At 8,192 retained samples, gradient cosines with the
exact force were 0.991–0.999 for IID, −0.664 to −0.604 after 32 burn-in
proposals, and 0.639–0.920 after 512. The long burn-in reduced the
discrepancy in all three replicates. Training diagnostic 6717367 added
512 initial proposals per walker and kept the 32 per-update proposals.
Its 512- and 8,192-sample arms met the exact-score targets at update
64 on seed 101. Array 6717445 tests the smaller batch with three fresh
sampling streams and the corresponding ED checkpoints.

All three runs in 6717445 met the ED score targets at update 64. This
measures stability from ED initialization on a small ring. It leaves
random-start Mott VMC at larger sizes open. Arrays 6717487 and 6717490
compare a passing $L=16$ BKT checkpoint with fresh initialization at
the Mott coupling. They use identical SR, 512 initial burn-in moves,
128 burn-in moves per update, and 10% nonlocal proposals. The transfer
loads weights only. The target coupling, optimizer and sampler stream
belong to the new run, and the source checkpoint hash is recorded.

The initial 999,697-parameter FCNet GPU smoke (6717458) ran out of
memory on a whole-Jacobian finite-value check. Chunking that check
preserves the ridge solve while limiting temporaries. V100S retry
6717500 passed the SR checks and completed eight updates at 16.83 GB
peak Torch memory. CPU regression 6717516 also passed. GPU arrays
6717518 and 6717521 test seed 707 at this near-cap size for SF and BKT.

The 256-update plain Conv1D result at $L=16$ has a BKT bracket of
$(1{,}841,3{,}961]$ parameters and a passing SF point at 1,841.
The $L=24$ SF model passed at 8,209 parameters. At $L=24$ BKT, the
14,401- and 23,809-parameter cohorts remain unresolved after 256
updates. New points are 6717529 ($L=16$ SF at roughly 1,000), 6717532
($L=24$ SF at roughly 4,000), and 6717535 ($L=24$ BKT at 14,401 with
512 updates and a longer proposal span in the frozen evaluations).

The summary job 6717549 wrote an initial tested-capacity plot and JSON
under `capacity-20261202/summary-initial/`. It preserves unresolved and
single-seed points alongside conditional three-seed brackets. Later
report 6717530 lowers the plain-Conv1D $L=16$ superfluid passing point
to 953 parameters. At $L=32$ SF, report 6717436 records two physical
energy misses and one pass at 14,617 parameters. Arrays 6717579 and
6717582 test the lower $L=16$ and upper $L=32$ SF points, respectively.

Report 6717736 summarizes three plain-Conv1D superfluid brackets at
the 256-update training horizon. They are $(353,721]$ at $L=16$,
$(3{,}745,5{,}761]$ at $L=24$, and $(14{,}617,29{,}521]$ at $L=32$.
The plot and data are in `capacity-20261202/summary-sf-three-sizes/`.
The narrower $L=32$ and first $L=48$ points run as 6717730 and 6717733.
For BKT, the 1,841-parameter $L=16$ point switched from one pass at
256 updates to two passes at 512 (6717691). The 8,209-parameter
$L=24$ point reached two passes at 512 (6717694). Shorter and longer
training budgets are logged as separate protocols.

The milder dihedral SR recipe passed all three $L=16$ seeds in both
gapless phases at 8,126 parameters, and all three SF seeds at 3,894.
The $L=24$ dihedral SF model passed at 14,723. Lower dihedral capacity
and an $L=32$ SF point are in flight (6717844, 6717658, 6717675,
6717678). FCNet's 999,697-parameter SF probe missed the energy target
on seed 707. The BKT probe retained a V100S request and could use
either `campus-gpu` or `campus-gpu-large`.

Direct weight transfer to Mott improved the early physical estimates.
In its first frozen evaluation at $L=16$, energy fell within tolerance
and $G_1(8)$ remained high (interval 0.03658–0.04173 against 0.02491).
Continuation job 6717804 starts from the same passed BKT checkpoint and
trains 64 updates at $U/t=5$, 64 at 6.5, and 256 at 8. Each jump adds
512 burn-in proposals per walker, tracked separately. The target
Hamiltonian is recorded on the terminal checkpoint.

The plain Conv1D 256-update SF bracket at $L=32$ tightened to
$(14{,}617,20{,}601]$ (report 6717731). At $L=48$, all three seeds
at 59,641 parameters missed the energy target at 256 updates
(6717734). Arrays 6718120 and 6718127 test increased capacity at 256
and increased training time at 59,641, respectively.

At 512 updates, the plain Conv1D BKT bracket is $(953,1{,}841]$
at $L=16$ (6717691, 6717763). The 953-parameter cohort had two physical
misses and one numerical failure. At $L=24$, 5,761 parameters pass
(6718020). Two of the three 3,745-parameter seeds exceeded the split-half
drift tolerance in their frozen energy evaluations (6717837).
Their checkpoints can be reevaluated to establish the lower endpoint.
At $L=32$, 14,617 and 29,521 parameters both miss (6717697, 6717937).
Array 6718175 tests the next higher point.

At $L=16$, the 969- and 2,029-parameter dihedral models passed all seeds
in SF and BKT at 256 updates with the milder SR recipe
(6718073, 6718093, 6717845, 6717927).
The $L=24$ SF point at 8,126 parameters passed all three seeds (6717676).
At $L=24$ BKT, the 14,723-parameter dihedral frozen evaluations leave
three seeds unresolved after 256 updates. Array 6718043 reevaluates
the two checkpoints nearest the $G_1(12)$ target with independent,
longer sampler runs.

FCNet's single-seed 999,697-parameter runs missed at 256 updates
in both $L=16$ gapless phases (6717519, 6717522). The 59,947-parameter
SF probes at 512 updates also missed at both learning rates tested
(6717714, 6717717). These runs establish the best tested coverage and
give no conditional three-seed FCNet bracket. The plain Conv1D
15,121-parameter cold-start Mott probe at $L=16$ missed (6718065).
Arrays 6718061 and 6718146 test a higher capacity with dihedral and
fully connected networks, respectively.

The cohort figure from job 6718215 uses separate pages for the 256-
and 512-update budgets and retains an overview of all observations.
It is in `capacity-20261202/summary-fixed-update-budgets/`.
For the $L=24$ BKT checkpoint pair flagged for drift, array 6718221
uses four fresh streams at 49,152 burn-in proposals per chain and
8,192 retained steps, keeping the original proposal stride.

Slurm audit 6718195 compared training energy traces with frozen
measurements. On $L=16$ SF, the 60,000-, 240,000-, and near-million-
parameter FCNet seed-707 measurements had comparable energy after
256 updates. The best 59,947-parameter trial improved after 512
updates but still missed by about 0.0014–0.0017 in the two frozen
energy means, against a tolerance of 0.001.
Arrays 6718206 and 6718209 continue that checkpoint on V100S with
256 walkers × 8 retained steps and 1,024 walkers × 2 retained steps.
They keep 2,048 configurations per SR update, and the latter arm
spends more proposals on per-update walker burn-in.
Arrays 6718234 and 6718237 repeat the walker-layout comparison on CPU
from the staged 14,723-parameter dihedral Mott checkpoint,
using the same proposal mix and optimizer in both arms.

The 59,947-parameter FCNet continuation with 256 walkers passed both
SF frozen evaluations on seed 707 after 512 additional updates
(6718207). Energy error intervals were 0.00045–0.00067 and
0.00055–0.00075. The three-seed 1,024-update cold-start SF cohort
trains on V100S in array 6718370. CPU evaluation array 6718371
runs after the GPU training jobs release their allocations.
The corresponding BKT probe uses seed 707 (6718374, 6718375).

The 14,723-parameter dihedral BKT point at $L=24$ passes at 256
updates after more precise frozen evaluations of seeds 202 and 303
(6718044). The original evaluation of seed 101 remains unresolved.
Dihedral SF passes at $L=16$ with 426 parameters (6718199, two
passing seeds) and at $L=24$ with 3,894 (6718124, three passing
seeds). The plain Conv1D $L=24$ BKT reevaluations of the
3,745-parameter checkpoints still show split-half energy drift
(6718222). A new lower-width cohort runs as 6718343.

The staged Mott run met the $L=16$ energy target but missed
$G_1(8)$ in both evaluations (6717805). Its estimated $G_1(8)$
was about 0.039–0.041, against 0.02491 from DMRG. A separate
frozen diagnostic transfers the passing $L=10$ supervised Mott
checkpoint at 2,029 parameters to $L=16$ (6718413, 6718414).
Its two arms share weights and evaluation seeds, with the linear
readout weights multiplied by $16/10$ in one arm to offset the
length dependence of mean pooling. The artifact is marked as an
ED transfer and is excluded from cold-start capacity estimates.

At $L=16$ and 256 updates, the dihedral BKT bracket is $(426,969]$
(6718214, 6718093). Two seeds miss at 426 and all three pass at 969.
Array 6718440 tests an intermediate width. The plain Conv1D
512-update SF bracket at $L=16$ is $(217,721]$ (6718404, 6718193).
Two 217-parameter seeds miss with stationary evaluations. The third
shows energy drift. The 353-parameter point remains unresolved at
512 updates after the longer burn-in retry (6718321).
The $L=24$ 5,761-parameter SF cohort passes at both budgets (6718241
at 512). At $L=32$ and 512 updates, the 14,617-parameter SF cohort
has one pass, one miss, and one unresolved seed (6718105).

The 2,641-parameter plain Conv1D $L=24$ BKT width provides two
stationary physical misses, with energy drift in the third seed (6718344).
The resulting 512-update bracket is $(2{,}641,5{,}761]$;
3,745 remains unresolved. At $L=32$, the 9,657-parameter
512-update SF cohort passes two seeds (6718261).
At the same budget, BKT has one pass, one miss, and one unresolved
at 60,201 parameters (6718176). The unresolved seed's second energy
interval reaches 0.001007 above the reference. Array 6718501 reevaluates
the two checkpoints whose energy estimates were closest to the target.

Dihedral SF passes at $L=32$ with 14,723 parameters after 256 updates
(6717679, all three seeds) and at $L=16$ with 184 parameters (6718401,
two passing seeds). Array 6718476 trains the first $L=48$ dihedral
cohort. Array 6718477 runs its frozen evaluations separately.

The frozen Mott length-transfer diagnostic completed all four
evaluations (6718414, 6718415). Scaling the readout reduced the
energy-per-site error from about 0.335 to 0.019 and $G_1(8)$ from
about 0.573 to 0.196. Both are still outside tolerance. Finite-ring
effects in the source receptive field and errors in the transferred
representation could contribute.

At 512 updates, the smallest tested plain Conv1D SF pass at $L=32$
fell to 5,721 parameters (6718474). At $L=32$ BKT, both
60,201-parameter checkpoints in the higher-precision evaluations
pass (6718502). These observations give a BKT bracket of
$(29{,}521,60{,}201]$ and place the SF pass below its lower endpoint.
At $L=48$, the 121,201-parameter SF cohort is unresolved at 256
updates (6718121). At 512 updates, all three 59,641-parameter SF
seeds are unresolved because energy intervals straddle tolerance
(6718128). Array 6718554 evaluates two of those checkpoints more
precisely, while 6718512 trains at 121,201 parameters with the longer
budget. The first 512-update $L=48$ BKT cohort uses the same larger
parameter band. The generic reference archive lacked a scorable
$L=48$ BKT entry, so its initial plan stopped before training. Job
6718610 built the matched reference from the archived cap-256 and
cap-384 pair, checked its margins against the MPS bracket, and
retained both source hashes. Array 6718612 uses that reference.

The $L=16$ dihedral 256-update brackets tightened to $(99,184]$
for SF (6718488, 6718401) and $(583,969]$ for BKT (6718441,
6718093). The $L=32$ BKT dihedral experiment uses separate fit
and evaluation arrays (6718580, 6718581). This replaced the original
combined array while it was still pending and retained its report ID
6718423.

The FCNet 1,024-update SF training array completed on all three
seeds. Its first frozen-evaluation launch inherited the CUDA training
device and failed on CPU nodes (6718371). The planner now accepts an
explicit evaluation device. CPU reruns 6718596 and 6718599 use the
already trained SF and BKT checkpoints and fresh evaluation seeds.

At $L=24$ and 512 updates, 2,641 plain Conv1D parameters pass in
the superfluid phase on all three seeds (6718525). The same size
and training settings give two stationary misses at BKT (6718344).
At $L=16$ SF, the 59,947-parameter cold-start FCNet cohort has one
pass and two energy intervals that straddle tolerance at 1,024
updates (6718597). Array 6718630 reevaluates the passing checkpoint
and the closest unresolved checkpoint with 16,384 retained steps
per chain.

The 1,345-parameter SF cohort at $L=24$ records two physical misses
with stationary evaluations (6718621), giving a 512-update SF
bracket of $(1{,}345,2{,}641]$. Dihedral SF passes at $L=24$ with
2,029 parameters at 256 updates (6718419). Array 6718695 tests the
969-parameter point.

The 256- and 1,024-walker Mott continuations yield paired $G_1(8)$
means of 0.0332–0.0339 and 0.0339–0.0355, respectively (6718235,
6718238). Both pass energy and miss the correlation. The additional
256 updates bring both arms closer to the reference, and this
single-checkpoint pair shows similar residuals at the two walker
counts. Array 6718726 adds another 512 updates from the 256-walker
endpoint. Its independent frozen checks run as 6718727.

The FCNet BKT continuation with learning rate 0.03 and ridge 0.01
stopped at update 281 when sampled amplitudes or energies became
non-finite (6718713). The preceding SR direction norm rose from 30
to 402 to 46,634 over three updates. Array 6718800 repeats from the
same source with learning rate 0.015 and ridge 0.03. The CPU FCNet
superfluid cohort tests 1,536 updates (6718710).

Two mixed-proposal frozen evaluation arrays retest the drifting
plain Conv1D checkpoints at $L=32$ SF and $L=24$ BKT (6718778,
6718781). Both keep the original proposal count and mix in 25%
symmetric uniform transfers between distinct sites. The sampler
change applies only to the frozen checks.

The 59,641-parameter plain Conv1D superfluid point at $L=48$
passes after 512 updates using the longer frozen evaluations
(6718555). The same size missed at 256 updates (6717734).
The 969-parameter dihedral superfluid cohort at $L=24$ passes
all seeds after 256 updates (6718696).

The mixed frozen proposal runs completed and the flagged energy
drift persisted at both tested points (6718779, 6718782).
The $L=24$ BKT lower endpoint therefore remains 2,641 parameters.
The $L=32$ SF follow-up 6718807 tests a lower width under the
same training protocol. Summary 6718820 reconciles repeated
evaluations of the same training seeds into one plotted cohort
and retains the original report versions and endpoint protocols.

At $L=48$, 30,601 plain Conv1D parameters miss in two stationary
superfluid seeds (6718574). Together with the 59,641-parameter pass,
the 512-update bracket is $(30{,}601,59{,}641]$. The first $L=64$
SF trial at the same budget trains as 6718860 using the archived
reference, followed by frozen array 6718861.

FCNet at 15,055 parameters passes all three $L=16$ superfluid
seeds at 1,536 updates on CPU (6718922). That width missed under
the earlier, shorter protocol. The pending 1,024-update, smaller
GPU cohort was canceled when the projected start moved to the
next morning. The CPU replacement tests the same 1,536-update
recipe as the 59,947-parameter cohort. Arrays 6719109 and 6719112
test a lower width at $L=16$ and a first SF point at $L=24$.
The matched $L=16$ BKT test at 15,055 parameters runs as 6719116.

The longer Mott continuation finished with energy errors of about
0.00020 per site and two $G_1(8)$ means of 0.0321–0.0324 (6718728).
The means improved by roughly 0.001–0.002 relative to the previous
checkpoint and remain above the DMRG upper tolerance of 0.02666.
This diagnostic totals 1,024 updates at $U/t=8$ after the two ramp
stages. A three-seed $L=16$ Mott capacity crossing remains open.

The 59,947-parameter FCNet BKT continuation with the milder SR
recipe completed after 2,048 cumulative updates on seed 707.
Both energy intervals remained outside tolerance (6718801).
The wider 240,237-parameter cold-start probe was queued on an
H100 (6719177).

At $L=48$ and 512 updates, 121,201 plain Conv1D parameters miss
BKT on all three seeds (6718613). The same width passes SF
(6718513). The 240,000-parameter BKT band trains in array 6719137
and uses a separate frozen evaluation array, 6719138.

At $L=16$ and 1,536 updates, FCNet passes SF at 4,005 parameters
on all seeds (6719110). At 985 parameters, two seeds miss with
stationary evaluations and one fit becomes non-finite (6719215).
The bracket is $(985,4{,}005]$. Array 6719270 tests an intermediate width.
Arrays 6719217 and 6719240 extend the SF sweep to $L=24$ and $L=32$.
At BKT, at least two of the 15,055-parameter fits with the more
aggressive SR recipe became non-finite. An independent milder
cohort runs as 6719256.

At $L=32$ BKT, the 30,038-parameter dihedral 256-update cohort has
two long-distance correlation misses and one unresolved seed
(6718423). Array 6719282 repeats the width at 512 updates, followed
by frozen array 6719283. This tests training duration at fixed
capacity and a fixed physical target.

At 1,536 updates, the $L=16$ FCNet SF bracket tightens to
$(985,1{,}951]$ (6719215, 6719271). All three 1,951-parameter seeds
pass. At $L=24$, 15,041 parameters miss energy on all three seeds
with stable frozen diagnostics (6719218). Arrays 6719112 and
6719381 test higher widths at the same update budget.

The 3,894-parameter dihedral SF point at $L=32$ passes two seeds
at 256 updates (6719053), and the 8,126-parameter point remains
unresolved at $G_1(16)$ (6718245). At $L=24$, the 99-parameter
dihedral SF point supplies two stationary misses against the
969-parameter pass (6719274, 6718696). At BKT, the
969-parameter cohort has one pass and two unresolved seeds at
256 updates (6719163). Array 6719310 tests 512 updates at this
width.

At $L=64$, all three plain Conv1D 119,369-parameter SF fits miss
energy after 512 updates under stable frozen diagnostics (6718862).
The next width band is near 240,000 parameters (6719343, 6719344).

## December 3 overnight queue

The next roughly 12-hour window focuses on matched 512-update
comparisons. The $L=24$ dihedral SF cohort at 583 parameters passed
two seeds at 256 updates (6719366). The $L=32$ 969-parameter cohort
passed all three at 256 updates (6719329). The new SF cohorts test
those widths and the established 184-parameter $L=16$ point at the
same budget as the larger BKT cohorts. All existing arrays retain
their assigned settings and dependencies.

| New point | Fit array | Report |
| --- | --- | --- |
| Dihedral SF, $L=16$, 184 parameters, 512 updates | 6719484 | 6719485 |
| Dihedral SF, $L=24$, 583 parameters, 512 updates | 6719487 | 6719488 |
| Dihedral SF, $L=32$, 969 parameters, 512 updates | 6719490 | 6719491 |
| Dihedral BKT, $L=16$, 969 parameters, 512 updates | 6719493 | 6719494 |

Job 6719503 checks the pending 240,000-parameter plain Conv1D SF
report at $L=64$ (6719345). A verified cohort miss authorizes
the approximately 480,000-parameter test at the same 512-update
budget. The fit (6719504), frozen checks (6719505), and report
(6719506) record a skip if the prerequisite passes, remains
unresolved, or lacks a report. Larger trials can take several hours.
The queue and the prerequisite outcome determine the actual finish
time. The closeout job (6719508) reconciles reports into the PDF
and JSON under `capacity-20261202/summary-overnight-20261203/`.

AGY reviewed the priorities. Deep Mott remains an unresolved
result under the current energy and correlation gates. Further
Mott work and extra FCNet BKT work beyond the pending H100 probe
are deferred for this window.

The three matched 512-update dihedral SF cohorts passed all seeds
at 184, 583, and 969 parameters for $L=16,24,32$, respectively
(6719485, 6719488, 6719491). At BKT, the 969-parameter cohorts
passed all seeds at $L=16$ and $L=24$ (6719494, 6719311).
At $L=32$ BKT, 30,038 parameters passed two seeds at 512
updates (6719284). The same width had two correlation misses
at 256 updates (6718423).

The 236,881-parameter plain Conv1D cohort at $L=48$ BKT missed
on all three seeds (6719139). At $L=64$ SF, the 239,609-parameter
cohort had one miss and two unresolved seeds (6719345). Both
unresolved seeds had intervals straddling the energy and
long-distance correlation tolerances. The gate recorded the skip
(6719503). Its fit and evaluation jobs used three-minute
allocations to write the skip promptly (6719504, 6719505).

At 1,536 updates, FCNet missed the $L=24$ SF target at both
30,133 and 60,031 parameters (6719382, 6719114). The first
$L=32$ SF cohort missed at 59,749 (6719242). These sizes retain
tested misses and an open passing endpoint.

### Overnight closeout

The H100 FCNet BKT probe at $L=16$ finished all 1,536 updates
at 240,237 parameters (6719177). On seed 707, both frozen energy
intervals missed, with errors of 0.00191–0.00232 and
0.00200–0.00245 per site against the 0.001 tolerance (6719180).
This is a single-seed diagnostic.

Closeout job 6719508 completed with exit code `0:0`. Its summary
reconciled 153 report inputs and recorded zero input issues.
The watcher verified terminal states through Slurm accounting
for all 47 registered job IDs, including their array tasks.
The PDF and JSON are under
`capacity-20261202/summary-overnight-20261203/` in the archive.

## December 3 convergence checks

The earlier large-ring capacity points use fixed update budgets.
Longer training changed the classification of the plain Conv1D
59,641-parameter $L=48$ SF cohort and the dihedral
30,038-parameter $L=32$ BKT cohort. Longer frozen chains improved
precision, but they measure a fixed state. They leave the
training batch and learning rate untested at those larger sizes.

At $L=48$ BKT, three continuations start from the same
236,881-parameter checkpoint. They add 256 updates with the
original sample count and learning rate (6721368), half the
learning rate at fixed ridge (6721372), or twice the number of
walkers at the original rate (6721385). Each has an independent
pair of frozen evaluations. The doubled-batch job uses eight
CPU threads to accommodate the larger solve. Job 6721444 times
the same 24-update workload with three and eight threads on one
eight-CPU allocation. The $L=64$ SF precision array 6721361
reevaluates the two unresolved 239,609-parameter checkpoints
with four times as many retained steps per chain.

For deep Mott, arrays 6721391, 6721395, and 6721399 each add
512 updates from the same 14,723-parameter dihedral checkpoint.
They test the baseline, half the learning rate at fixed ridge,
and twice the training sample count, respectively. Arrays
6721427 and 6721431 test staged warm starts for plain Conv1D and
FCNet, each with 512 updates at the final coupling. These are
single-seed diagnostics. The warm-start history is part of
each recipe.

The two H100 FCNet continuations add 1,536 updates. They start from the $L=16$ BKT checkpoint
at 240,237 parameters (6721409) and the $L=24$ SF checkpoint
at 60,031 parameters (6721413). Independent frozen evaluation
runs on CPU after each GPU fit.

On the same node, the 24-update timing replay took 277 seconds
with three Torch threads and 136 seconds with eight. The eight-thread
allocation now runs a 256-update continuation of the 60,551-parameter
dihedral $L=48$ SF checkpoint (6721485, report 6721487). The cold
dihedral $L=48$ BKT cohort also uses eight threads per seed, testing
60,551 parameters at 512 updates (6721602, report 6721604).

At $L=24$ SF, both FCNet 30,133-parameter refinements take 512 more
updates from the same seed-303 checkpoint at learning rate 0.008,
and decay the ridge from 0.01 to 0.002 after update 128. They use
2,048 and 4,096 retained samples per update (6721536 and 6721540,
reports 6721538 and 6721542). A separate H100 FCNet $L=16$ BKT
refinement tests learning rate 0.005, 4,096 samples, and a ridge
decay from 0.03 to 0.003 (6721556, report 6721559).

The dihedral $L=16$ Mott sweep adds a ridge-only comparison at
0.01 (6721456, report 6721458) and a combined arm using 8,192
samples, learning rate 0.005, ridge decay from 0.01 to 0.001,
and 25% nonlocal transfers (6721561, report 6721563).

The initial FCNet H100 continuation at $L=16$ BKT used learning
rate 0.03 and ridge 0.01. It missed energy after 3,072 cumulative
updates. The first evaluation's energy error interval was
0.00118–0.00151 per site (6721411). Both staged
Mott runs missed energy and long-distance correlation. In the first
frozen evaluation, $G_1(8)$ was 0.0507 for Conv1D and 0.0726 for
FCNet against 0.0249 (6721429 and 6721433).

Reference report 6721596 collects the existing DMRG measurements
with the standard reference and scoring rules. At Mott $L=24$ and
$L=48$, the two highest scoring-ready caps are 256 and 384. The VMC
gates use distances $(6,8,12)$ and $(8,12,24)$, respectively, in
`capacity-20261202/dmrg-mott-references-20261203.json`. The first
submission (6721588) exited before processing because the compute
node lacked the specified system Python. The retry used the archived
environment used for VMC.

The $L=24$ SF FCNet continuation at 60,031 parameters passes both
frozen checks on one starting checkpoint after 3,072 cumulative
updates (6721415). Its per-site energy error intervals are
0.00057–0.00074 and 0.00053–0.00071. Independent cold starts at
60,031 and 30,133 parameters now test the same 3,072-update budget
on H100 (6721647 and 6721651, reports 6721649 and 6721653). Two
single-seed H100 probes at approximately 120,000 parameters cover
$L=32$ SF and $L=24$ BKT (6721655 and 6721659, reports 6721657 and
6721662). An additional $L=16$ BKT run extends the original
240,237-parameter trajectory to 6,144 cumulative updates with the
same learning rate and ridge (6721619, report 6721621).

Two cold-start diagnostics test a larger training batch and ridge
decay from 0.1 to 0.001 at learning rate 0.01. The $L=16$ Mott
dihedral run uses 8,192 samples per update on eight CPUs (6721623,
report 6721625). The $L=16$ BKT FCNet run uses 4,096 samples per
update on an H100 (6721627, report 6721629). The first $L=24$ Mott
dihedral run uses the new reference, 1,024 updates with 4,096
samples per update, and decays the ridge from 0.03 to 0.003
(6721610, report 6721612).

The plain Conv1D and FCNet cold $L=16$ Mott diagnostics use the
same 1,024-update protocol, 4,096 training samples per update,
learning rate 0.01, and a ridge decay from 0.1 to 0.001 after
update 256. They test 15,121 parameters on eight CPUs (6721671,
report 6721673) and 59,947 parameters on H100 (6721676, report
6721678), respectively.

The public `campus-gpu-large` queue offered V100 allocations while
regular H100 submissions were pending on priority. Separate FCNet
probes use that partition for Mott $L=16$ at 240,237 parameters
(6721701, report 6721703), SF $L=32$ at about 240,000 parameters
(6721705, report 6721707), and SF $L=24$ at 15,041 parameters
(6721709, report 6721711). The $L=16$ BKT H100 refinement with
4,096 training samples and lower learning rate still missed energy
at 2,048 cumulative updates (6721559). Its first frozen energy
error interval was 0.00137–0.00180 per site.

The 240,237-parameter FCNet BKT continuation passes after 6,144
cumulative updates on seed 707 (6721621). Its two frozen energy
error intervals are 0.00061–0.00080 and 0.00059–0.00078 per site.
Three cold starts test reproducibility at the same parameter count
and update budget. Seeds 101 and 202 use the H100 debug queue
(6721906) and seed 303 uses the public V100 queue (6721928). The
six independent CPU evaluations feed report 6721931.

The optional projected-momentum SR implementation is under review
in a separate source copy. Slurm job 6721834 checks the two solver
forms against a direct shifted ridge solve and runs a four-update
VMC smoke. The optimizer follows the projected direction and
Euclidean cap in [Goldshlager et al., section 3](https://arxiv.org/html/2401.10190#S3).
The smoke completed with exit code `0:0`, and the largest difference
from the direct float64 ridge solutions was $1.88\times10^{-14}$.
The $L=16$ Mott dihedral diagnostic compares momentum 0 and 0.9
with the same 0.03162 step cap, 2,048 samples per update, and
512 updates (6722184 and 6722188, reports 6722186 and 6722191).

The uncapped FCNet BKT cold seed 101 stopped at update 977 with
a non-finite sample. Its SR direction norm was 2.60 at update
973, 60.02 at 974, and greater than $10^9$ at 976. Job 6722232
repeats seed 101 from its original initialization with a 0.1
parameter-step cap and zero momentum as a separate diagnostic
(report 6722234). The 6721931 cohort retains the original failure.
Uncapped seed 202 also failed with a non-finite sample at update
484. Its capped counterpart is 6722265.

At $L=16$ Mott, the 14,723-parameter dihedral baseline, half
learning rate, and lower ridge continuations pass energy but miss
$G_1(8)$ in both evaluations (6721393, 6721397, and 6721458).
Their $G_1(8)$ means range from 0.0311 to 0.0324, with ESS of
about 288,000–319,000 per evaluation. The target upper edge is
0.02666 before expanding for Monte Carlo error.

For the 236,881-parameter plain Conv1D $L=48$ BKT checkpoint,
both 768-update continuations miss energy with interval lower
ends near 0.00107 per site. The half-rate arm passes $G_1(12)$
in both evaluations and leaves $G_1(24)$ unresolved (6721383).
It continues through 1,280 cumulative updates (6722356, report
6722358). At $L=64$ SF, the frozen precision report 6721362 leaves
both selected seeds unresolved at 239,609 parameters and 512
updates. Seed 202 retains its prior energy miss. Both selected
checkpoints continue through 1,024 cumulative updates (6722413
and 6722417, reports 6722415 and 6722419).

At $L=24$ SF, the 30,133-parameter FCNet polishing arm with
4,096 training samples passes on one seed, with an energy error
interval of 0.00059–0.00079 per site in the first frozen check
(6721542). The matched 2,048-sample arm is unresolved (6721538).
Three cold FCNet seeds at about 45,000 parameters and 3,072
updates are also running on public CPUs (6722313, report 6722315).

At $L=48$ BKT, doubling the training batch moves the
236,881-parameter continuation inside the energy and $G_1(12)$
tolerances. Both $G_1(24)$ intervals still overlap the tolerance
edge (6721387). Two fresh frozen runs retain four times as many
samples on that checkpoint (6722539, report 6722540). In the
$L=16$ Mott dihedral comparison, doubling the training batch moves
the $G_1(8)$ means to 0.02995 and 0.03010. Both intervals remain
above the gate (6721401). The 60,551-parameter Mott diagnostic
extends an existing 256-update checkpoint by 768 updates using
4,096 training samples per update (6722570, report 6722573).

The cold FCNet $L=16$ BKT cohort has three numerical failures
(6721931). Capped seed 101 completes all 6,144 updates and
still misses energy, with first interval 0.00104–0.00132
(6722234). The two other capped fits run as 6722265 and 6722483,
with a combined report after all frozen evaluation tasks (6722485).
The FCNet $L=32$ SF run at 239,625 parameters passes both correlation
gates and misses energy after 3,072 updates (6721707). Its continuation
targets 6,144 cumulative updates (6722543, report 6722545).

At $L=24$ SF, a cold run at 15,041 parameters passes on seed 707
after 3,072 updates (6721711). The independent three-seed cohort
uses the same V100 recipe (6722603, report 6722605). The three
30,133-parameter polishing runs each start from their own completed
1,536-update checkpoint, use fresh sampler streams, and add 512
updates at 4,096 samples per update (6722492, report 6722494).
The source manifest, fit and task records, and checkpoint are
hashed in the continuation manifest. This is a two-stage recipe.

Midday report 6722452 reconciles 167 input reports with zero input
issues. The PDF and JSON are in
`capacity-20261202/summary-convergence-20261203-midday/`.

The 30,133-parameter FCNet $L=24$ SF two-stage recipe passes seeds
202 and 303, with seed 101 unresolved (6722494). The matched
15,041-parameter $L=24$ and 1,951-parameter $L=16$ runs use their
own three cold prefixes and the same 512-update suffix (reports
6722726 and 6722734). The 985-parameter source cohort had an
earlier numerical failure on seed 101, so the initial continuation
plan stopped before fitting any seed (6722727). Separately, at
15,041 parameters and a cold 3,072-update V100 budget, seed 101
failed at update 195 (6722603). The other seeds remain part of
that cohort.

Longer frozen measurements of the $L=48$ BKT Conv1D doubled-batch
checkpoint pass both evaluations (6722540). The $G_1(24)$ error
intervals tighten to 0.01718–0.02302 and 0.01686–0.02337, with
ESS of about 47,000 and 38,400. The three-seed check starts from
that width's three completed 512-update prefixes, adds 256 updates
at 4,096 samples each, and uses the longer frozen protocol
(6722796, report 6722798). At $L=48$ SF, the dihedral 512-update
continuation leaves $G_1(24)$ unresolved (6721487). It continues
through 768 updates with 4,096 samples per update (6722710,
report 6722712).

The DMRG-guided $L=16$ Mott diagnostic uses the unchanged width-34
dihedral model. The smoke verified the cap-256 MPS against archived
energy and correlations and produced two independent frozen evaluator
outputs for the same labeled checkpoint (6722714–6722716). The full
diagnostic trains on independent MPS Born samples, then scores energy
and correlations using the existing frozen gates (6722768–6722771).
It is a separate test of whether trained weights can meet the existing
criteria at this width. A supervised miss leaves representability open.

At $L=24$ SF, the 15,041-parameter two-stage FCNet cohort passed
all three seeds (6722726). In the separate cold-start 3,072-update
CPU cohort, 44,903 parameters passed two of three seeds (6722315).
At $L=16$, all three 1,951-parameter two-stage seeds passed
(6722734). At 985 parameters, both completed prefixes still miss
after polishing and the original numerical failure is carried
forward (6722866). The staged FCNet $L=32$ test starts from the
completed 59,749-parameter prefixes and uses the same 512-update
suffix (6722813, report 6722815). A separate 239,625-parameter
$L=32$ SF diagnostic passes after 6,144 cumulative updates
(6722545). Its cold-start verification opens with seed 101 in
the H100 debug queue (6722933), after the public V100 queue
rejected the full array at the per-user submission limit.

The capped FCNet $L=16$ BKT 6,144-update cohort completes all
three fits, with one pass, one energy miss, and one unresolved
energy result (6722485). The cap lowers the learning rate in
505–519 updates per seed out of 6,144 (6722869). The follow-up
adds a 512-update polishing stage with 4,096 samples separately
to each completed seed (6722889, report 6722891). The $L=24$
BKT diagnostic tests the capped recipe at about 240,000
parameters (6722897, report 6722899).

The first guided diagnostic reduces the held-out teacher-weighted
centered log-amplitude RMSE from 1.744 to 0.0278. Both frozen
chains miss energy and correlations (6722771). This separates
the in-distribution fit metric from the physical acceptance tests.

The guided audit tests the same checkpoint on fresh Born draws,
uniform fixed-sector states, and one-hop neighbors (6723005–6723006).
Among uniform states with resolved positive teacher amplitudes, the
median Born-calibrated log-amplitude excess is 8.62. The audit
records small, zero, and negative approximate MPS outputs separately.
Retraining with all three streams and a one-sided penalty for
small unresolved MPS targets reduces the frozen energy error from
above 0.97 to about 0.009–0.010 per site. It still misses both energy
and $G_1(8)$ (6723122–6723124). The diagnostics remain outside the
capacity inputs.

The 8,192-sample dihedral $L=16$ Mott continuation passes energy
and $G_1(4)$ but misses $G_1(8)$ in both evaluations (6721563).
Two larger-batch cross-phase Mott warm starts add 1,024 updates
at $U/t=8$ after their ramps. Plain Conv1D starts from a passing
15,121-parameter BKT checkpoint (6722961, report 6722963). FCNet
starts from a passing 59,947-parameter SF checkpoint (6722965,
report 6722967).

The $L=64$ SF plain Conv1D continuations pass both frozen checks
on both selected starting checkpoints after 1,024 updates
(6722415 and 6722419). The continuations share a sampler seed and
remain diagnostics. The three-seed confirmation uses separate
sampler streams and the original three 512-update prefixes
(6723029, report 6723031). At $L=24$ SF, the 15,041-parameter cold
FCNet V100 cohort passes on seeds 202 and 303, with the recorded
numerical failure on seed 101 (6722605). The 7,453-parameter
FCNet CPU cohort misses at 1,536 updates (6722895) and continues
under the common two-stage recipe (6723078, report 6723080).

The 59,749-parameter $L=32$ SF FCNet two-stage cohort misses energy
on all three seeds (6722815). At 239,625 parameters the uncapped
cold starts fail on seeds 101 and 202 at updates 509 and 462
(6722933 and 6722976). Capped repeats for those seeds use the H100
debug queue (6723150 and 6723181). Seed 303's uncapped trial
remains in the original cohort.

Afternoon capacity report 6723058 reconciles 191 input reports
with zero input issues. The PDF and JSON are in
`capacity-20261202/summary-convergence-20261203-afternoon/`.

The capped-then-polished $L=16$ FCNet BKT cohort passes all three
seeds at 240,237 parameters and 6,656 cumulative updates (6722891).
The 59,947-parameter cohort uses the same capped prefix design
(6723324, report 6723326). At $L=24$ BKT, the 240,197-parameter
capped diagnostic passes correlations and misses energy at 6,144
updates (6722899). The next diagnostic increases the width to the
480,000-parameter band at the same budget (6723225, report 6723227).

The separate two-stage report (6723522) rechecks archived source
hashes, matching training recipes, and evaluation diagnostics. It
verifies FCNet SF brackets $(985,1{,}951]$ at $L=16$ and
$(3{,}403,7{,}453]$ at $L=24$ for the 1,536-plus-512-update recipe.
The $L=32$ SF 59,749-parameter point misses under that recipe.
At the larger width and longer budget, capped seed 101 at $L=32$
SF passes (6723152). The three-seed capped cohort report 6723469
uses the same 6,144-update protocol for all seeds.

All six frozen $L=48$ BKT dihedral evaluations timed out at
1 hour 45 minutes after all three fits completed (6721603).
The first retry reused the same schedule and the planner declined
it because a refinement requires longer chains or a changed device
or proposal (6723549). The queued retry uses the same checkpoints,
fresh streams, 8,320 retained steps, and four-hour CPU allocations
(6723571, report 6723572).

The $L=32$ SF FCNet capped cold cohort passes all three seeds at
239,625 parameters and 6,144 updates (6723469). The $L=64$ SF
Conv1D two-stage cohort passes two seeds and leaves one unresolved
at 239,609 parameters and 1,024 total updates (6723031). The
119,369-parameter cohort follows the same recipe (6723635, report
6723637). The 236,881-parameter $L=48$ BKT Conv1D two-stage cohort
at 768 updates has one energy miss and two unresolved $G_1(24)$
checks (6722798). A 1,024-update cohort uses the larger training
batch at half the learning rate in the suffix (6723746, report
6723748). At the same size in SF, the 768-update dihedral frozen
evaluations timed out and were resubmitted with a four-hour wall
limit (6724031, report 6724032).

The normalized two-stage report (6723751) verifies the same
raw endpoint recipes before grouping ring sizes that use $2L$
burn-in proposals per walker and update in both stages. It is in
`capacity-20261202/summary-matched-two-stage-normalized-20261203/`.

The common $L=16$ Mott cold protocol uses 1,024 updates at
4,096 samples per update and reduces the SR ridge from 0.1 to
0.001 at learning rate 0.01. The plain Conv1D 15,121-parameter
cohort misses all three seeds (6723690). DihedralConv1D at 14,723
parameters and FCNet at 59,947 parameters use that protocol in
6723693 and 6723697. FCNet seed 202 fails at update 564, and
its capped diagnostic runs separately (6724043, report 6724045).
The $L=24$ plain Conv1D and FCNet Mott probes and the $L=32$
dihedral Mott probe use the extended matched references (6723709,
6723714, and 6723720).

The onsite Gutzwiller diagnostic sets one existing dihedral channel
to the exact analytic onsite log-amplitude dependence, with random
initial values in the other feature channels. It computes the
fixed-number prior by dynamic programming and checks the unchanged
architecture's output on stress configurations (6723921). The
initial frozen pair checks whether the model starts below the
long-distance Mott correlation target (6723922–6723923).

The onsite prior uses $\alpha=5.75$ and has analytic $G_1(8)=0.00942$.
Both initial nearest-neighbor frozen intervals lie below the target,
and one fails the split-half check. The replacement pair uses a
25% nonlocal proposal mixture and 16,384 retained steps per chain
(6724169, report 6724170). The dependent SR diagnostic reuses the
same initializer only if that pair verifies a stable starting point
below the gate (6724171–6724173).

At $L=64$ SF, the 119,369-parameter Conv1D cohort has two misses
under the same 1,024-update two-stage recipe (6723637), yielding
the tested bracket $(119{,}369,239{,}609]$. The 30,601-parameter
$L=48$ SF cohort passes two seeds at that recipe and records one
numerical failure (6724190). The matched 59,641-parameter cohort
has completed training and is undergoing frozen evaluation
(6724192–6724194).

The $L=24$ FCNet BKT wider probe at 480,593 parameters misses
energy at 6,144 updates while passing the correlations (6723227).
The 240,197-parameter checkpoint now has a separate 1,536-update
larger-batch refinement (6724301, report 6724303). For $L=16$ BKT,
the 59,947-parameter capped prefix misses all three seeds (6723326).
The matched suffix runs as 6724316 with report 6724318. Evening
two-stage report 6724323 depends on the three incoming cohort
reports for these comparisons.

The $L=48$ SF Conv1D 59,641-parameter two-stage cohort passes
all three seeds (6724194). The 14,281-parameter cohort misses
all three seeds under the same recipe (6724479), giving a
matched bracket $(14{,}281,30{,}601]$ at this size. The $L=16$
BKT FCNet 59,947-parameter cohort passes all three seeds after
6,144 capped updates and 512 updates of refinement (6724318).
The 15,055-parameter capped prefix runs as 6724579. Evening
summary 6724323 verifies the matches available at its submission;
it predates the $L=48$ 14,281-parameter report.

The cold $L=16$ Mott FCNet 59,947-parameter cohort misses on two
seeds and records one numerical failure (6723700). The capped
repeat completes that seed and still misses (6724045). The
$L=24$ Conv1D 14,401-parameter cold Mott diagnostic also misses
(6723711). At $L=24$ BKT, the FCNet 240,197-parameter refinement
reduces the energy error to about 0.0021 per site and still misses
(6724303). A near-ceiling probe at about 960,000 parameters uses
the same 6,144-update capped recipe as the original test (6724618).

Both mixed-proposal frozen evaluations from the analytic onsite
prior remain far below $G_1(8)$ tolerance, with means 0.00969 and
0.00874.
One split-half shift narrowly exceeds the physical acceptance
tolerance (0.00187 versus 0.00175), so the extra preflight gate
blocked the dependent trial (6724170–6724173). The exact finite-sector
value and both frozen intervals establish the low starting correlation
for the purpose of this diagnostic. A separately recorded uncapped
trial from those weights fails at update 3 after an SR direction
spike (6724442). Its capped repeat uses a 0.02 parameter-step cap
and leaves the final frozen acceptance tests unchanged (6724463,
report 6724465).

The capped prior trajectory completes 512 updates. At the frozen
checkpoint, $G_1(8)$ is about 0.0396–0.0404 versus reference
0.02491, and the per-site energy error is 0.00150–0.00169 across
the two intervals (6724465). The continuation holds the final
ridge at 0.003 and adds another 512 updates (6724759–6724761).

The matched cold dihedral Mott cohort at $L=16$ passes energy
on all three seeds and misses $G_1(8)$ on all three (6723695).
The FCNet Mott result 6723700 has two raw misses and one numerical
failure. One miss was flagged for split-half shifts. The fresh
32,768-step evaluation pair on seed 101 again misses and brings
all split-half shifts below the observable tolerances (6725073).
The original unflagged miss on seed 303 remains evidence for the
same training cohort. The $L=24$ FCNet 60,031-parameter Mott
single-seed cold test also misses (6723716).

The 15,055-parameter FCNet $L=16$ BKT cohort passes all three
seeds after capped training and the matched 512-update suffix
(6725010). The 4,005-parameter counterpart uses the same two-stage
schedule (prefix 6725117, suffix 6725122, report 6725124).
Report job 6725057 verified 212 ordinary inputs and the then-available
staged inputs with zero input issues in both reports. Outputs are
`capacity-20261202/summary-1d-convergence-20261203/` and
`capacity-20261202/summary-1d-two-stage-20261203/`.

After 1,024 total updates from the analytic onsite prior, both
$L=16$ dihedral Mott frozen $G_1(8)$ intervals miss, with errors
about 0.0087–0.0107 and ESS above one million. The energy
intervals overlap the tolerance (6724761). Together with the
matched cold and coupling-ramp tests, this leaves the Mott
passing endpoints open under the tested energy-only protocols.

Updated report 6725207 verifies 215 ordinary inputs and 16
two-stage inputs with zero input issues. It explicitly records
reproducible cold Mott misses at $L=16$ for all three architectures.
The reports are under `summary-1d-convergence-20261203-2136/`
and `summary-1d-two-stage-20261203-2136/`.

The four-hour $L=48$ BKT dihedral refinement completes all six
frozen evaluations (6723571). All three seeds pass energy and
$G_1(12)$ and miss $G_1(24)$ at 60,551 parameters and 512 updates
(6723572). The two longer $L=48$ SF evaluations at 768 updates
give one passing $G_1(24)$ interval and one unresolved interval
(6724032). The 4,005-parameter FCNet $L=16$ BKT capped prefix
misses all three seeds (6725119). Its matched polishing and the
remaining scheduled diagnostics feed the automatic summary refresh
(6725305).

The 4,005-parameter FCNet $L=16$ BKT two-stage cohort initially has
one pass and two unresolved energy results (6725124). The first
precision plan's paired seed base overlaps a continuation sampler
seed and is rejected (6725383). The independent replacement pair
re-evaluates each unresolved fixed checkpoint with 32,768 retained
steps per chain (6725394, report 6725395). The combined report
reconciles two unflagged passes and one miss, establishing a passing
point at 4,005 parameters for 6,144 capped plus 512 refinement
updates (6725435). It has no matched lower failing endpoint.

The 23:16 two-stage snapshot is in
`capacity-20261202/summary-1d-two-stage-20261203-2316/` and has zero
input issues. The dependent closeout (6725305 and 6725436) adds the
remaining $L=48$ BKT and $L=32$ Mott evaluations when they finish.
The near-ceiling FCNet BKT diagnostic and earlier regular H100
submissions remained pending on scheduler priority at the end of the
December 3 monitoring window. A single 300-second watcher recorded
state changes and verified terminal states with Slurm accounting.

The overnight closeout jobs 6725305 and 6725436 completed. The
$L=32$ deep-Mott dihedral probe at 14,723 parameters passes energy
and misses both $G_1(8)$ and $G_1(16)$ in its two frozen checks
(6723722). The 236,881-parameter $L=48$ plain Conv1D BKT cohort
has one miss and two unresolved seeds (6723748).

## December 4 diagnostics

On December 4, six pending H100 arrays moved to V100S allocations
with their original job IDs, training manifests, and dependencies.
Jobs 6721647, 6721655, and 6721676 moved to `condo-cbatist2` under
`acf-utk0033` and QoS `condo`. Jobs 6721627, 6721651, and 6721659
moved to `campus-gpu-large` under `isaac-utk0254` and QoS
`campus-gpu`. GPU wall times were increased for the V100S runs.
The separate 959,963-parameter BKT diagnostic (6724618) remains
on the H100 debug queue.

The fixed-checkpoint deep-Mott particle–hole profile diagnostics
run on short CPUs at $L=16,24,32$ (6725987–6725989). They compare
log-amplitude ratios at every separation with regenerated cap-256
DMRG references, validate those references against the archived
energy and correlation measurements, and record signed amplitudes
and symmetry checks. These diagnostics do not enter the capacity
brackets.

The fixed-checkpoint training audit compares 2,048, 4,096, and
8,192 retained configurations per update at $L=16$ Mott, $L=48$
BKT, and $L=64$ superfluid. Each independent stream keeps eight
retained configurations per walker. Matched Mott and BKT runs add
1,024 initial proposals per walker to test equilibration separately
from batch size (6726004–6726008). These measure the sampled energy
gradient before SR preconditioning. The report (6726009) combines
them with the particle–hole profiles.

The first CPU diagnostic submissions reached a SciPy import error
because the system C++ runtime lacked GLIBCXX_3.4.29. The three
regenerated MPS exports completed and were retained. The launchers
now load the archived Anaconda C++ runtime for Python, and the
profile retries reuse those validated exports (6726015, 6726016,
and 6726023). Jobs 6726017–6726021 retry the sampling audits.
The combined retry report is 6726024. The original combined report
6726009 records the initial missing outputs.

All recovered MPS profile rows pass the positive-amplitude and
translation/reflection checks. The 14,723-parameter dihedral
checkpoint overestimates the longest isolated-pair log-amplitude
ratio by 0.494, 1.278, and 2.850 at $L=16,24,32$, respectively.
At $L=32$ the NQS ratios at separations 15 and 16 are equal to
about $4\times10^{-6}$ in log space, while the DMRG log ratio
falls by 0.117. This is the isolated-pair behavior expected from
the additive 15-site receptive field. The profile does not
replace the physical $G_1$ gate.

The first batch audits reveal substantial equilibration errors
for fresh walkers at the archived per-update burn-in. At $L=48$
BKT, 1,024 additional burn-in proposals raise the 8,192-sample
force cosine range to 0.974–0.990, but the three $G_1(24)$
estimates of 6.45–6.72 are still far above the frozen reference
0.482. The apparent force agreement therefore does not establish
correct sampling. Longer-burn audits follow for Mott, BKT, and
superfluid (6726030–6726034), including the 12,288-proposal frozen
evaluation scale on the two larger rings. These fresh-start
audits do not establish the bias of production's persistent chains.
Job 6726036 combines the longer-burn results when they finish.
At 12,288 initial proposals, the 8,192-configuration estimates
of $G_1(L/2)$ move to 0.496–0.511 at $L=48$ BKT and
0.641–0.650 at $L=64$ superfluid. The sampled energy forces still
show substantial between-stream variation. Jobs 6726058–6726062
compare 8,192, 16,384, and 32,768 retained configurations. The two
larger sizes each test both 12,288 and 24,576 initial proposals so
that additional equilibration and additional retained configurations
can be inspected separately. Job 6726063 combines these results.
All 15 sampling arms and three pair profiles were present in that
report. At 32,768 samples and 24,576 extra initial proposals, the
between-stream energy-force cosines range from 0.26 to 0.69 at
$L=48$ BKT and 0.70 to 0.76 at $L=64$ superfluid. The $L=16$ Mott
audit at 32,768 samples and 4,096 extra proposals gives 0.22–0.80.
The fixed-checkpoint audit therefore does not establish a sample
count that reliably aligns the force across all three regimes.

The isolated $L=32$ Mott dilation control changes the last circular
layer's dilation and padding from four to five. Its 14,723 parameters,
training seed, 1,024 updates, 4,096 retained samples per update, and
two frozen evaluation recipes match 6723722. Preparation 6726039
verified the source hashes and resolved settings. Training 6726048
uses Cascadelake CPUs on public `long-bigmem`, which offered the
earliest start estimate for a matching 4:45 allocation. Frozen
evaluations 6726049 and diagnostic report 6726050 follow. The
variant is excluded from the standard capacity inputs.

The two unresolved seeds from the 236,881-parameter $L=48$ BKT
Conv1D cohort get two fresh checks each at 65,536 retained steps
per chain and 24,576 initial proposals (6726213–6726215). Their
training checkpoints and reference remain fixed. The original
energy miss on seed 101 remains the basis for that seed's vote.
The two active V100S $L=24$ superfluid pipelines move their
dependent CPU evaluation/report jobs to `short` with unchanged
IDs (6721648, 6721649, 6721652, and 6721653).

The V100S 60,031-parameter $L=24$ superfluid FCNet cohort
completes all three fits on `condo-cbatist2`; all three seeds
pass their two frozen evaluations (6721649). The V100S
59,947-parameter $L=16$ BKT diagnostic passes both correlations
and misses energy against the $0.001t$ per-site threshold
(6721629). The remaining four GPU pipelines' dependent CPU jobs
also move to `short` with their original IDs. The H100 debug
job 6724618 stayed in place: at 03:58 EST its estimated start
was 12:10 EST, and dry runs on public V100S and A40 showed later
likely starts for wall times appropriate to its 6,144 updates.
It started at 06:32 EST.

The 30,133-parameter $L=24$ superfluid FCNet cohort also passes
all three seeds after V100S training (6721653). The 119,979-parameter
$L=32$ superfluid and 119,783-parameter $L=24$ BKT FCNet probes
miss their joint physical targets (6721657 and 6721662).
The uncapped 59,947-parameter Mott FCNet seed 707 stops at update
504 with non-finite sampled wavefunction or energy values
(6721676, report 6721678). The recovery (6726520–6726523) repeats
that cold seed with the archived 0.05 step cap. It is a separate
CPU diagnostic with the same physical gates. Public GPU dry runs
did not offer a start inside this monitoring window, and the
existing matched CPU cohort took under 90 minutes per complete fit.

The capped CPU retry completes 1,024 updates in 81 minutes and
misses energy and both Mott correlations in the frozen checks
(6726523). The cap recovers numerical completion for seed 707.

All four $L=48$ BKT precision evaluations complete. The first
report used a launcher that could not read the continuation
training metadata. A report-only retry with the archived
continuation source (6726683) validates the original evaluations,
and the two-stage summary (6726684) has zero input issues.
The four $G_1(24)$ intervals for seeds 202 and 303 still cross
the tolerance boundary. Seed 101 remains an energy miss.

The $L=32$ Mott dilation run and both evaluations complete
(6726048–6726050). The report verifies identical step-zero
weights. The longer receptive field reduces the isolated-pair
log-amplitude excess at $r=16$ from 2.850 to 2.553.
The ratio decreases by 0.0042 between $r=15$ and $r=16$, versus
0.117 in DMRG. Energy remains within tolerance, while both
$G_1(16)$ intervals miss.

The 959,963-parameter $L=24$ BKT FCNet completes 6,144 updates
in 59 minutes and 47 seconds on H100. Both frozen correlations
pass. Both energy-error intervals are about 0.0023–0.0027 per
site, above the 0.001 threshold (6724620). The GPU capacity
refresh (6725998), which waited for the seven GPU training
pipelines' frozen checks and reports, validates its 226 reported
inputs with zero input issues.

The isolated-pair contribution jobs 6726756–6726758 estimate
$P(1,\ldots,1)$ independently and combine it with the measured
pair amplitude. At $L=32$, the dilation-four and dilation-five
contributions to $G_1(16)$ are $2.30\times10^{-4}$ and
$1.71\times10^{-4}$, versus $1.33\times10^{-5}$ in DMRG.
After subtracting these contributions, the model residuals
remain approximately 0.0046–0.0068, versus 0.00070 from DMRG.
The discrepancy therefore extends to matrix elements involving
configurations besides the unit-filled state and a single pair.

The low-defect enumeration (6726816 and 6726817) sums all
half-ring transitions with at least one endpoint carrying at
most one particle–hole pair. After subtracting those terms,
the $L=32$ NQS contributions from configurations with at least
two defects at both ends are 0.0040–0.0058 for dilation four
and 0.0038–0.0046 for dilation five. Even the lower bounds on
these residuals exceed the full DMRG $G_1(16)=0.000717$.
Absolute sector contributions use the independently estimated
unit-filled weight. The decomposition does not assign DMRG
contributions to individual defect sectors.

The optional smaller-ring exact reference (6726821) uses
$L=12$, $N=12$, $U/t=8$, and the same inclusive cutoff $n_{\max}=6$.
The first solve encounters tiny negative components and fails the
strict positivity check. In the second solve (6726822), two initial
vectors give states that agree to $4.64\times10^{-15}$ in norm
after nonnegative cleanup. The raw negative-component norms are
about $10^{-16}$, and both final eigenpair residuals are below
$6\times10^{-14}t$. The 1,299,662-state reference yields
$E/L=-0.4916536428t$ and $G_1(6)=0.06326158$.

The $L=10$ dihedral checkpoint transfer to $L=12$ remains
outside the exact targets. Scaling the readout weights by 1.2
reduces the infidelity from 0.120 to 0.0107, and the exact
$G_1(6)$ of the scaled transfer is 0.14436 (6726833).
At 8,192 configurations, the IID energy-force cosines against
the exact force are 0.9983–0.9999. Mixed MCMC gives 0.848–0.938
after 128 initial proposals and 0.993–0.999 after 1,024.
The comparison holds the transferred weights fixed.
The three matched $L=12$ optimization arms (6726864) use
the same scaled transfer, Adam at $3\times10^{-4}$, and 64 updates.
They compare exact fidelity, exact energy, and sampled energy
with 4,096 configurations per update and 1,024 initial proposals
per walker. Exact-sector scores are recorded at updates 0, 32,
and 64. These are separate from the capacity sweep.

The repeat with a 192-update ceiling (6726934) verifies the
same initial tensor hash in all three arms. The ED $G_1(6)$
reference is 0.06326. Exact fidelity, exact energy, and sampled
energy end at $G_1(6)=0.08599$, 0.09224, and 0.09781,
respectively. Their energy-per-site errors are 0.00219,
0.00169, and 0.00211. All improve from the starting checkpoint
and all miss the joint physical target. The residual with
exact energy gradients shows that sampling alone cannot explain
the error under this initialization and training budget.

The 10:04 EST snapshot (6725997) completes with all 226 capacity
inputs validated and no study jobs left in the queue. Its PDF,
accounting, and queue snapshot are under
`capacity-20261202/summary-1d-morning-20261204/`.

The next $L=12$ diagnostic tests exact-fidelity optimization
with 2,029 and 14,723 dihedral parameters for up to 256 Adam
updates at learning rate 0.003, the archived $L=10$ fidelity
training rate. The wider model embeds the transferred narrow
wavefunction and verifies matching full-sector logits and scores
before the first update. The narrow run uses public CPUs (6727408).
The wide CPU embedding check (6727409) gates the wide public
V100S run (6727410). This diagnostic records exact fidelity,
energy, and correlation errors under the existing tolerances.

The narrow run 6727408 completed all 256 updates on `short` with
exit code `0:0` in 1h 07m. Its best-fidelity and best-joint
checkpoints are both at update 256, where the exact infidelity is
0.00120488 and still decreasing slowly. The energy per site is
$-0.49027912t$ against the ED $-0.49165364t$, an error of
0.00137453. $G_1(3)=0.14844458$ is within tolerance of the ED
0.15159278. $G_1(6)=0.07539510$ against 0.06326158 exceeds
the 0.00366308 tolerance by a factor of 3.31. The run therefore
misses the infidelity, energy, and $G_1(6)$ targets. The report is
`capacity-20261202/mott-l12-width-fidelity-20261204-w12/diagnostic-report.json`.

The wide embedding check 6727409 completed with exit code `0:0`.
The 14,723-parameter embedding reproduces the narrow full-sector
logits to $1.14\times10^{-5}$ and the narrow initial scores.
Its two smoke Adam updates move the infidelity from 0.0107 to
0.0846 and then 0.0144. The wide V100S run 6727410
(`campus-gpu-large`, `isaac-utk0487`) reached its two-hour wall
limit with state `TIMEOUT`. Its log contains only the update-0
score, and no diagnostic report was written. Both checkpoints left
in `capacity-20261202/mott-l12-width-fidelity-20261204-w34/` record
update 0. The width comparison is unresolved.

The repository validation job 6728267 completes with exit code
`0:0`. It checks SR, capped SPRING, dihedral symmetry, and frozen
sampling stride, then reproduces the continuation and SPRING
reports and preflights the dilation control against its pinned
baseline source. The combined capacity replay validates 226
ordinary and 20 two-stage inputs with zero input issues. Outputs
are under `capacity-20261202/commit-validation-6728267/`.

## December 7 deep Mott convergence criterion

The 1D study now requires energy per site and $G_1(1)$, $G_1(2)$,
and $G_1(3)$ for convergence at $U/t=8$. The [study plan](plan.md)
specifies the tolerances and frozen-evaluation rule. Earlier Mott
reports record the criterion used for each run.

Slurm array `6746864` evaluated the six saved $L=16$ DihedralConv1D
checkpoints from the 5,120-update direct-SR continuation. Both walker
layouts have three matched training seeds and two independent evaluations
per seed. All 12 evaluations passed energy per site and all three
short-range correlations against DMRG. Both layouts passed all three
seeds. The array and report job `6746865` completed with exit code
`0:0` by 4:21 p.m. EST. The report is
`mott-l16-local-convergence-20261207-151230/report.json` under the
project Lustre scratch directory.

The $L=32$ follow-up evaluates the archived standard and dilation-five
checkpoints at the short distances using their respective model
implementations (array `6748334`, report `6748335`). Each archived
checkpoint represents training seed 707. The new DihedralConv1D
cohort uses three fresh seeds, 14,723 parameters, 1,024 direct-SR
updates at learning rate and ridge 0.01, and 8,192 samples per update
from 512 walkers. Planning, training, evaluation, and reporting use
jobs `6748336` through `6748339` under
`mott-l32-local-20261207-190909` on the project Lustre scratch directory.

Both archived checkpoints passed both short-range evaluations on seed
707. The fresh fixed-ridge V100S run diverged on seed 101 at update 5.
The other two tasks took 360–688 seconds per update and were cancelled
before their first trained checkpoint because the six-hour allocation
could not reach it. The traces remain in the original run directory.

The replacement keeps width 34, 8,192 draws per update and a learning
rate of 0.01 on CPUs. It holds the ridge at 0.1 through update 256 and
tapers to 0.001 by update 2,048. Training seeds 101 and 202 run as
`6748928_0` and `6748928_1` on the public high-memory queues. The public
node cap blocked seed 303, so it runs as `6748944_2` on the group condo.
The two evaluation checkpoints are 1,024 and 2,048 updates; their
reports are jobs `6748942` and `6748930`, respectively. The output root
is `mott-l32-cpu-ridge-warmup-20261207-225729/` on Lustre scratch.

## December 7 larger-size CNN and non-neural variational baseline

The existing 14,723-parameter DihedralConv1D advances to a single-seed
$L=48$ Mott pilot first. Jobs `6748969` (V100S) and `6748971` (H100)
measure complete direct-SR updates with 4,096 draws and 2,048-row
amplitude batches. The H100 pilot proceeds to 256 updates if the
measured rate fits the allocation. Its short-range frozen evaluations
and report are jobs `6748973` and `6748975`. The output prefix is
`mott-l48-gpu-pilot-20261207-230729`. The matched CPU timing is job
`6748979`. If the H100 pilot fails or exceeds the throughput budget,
the 512-update CPU pilot and its evaluations release as jobs
`6748984`–`6748986`.

The pure Gutzwiller–Jastrow diagnostic (`mott_gutzwiller_jastrow.py`)
minimizes the exact finite-sector energy at $L=8$ and $10$. It compares
an on-site Gutzwiller factor with two density-Jastrow extensions,
nearest-neighbor and inverse lattice Laplacian, on the same
fixed-number condensate. Job `6748977` wrote
`mott-gutzwiller-jastrow-20261207-230752.json` on Lustre scratch.
Job `6748980` added a distance-resolved density Jastrow and the same
ansatz with an isolated particle–hole defect penalty. The latter gave
the lowest energy, with errors of $0.01250t$ at $L=8$ and $0.01447t$
at $L=10$ per site. All five variants missed the joint criterion.
The full comparison is
`mott-jastrow-distance-ablation-20261207-230956.json`.

The CNN hybrid benchmark (`mott_gj_cnn_hybrids.py`) compares the width-12
plain DihedralConv1D, a linear CNN correction to the fitted classical
state, and a nonlinear correction using pooled CNN features and four
density descriptors. Both hybrids start with zero neural correction and
the same frozen classical coefficients. The models share the initial
CNN trunk and fit the exact energy for 128 Adam updates at 0.003.
The linear and nonlinear hybrids have 2,029 and 2,305 trainable neural
parameters, respectively. The physical scores use energy per site and
$G_1(1)$, $G_1(2)$, and $G_1(3)$.

The two-update smoke job `6749089` verified the common initial state
and ring symmetries. Arrays `6749095` and `6749097` run seeds 101,
202, and 303 at $L=8$ and $L=10$, respectively. Their summaries are jobs
`6749096` and `6749098`, under
`mott-gj-cnn-hybrid-20261207-232718/` on Lustre scratch.

All three $L=8$ tasks and their summary finished with exit code
`0:0`. After 128 updates, the median energy errors per site in units of
$t$ were 0.11825 for the plain CNN, 0.01250 for the classical baseline,
0.00564 for the linear correction, and 0.00518 for the nonlinear
correction. Both hybrids passed $G_1(1)$ and $G_1(2)$ for every seed.
Energy and $G_1(3)$ missed their tolerances for every hybrid seed.
The nonlinear correction gave lower energy in two of three paired
seeds. The full comparison is in `l8-summary.json`.

All three $L=10$ tasks and their summary also completed. The median
energy errors per site in units of $t$ were 0.14620 for plain
DihedralConv1D, 0.01447 for the classical baseline, 0.00813 for the
linear correction, and 0.00787 for the nonlinear correction. Both
hybrids missed the joint convergence criterion for all three seeds.
See `l10-summary.json` beside the $L=8$ summary.

## December 7 superfluid and BKT test of the product ansatz

Job `6749155` ran exact ED comparisons of two pure Jastrow forms at
$U/t=2$ and $3.275$ on $L=8$ and $10$ rings. The distance-resolved
form with the isolated-defect term passed the $L=8$ superfluid cell
and missed the $L=10$ energy tolerance by $8.75\times10^{-6}t$ per
site. At BKT it passed both correlation tolerances and had energy
errors of $0.00396t$ and $0.00414t$ per site, respectively. The
report is `gutzwiller-jastrow-gapless-probe-20261207-234636.json`.

The cross-phase benchmark (`gj_cnn_cross_phase.py`) fits the same
classical feature family as the Mott product separately at each
coupling and size. It compares the frozen classical state, a plain
width-12 DihedralConv1D, and the product with a linear CNN residual.
Jobs `6749174`–`6749178` cover the smoke test, three seeds per
phase at $L=8$ and $10$, and the two summaries. They use 128 exact
Adam updates with energy per site and $G_1(\lfloor L/4\rfloor)$ and
$G_1(L/2)$ as the physical targets. The output root is
`gj-cnn-cross-phase-20261207-234808/` on Lustre scratch.

The $L=8$ array and summary completed with exit code `0:0`.
The product passed energy and both correlations on all three seeds
at each coupling. Its median energy errors were $8.03\times10^{-5}t$
per site in the superfluid and $4.93\times10^{-4}t$ per site at BKT.
The plain CNN passed zero of three seeds in both phases at 128
updates. The pure Jastrow passed in the superfluid and missed the
BKT energy threshold. The report is `l8-summary.json`.

## December 8 Mott product optimization at longer budgets

The width-12 product with fixed classical coefficients replays the
same six $L=8$ and $L=10$ training seeds from the 128-update benchmark
and extends them to 1,536 full-sector exact-energy updates. Adam
uses learning rate 0.003 through update 512, tapers exponentially
to 0.0003 at update 1,280, and holds that rate for the final 256
updates. The reports compare the replayed update 128 against the
archive and track energy, $G_1(1)$, $G_1(2)$, $G_1(3)$, and exact
gradient norms per site. Terminal checkpoints retain the CNN and
Adam state.

Smoke job `6749262` precedes arrays `6749263` and `6749264` for
$L=8$ and $L=10$, followed by summaries `6749265` and `6749266`.
The output root is `mott-gj-linear-convergence-20261208-000935/`
on Lustre scratch.

All six fits and both summaries completed with exit code `0:0`.
All three seeds passed the joint exact-energy and short-range criterion
by the scored checkpoint at update 352 for $L=8$ and update 576 for
$L=10$. At 1,536 updates, the median energy errors per site were
$1.68\times10^{-4}t$ and $2.71\times10^{-4}t$, respectively. Across the
six fits, the last 256 updates lowered energy by
$1.35\times10^{-5}t$ to $3.70\times10^{-5}t$ per site. The final exact
gradient infinity norms per site were $2.13\times10^{-5}$ to
$5.98\times10^{-5}$. At update 128, the largest replay discrepancy was
$1.89\times10^{-5}$ in a correlation on the $L=10$ seed 101.

The overnight DihedralConv1D passed at $L=32$ on two of three seeds at
1,024 updates and all three at 2,048 updates (reports `6748942`
and `6748930`). The $L=48$ CPU pilot passed both frozen checks on
seed 707 at 512 updates (report `6748986`).

## December 8 FCNet, Conv1D, and Gutzwiller–Jastrow CNN scaling

The FCNet and plain Conv1D Mott campaign uses energy per site and
$G_1(1)$, $G_1(2)$, and $G_1(3)$ at every size. Job `6752365` rescores
seven archived checkpoints at $L=16$ and $24$ with two frozen
evaluations each. The earlier FCNet seed 202 at $L=16$ had a
numerical failure before a terminal checkpoint. Jobs `6752366`
and `6752367` train and evaluate new three-seed cohorts at $L=24$
and $32$ and single-seed scouts at $L=48$ and $64$, using parameter
bands near 60,000 for FCNet and 15,000 for plain Conv1D. Each fit
has 1,024 direct-SR updates, 4,096 draws per update, learning rate
0.01, and a ridge that falls from 0.1 to 0.001 after update 256.
Job `6752368` records passes, misses, and incomplete evaluations
under `mott-fc-conv-scaling-20261208-115710/`.

GJDihedralConv1D registers the product of a fixed-number condensate,
trainable Gutzwiller–Jastrow terms, and DihedralConv1D. The screening
recipe preselects width 12 and Adam learning rate 0.003 with at most
2,048 exact-fidelity updates per seed and the existing fidelity
threshold. Jobs `6752413`–`6752417` run the CPU SR and checkpoint
smoke test and the three-phase $L=8$ and $L=10$ ED confirmations.
Passing both ED screens releases the three-phase $L=16$ VMC
cohorts in job `6752418`. A passing phase releases its larger
single-seed scouts in job `6752420`. The output root for that
pipeline is `gj-dihedral-scaling-20261208-115944/` on Lustre.

The FCNet and Conv1D Mott report `6752368` completed. Both
architectures missed the joint criterion in their three-seed
$L=24$ and $L=32$ cohorts. The plain Conv1D scout was inconclusive
at $L=48$ and missed at $L=64$. The FCNet scouts stopped on
nonfinite sampled values at updates 277 and 620 at $L=48$ and
$L=64$, respectively. The archived $L=16$ rescoring also
missed on every evaluable seed.

The last hybrid $L=8$ ED task `6752414_2` had a public maintenance
reservation on `long-bigmem`. It moved to public `short` with its
original job ID and started at 6:17 p.m. EST on December 8.
The $L=8$ report still waits for that seed before releasing the
$L=10$ confirmation.

The $L=8$ screen completed and passed all three phases (report
`6752415`). The $L=10$ array `6752416` started after the report.
The pending VMC jobs were replaced by arrays `6754870` and
`6754871` to advance a phase after its first passing frozen state at
$L=16$. The new workflow tries up to three seeds at $L=16$ and
uses one seed per larger size. The ED array and its report
`6752417` retain their job IDs.

The $L=10$ screen finished with median infidelities
$9.00\times10^{-5}$ in the superfluid, $4.45\times10^{-4}$ at BKT,
and $1.18\times10^{-3}$ in deep Mott. Mott seed 101 individually
passed at $5.07\times10^{-4}$. The Mott cohort median qualified for
the bounded ED retest. Jobs `6755120`–`6755124` plan, replay, and
extend the three Mott fits on their original nodes, then merge the
results. The $L=16$ VMC array `6755162` now depends on that merge.
The larger-size tests use separate public short-queue tasks for
training and evaluation. Their job groups are `6755163`–`6755165`
for superfluid, `6755166`–`6755168` for BKT, and
`6755169`–`6755171` for Mott.

The three $L=10$ Mott retests completed through update 4,096.
The largest replay-score discrepancy was $1.09\times10^{-12}$.
The final infidelities for seeds 101, 202, and 303 were
$1.63\times10^{-4}$, $5.87\times10^{-4}$, and $4.21\times10^{-4}$,
respectively. Merge job `6755124` completed with exit code `0:0` and
recorded the passing Mott median in `ed-l10-bounded-retest-report.json`.

The superfluid $L=16$ VMC task `6755162_0` started on `campus-bigmem`.
That QoS's one-node limit held the other phases. BKT (`6755162_1`)
and deep Mott (`6755162_2`) started after moving their existing jobs
to public `long-bigmem` and `campus`, respectively. The later scout
jobs retain their dependencies on the original task IDs.

The $L=48$ and $L=64$ scout fits and paired evaluations were moved to
public `campus` with a six-hour wall limit. Earlier $L=48$ dihedral
sampling timings and the current hybrid training rate indicated a
risk of overrunning the short partition. The $L=24$ and $L=32$ tasks
remain on `short`.

Superfluid and BKT each passed the $L=16$ physical targets on seed
101 in both frozen evaluations. The two $L=16$ Slurm tasks completed
with exit code `0:0`. Their larger fits started at all four sizes.
The BKT $L=48$ and $L=64$ fits moved to public `long-bigmem` and
`campus-bigmem`, respectively, when `campus` held them for resources.
The superfluid $L=64$ fit started on `condo-cbatist2` after the public
queues had no eligible slots.

The first cold deep-Mott seed passed $G_1(1)$, $G_1(2)$, and $G_1(3)$
in both frozen checks. Its energy errors were $0.00274t$ and
$0.00280t$ per site. The scheduled cohort advanced to seed 202.
Job `6756333` separately extends the saved 1,024-update Mott seed 101
weights by another 1,024 direct-SR updates with fresh walkers. The
continuation holds learning rate 0.01 and the preceding run's final
ridge 0.001. It has two fresh frozen checks and writes its report under
`mott-l16-seed101-extension/`.

The Mott continuation completed with exit code `0:0` and passed
both frozen evaluations after 2,048 total updates. The energy errors
were $4.16\times10^{-4}t$ and $4.09\times10^{-4}t$ per site.
All three short-range correlations passed both runs. This checkpoint
releases the four larger, cold-start Mott scouts. The $L=24$ and
$L=32$ jobs are `6756863`–`6756864`, the $L=48$ and $L=64$ jobs
are `6756865`–`6756866`, and `6756867` merges them. Pending jobs
`6755169`–`6755171` were canceled after submitting their replacements.
The original $L=16$ cold-start cohort continues independently.

The $L=16$ Mott cold-start cohort `6755162_2` completed with exit code
`0:0`. All three 1,024-update seeds missed energy in both evaluations.
Seeds 101 and 202 passed all three short-range correlations. Seed 303
passed $G_1(1)$ and $G_1(3)$, with $G_1(2)$ unresolved in both
checks. The recorded $L=16$ Mott pass comes from the longer seed 101
continuation.

Superfluid report job `6755165` completed with exit code `0:0`.
The hybrid passed all physical checks at $L=16$ on seed 101 and at
$L=24,32,48,64$ on scout seed 707. Each larger result has two
independent frozen evaluations in its corresponding `sf-l*/report.json`.

BKT report job `6755168` completed with exit code `0:0`. The
hybrid passed at $L=16,24,32,48$. At $L=64$, energy and $G_1(16)$
passed both checks, and both $G_1(32)$ means were within tolerance.
The first $G_1(32)$ error interval extended $2.15\times10^{-4}$
beyond the conservative tolerance. The second check passed, giving
an unresolved result in `bkt-l64/report.json`.

The $L=48$ and $L=64$ Mott fits finished with exit code `0:0`.
Their paired frozen evaluations have six-hour allocations. Slurm
denied a wall-time increase after they started. Recovery jobs
`6758022` and `6758023` wait for the corresponding evaluation tasks,
preserve completed results, and rerun only unfinished evaluations
with the original checkpoint and sampler settings. The final Mott
report `6756867` now waits for those recovery jobs as well.

After the first $L=48$ frozen check passed three hours of runtime,
job `6758125` was released on `campus-bigmem` to run the second check
independently. Both evaluators use the same manifest and checkpoints.
The exclusive evaluation task record assigns the second check to one
job. Recovery job `6758022` waits for both evaluator jobs before it can
archive any incomplete artifacts or rerun either check.

Job `6758125` completed the second $L=48$ check in 44 minutes on
`srm1527`. The first check's allocation `6756866_2` had run more
than four and a half hours with no completed result. It was stopped
after verifying the second result and routing `6758022` to the same
public high-memory node. The recovery keeps the finished check and
archives the interrupted first attempt before rerunning it.

The recovered first $L=48$ check took 44 minutes, and `6758023`
verified both $L=64$ checks were already complete. Final Mott report
job `6756867` completed with exit code `0:0` at 8:23 a.m. EST on
December 9. The 1,024-update cold-start scouts passed all three
short-range correlations at $L=24,32,48,64$ in both frozen checks.
Their two energy errors per site were $0.00262$–$0.00264t$ at $L=24$,
$0.00232$–$0.00247t$ at $L=32$, $0.00139$–$0.00141t$ at $L=48$,
and $0.00113$–$0.00128t$ at $L=64$. Each exceeded the $0.001t$
tolerance. The only passing Mott state in this campaign was the
$L=16$ seed 101 continuation through 2,048 total updates. All tracked
jobs had left the queue by the 8:37 a.m. EST check.

## December 9 size-scaling follow-up

The follow-up runs under `vmc-follow-up-20261209-112655-PNftlf/` on
Lustre scratch. `job-ids.txt` records submissions and `report-jobs.txt`
lists the final report IDs. All production jobs use CPUs. Earlier
matched $L=48$ direct-SR timings favored CPUs over H100 and V100S.
Jobs `6759916` and `6759917` compare CPU and H100 on short frozen
evaluations of the same SF $L=48$ dihedral and BKT $L=64$ hybrid
checkpoints. The CPU finished the two cases in 273 and 129 seconds
of evaluation time. The H100 was still on the first case after
7 minutes 41 seconds and was canceled. The queued V100S comparison
`6759918` was also canceled.

Superfluid $L=48$ DihedralConv1D at 60,551 parameters and BKT $L=64$
GJDihedralConv1D at 2,062 parameters each get two fresh evaluations
with 32,768 retained steps per chain. The SF evaluations run in
`6760003` with 16-hour allocations, replacing the shorter pair
`6759933`. Their report `6759934` gates SF $L=64$ at the same width.
The BKT hybrid evaluations run in `6759936`, with report `6759937`.

BKT DihedralConv1D at $L=48$ continues seed 202's 60,551-parameter
checkpoint for 512 additional updates (`6759941`, report `6759943`).
The $L=64$ scouts use 768 updates at 239,609 plain Conv1D parameters
(`6759973`, report `6759975`) and 60,551 dihedral parameters
(`6759947`, report `6759949`). The plain Conv1D replacement increased
the SR workspace cap to 10,000 MiB after the first job `6759944`
stopped during preflight.

Deep-Mott GJDihedralConv1D continues saved $L=24,32,48,64$ weights for
another 1,024 updates with fixed learning rate 0.01, ridge 0.001,
and fresh sampler and evaluation seeds. The fit jobs are `6759950`,
`6759953`, `6759956`, and `6759959`. Their reports release the
14,723-parameter $L=64$ DihedralConv1D fit `6759962`. The Mott checks
use energy per site and $G_1(1)$, $G_1(2)$, and $G_1(3)$. Public
CPU start estimates delayed seven ready jobs to December 11, so they
started on the available `condo-cbatist2` CPUs.

The first two hybrid Mott continuations pass the joint target after
2,048 total updates. At $L=24$, the two frozen energy errors were
$5.32$ and $5.99\times10^{-4}t$ per site. At $L=32$, they were
$1.03\times10^{-4}t$ and $6.36\times10^{-5}t$ per site. All three
short-range correlations pass in both evaluations at both sizes.
Report jobs `6759952` and `6759955` completed with exit code `0:0`.

The $L=48$ Mott hybrid continuation also passes both checks after
2,048 total updates. The two energy errors were $5.50$ and
$6.04\times10^{-4}t$ per site (report `6759958`). The $L=48$ BKT
dihedral continuation passes energy and $G_1(12)$ and misses
$G_1(24)$ in both checks (report `6759943`). The 768-update $L=64$
BKT plain Conv1D scout misses energy and both correlations (report
`6759975`). All three report jobs completed with exit code `0:0`.

The $L=64$ Mott hybrid continuation passes after 2,048 total updates
in report `6759961`. Both frozen checks pass $G_1(1)$, $G_1(2)$, and
$G_1(3)$. Their energy errors are $1.97$ and $1.70\times10^{-4}t$
per site. With the earlier $L=16$ result, the hybrid now has a passing
Mott checkpoint at every tested size through $L=64$.
The baseline $L=64$ Mott DihedralConv1D fit `6759962` started on
public `campus` after the four hybrid continuation reports completed.

The longer frozen pair verifies the $L=64$ BKT hybrid at 2,062
parameters on the saved 1,024-update checkpoint. Both checks pass
energy, $G_1(16)$, and $G_1(32)$. Their energy errors were $8.15$
and $8.18\times10^{-4}t$ per site, and their $G_1(32)$ errors were
0.01734 and 0.01726 against the conservative tolerance of 0.02301.
Report `6759937` completed with exit code `0:0`.

The longer SF $L=48$ pair verifies the 60,551-parameter
DihedralConv1D checkpoint. The two $G_1(24)$ error intervals were
$[0.02800,0.03155]$ and $[0.02651,0.03030]$ against the conservative
tolerance of 0.03237. Energy and $G_1(12)$ pass both checks as well.
Report `6759934` completed with exit code `0:0` at 12:26 a.m. EST on
December 10, and the gated SF $L=64$ fit `6759938` started on public
`campus` at the same parameter count.

The $L=64$ BKT DihedralConv1D fit `6759947` completed 768 updates.
Frozen replica `6759948_1` completed in 5 hours 26 minutes. Replica
`6759948_0` reached its six-hour wall limit. Recovery job `6766216`
archived the incomplete attempt and restarted only that evaluation
on public `campus-bigmem` with a ten-hour allocation. Report
`6759949` waits for the recovery. The two pending $L=64$ SF evaluation
tasks `6759939` were also given ten-hour walls at the same model size.

The restarted BKT evaluation `6766216` finished in 3 hours 13 minutes,
and report `6759949` completed with exit code `0:0`. At $L=64$, plain
DihedralConv1D passes energy in both checks. Both $G_1(32)$ errors,
0.06989 and 0.06578, exceed the tolerance of 0.02301. The $L=64$ Mott
DihedralConv1D at 14,723 parameters passes both checks after 1,024
direct-SR updates (report `6759964`). Its energy errors are $6.44$
and $6.63\times10^{-4}t$ per site, and all three short-range
correlations pass both evaluations.

The $L=64$ SF DihedralConv1D fit completed its 768 updates. Both
frozen checks pass energy and $G_1(16)$. The $G_1(32)$ errors were
0.05405 and 0.04829 against the conservative tolerance of 0.03089,
so the checkpoint misses the joint target. The two evaluation
tasks finished in 6 hours 57 minutes and 4 hours 54 minutes. Final
report `6759940` completed at 3:58 p.m. EST on December 10.
All eleven final reports exited `0:0`, and the hourly check at
4:40 p.m. EST found no tracked jobs left in `squeue`.

## December 13 translation-only convolution and standalone GJ

TranslationConv1D passed at $L=16,24,32$ with 75, 470, and 1,002
parameters in the superfluid and 585, 1,002, and 30,292 in BKT. Deep Mott
passed at $L=16,24,32,48,64$ with 14,430 parameters. The last pass used
two 32,768-step frozen evaluations (job `6784296`).

| Gapless cell | 240,175 parameters | 999,167 parameters at the cutoff |
| --- | --- | --- |
| Superfluid $L=48$ | Unresolved on $G_1(24)$ | Unresolved on $G_1(24)$ |
| Superfluid $L=64$ | Missed $G_1(32)$ | 1,024-update fit complete. Evaluations cancelled at the cutoff. |
| BKT $L=48$ | Missed $G_1(24)$ | Missed $G_1(24)$ in both evaluations |
| BKT $L=64$ | Missed $G_1(32)$ | The fit and its continuation reached their wall-time limits. Latest saved weights are at 896 cumulative updates. |

At both $L=48$ ceiling points, energy per site and $G_1(12)$ passed in
both frozen evaluations. The BKT $L=48$ ceiling report is from job
`6788359`. Superfluid $L=64$ training job `6788360` wrote the
1,024-update checkpoint. Evaluation job `6788809` was cancelled at
10 p.m. EST on December 13. BKT $L=64$ job `6789643` reached update
1,007 and saved weights through update 768. Continuation job
`6792539` inherited those weights, refreshed the walker seed, and
saved another 128 updates. Its dependent evaluation was cancelled by
Slurm after the timeout. The original dependent evaluation `6789644`
was cancelled from hold at 11:04 p.m. EST on December 13, leaving the
Slurm queue empty. The superfluid checkpoint needs two fresh frozen evaluations.
The BKT checkpoint needs 128 more updates before its two evaluations.
The trial and comparison files are in the Lustre campaign
`translation-conv-capacity-20261212.vqWzSP/`.

The standalone GJ fits with the isolated-defect term had no verified VMC
pass. Energy missed for $L=24,32,48,64$ in the superfluid and for
$L=16,24,32,48,64$ in BKT and deep Mott. The superfluid $L=16$ VMC
energy remained unresolved. The smallest exact-energy miss was $L=10$
in the superfluid, where $L=8$ passed, and $L=4$ in both BKT and deep
Mott. The $L=4$ energy errors were $0.00322t$ and $0.00740t$ per site,
respectively. The original reports are in the Lustre campaign
`translation-gj-scaling.inFbJP/`.

## December 17 workstation closeout and ISAAC-NG restart

The December 14–17 CPU runs used fresh initializations while ISAAC-NG was
unavailable. The December 13 Lustre checkpoints retain their original
status. [Restart instructions](REPRODUCE.md#translationconv1d-cluster-restart)

### Collected ED results

TranslationConv1D passed both screens. Each size had 27 tuning trials
and nine confirmations. Entries are median infidelities over three
confirmation seeds per phase, with a passing threshold of $10^{-3}$.

| Sites | Superfluid | BKT | Deep Mott |
| ---: | ---: | ---: | ---: |
| 8 | 5.582e−5 | 3.619e−5 | 7.965e−5 |
| 10 | 4.982e−5 | 7.803e−5 | 8.405e−5 |

### Collected DMRG references

Periodic DMRG used Julia 1.13.3, ITensors 0.9.27 and ITensorMPS 0.4.1,
$N_{\max}=6$, seed 123, a requested truncation cutoff of $10^{-12}$ and
up to 42 sweeps for the high-cap runs. All three reached bond dimension
1,024 and passed the sweep and observable stability checks. The final
truncation errors exceeded the requested cutoff.

| Point | Check cap | Sweeps at 1,024 | Energy/site at 1,024 | Energy margin | Largest required G1 margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| SF 48 | 384 | 10 | −1.3443948391 | 1.43e−7 | 9.29e−6 |
| SF 64 | 512 | 13 | −1.3442120709 | 1.28e−7 | 7.53e−6 |
| BKT 64 | 512 | 12 | −1.0503967807 | 1.81e−7 | 1.47e−5 |

The following one-body correlations are DMRG reference values at
$\chi=1024$. The two columns give the distances tested by VMC.

| Point | $G_1(L/4)$ | $G_1(L/2)$ |
| --- | ---: | ---: |
| SF 48 | 0.67326697 | 0.63737230 |
| SF 64 | 0.64331174 | 0.60894231 |
| BKT 64 | 0.48836208 | 0.45021412 |

The final report includes the BKT cap-512 repeat that converged on
sweep 41. The earlier report used cap 384 before this repeat finished.

### Incomplete VMC evaluations

The SF 48 fit completed 1,024 direct-SR updates on 24 CPU threads with
width 406 (999,167 parameters), seeds 707 and 480700 for initialization
and sampling, 512 walkers, 48 burn-in proposals and eight draws per walker
per update. The learning rate was 0.01 and the ridge decreased from 0.1
after update 256 to 0.001 at the end. Its first frozen evaluation stopped
during the move back to ISAAC-NG without a result. The second never ran.
SF 64 never started locally. The spare four-thread BKT 64 fit stopped
after six updates with only step zero saved. No workstation VMC point
has a verified score. Keep CPU costs separate from cluster timings.
