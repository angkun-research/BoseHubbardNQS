# 1D Bose–Hubbard capacity scaling

We compare the MPS bond dimension and neural-network parameter count needed
to match ground-state energy and one-body correlations on periodic rings.
The calculations use zero temperature, unit filling, and inclusive onsite
cutoff `Nmax=6`. The superfluid, BKT, and deep-Mott cases use $U/t=2$, $3.275$,
and $8$, respectively. Here $U$ multiplies $n_i(n_i-1)/2$. The legacy 1D VMC
code takes $U/2$.

[Study protocol](plan.md) · [Reproduction guide](REPRODUCE.md) ·
[Run ledger](pilot-run.md) · [Critical-behavior reference](../../CriticalBehavior/RESULTS.md)

## Accuracy criteria

The exact-diagonalization (ED) screen requires median squared infidelity
$1-F\le10^{-3}$ over three seeds in each phase at $L=8$ and $10$. Sampled VMC
uses energy per site and one-body correlations against a verified DMRG
reference. The tolerances are $10^{-3}t$ for energy per site and
$0.05|G_{1,\mathrm{ref}}(r)|+5\times10^{-4}$ for $G_1(r)$.

| Phase | Required distances in the current VMC test |
| --- | --- |
| Superfluid and BKT | $r=L/4,L/2$ |
| Deep Mott | $r=1,2,3$ |

One passing training seed establishes that the model meets the targets at
the tested size and parameter count. Each pass requires two independent
frozen evaluations with simultaneous 95% intervals inside the tolerances
after accounting for reference uncertainty. The earlier two-of-three seed
rule measured training reproducibility. The original Mott half-ring
measurement is retained as a decay diagnostic.
[Protocol changes](pilot-run.md#december-7-deep-mott-convergence-criterion) ·
[Target implementation](vmc_targets.py)

## TranslationConv1D results collected December 14–17, 2026

Both ED screens passed and all three DMRG references converged at
$\chi=1024$. **No workstation VMC score was verified.** Each score
requires two completed frozen evaluations of the same checkpoint.

| Workstation run | Training updates | Completed evaluations | VMC status |
| --- | ---: | ---: | --- |
| Superfluid $L=48$ | 1,024 / 1,024 | 0 / 2 | Training complete. First evaluation interrupted. |
| Superfluid $L=64$ | 0 / 1,024 | 0 / 2 | Never started |
| BKT $L=64$ | 6 / 1,024 | 0 / 2 | Training interrupted |

[Collected ED and DMRG values](pilot-run.md#december-17-workstation-closeout-and-isaac-ng-restart)
include energy and correlation measurements. The [fresh ISAAC-NG campaign](REPRODUCE.md#translationconv1d-cluster-restart)
is planned. No jobs have been submitted for it as of December 17.

## Verified NQS results

Each entry gives the largest passing ring and the smallest parameter count
observed to pass there as of December 13, 2026. The passing counts are upper
bounds under the tested training budgets.

| Model | Superfluid | BKT | Deep Mott |
| --- | --- | --- | --- |
| FCNet | $L=32$, 239,625 | $L=16$, 4,005 | No verified pass |
| Plain Conv1D | $L=64$, 239,609 | $L=48$, 236,881 | No verified pass |
| Translation-only Conv1D | $L=32$, 1,002 | $L=32$, 30,292 | $L=64$, 14,430 |
| DihedralConv1D | $L=48$, 60,551 | $L=32$, 30,038 | $L=64$, 14,723 |
| Gutzwiller–Jastrow × DihedralConv1D | $L=64$, 2,062 | $L=64$, 2,062 | $L=64$, 2,062 |

The width-12 hybrid passed at all tested sizes in all three phases. Its
deep-Mott passes at $L=24,32,48,64$ used 2,048 SR updates. DihedralConv1D
missed $G_1(32)$ at $L=64$ in both gapless phases.
[Baseline follow-up](pilot-run.md#december-9-size-scaling-follow-up)

The translation-only control uses three circular convolutions with dilations
1, 2, and 4 followed by global mean pooling. It shares the dihedral trunk's
15-site receptive field. At 999,167 parameters, BKT $L=48$ missed $G_1(24)$
and superfluid $L=48$ remained unresolved on the same observable. The
superfluid $L=64$ fit completed training at the ceiling. The BKT $L=64$
fit has a checkpoint at 896 cumulative updates. Neither December 13 checkpoint had a
complete pair of ceiling evaluations at the maintenance cutoff.
[Parameter sweep and maintenance status](pilot-run.md#december-13-translation-only-convolution-and-standalone-gj)

## Standalone Gutzwiller–Jastrow

The fixed-number condensate includes onsite Gutzwiller, distance-resolved
Jastrow, and isolated-defect terms. In exact-energy fits it passed in the
superfluid at $L=8$ and narrowly missed the energy tolerance at $L=10$.
In BKT and deep Mott, the energy missed even at $L=4$.

In VMC, standalone GJ missed the energy target at $L=16,24,32,48,64$ in BKT
and deep Mott. In the superfluid, both correlations passed at all tested
sizes, while energy missed at $L=24,32,48,64$ and remained unresolved at
$L=16$. [Run details](pilot-run.md#december-13-translation-only-convolution-and-standalone-gj)

## Historical MPS baseline

The brackets give a tested failing lower bond cap and a passing upper cap
after sweep-stability checks. The Mott column uses the original half-ring
benchmark, which predates the current short-range criterion.

| Sites | Superfluid | BKT | Deep Mott |
| ---: | ---: | ---: | ---: |
| 16 | (20, 24] | (20, 24] | (20, 24] |
| 24 | (24, 28] | (28, 32] | (24, 28] |
| 32 | (28, 32] | (28, 32] | (24, 28] |
| 48 | (32, 40] | (32, 40] | (20, 24] |
| 64 | (32, 40] | (40, 44] | (16, 24] |

The tested Mott caps stay at or below 28. The gapless brackets allow
overlapping scaling trends through $L=48$, and the differing $L=64$ brackets
leave the asymptotic exponents unresolved.
[Original pilot and evidence export](pilot-run.md#repository-closeout)

## Data and code

Generated reports, checkpoint tables, and figures can be kept locally under
`ScalingStudy/1D/results/`, which Git ignores. The run ledger gives the
original report names, job IDs, and update budgets for the ISAAC-NG runs.

Use [ED fitting and model definitions](ed_fit.py),
[the fidelity screen](ed_fidelity.py), [VMC training](vmc_train.py),
[frozen evaluation](vmc_evaluate.py), and [the planner and reporting code](adaptive_vmc.py)
to reproduce production workflows. The [reproduction guide](REPRODUCE.md)
lists the solver inputs and historical diagnostics.
