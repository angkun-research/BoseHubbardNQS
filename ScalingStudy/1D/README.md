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

## Largest verified NQS rings

Each entry gives the largest passing size and the smallest passing parameter
count observed there through December 10, 2026.

| Model | Superfluid | BKT | Deep Mott |
| --- | --- | --- | --- |
| FCNet | $L=32$, 239,625 | $L=16$, 4,005 | No verified pass |
| Plain Conv1D | $L=64$, 239,609 | $L=48$, 236,881 | No verified pass |
| DihedralConv1D | $L=48$, 60,551 | $L=32$, 30,038 | $L=64$, 14,723 |
| Gutzwiller–Jastrow × DihedralConv1D | $L=64$, 2,062 | $L=64$, 2,062 | $L=64$, 2,062 |

The width-12 hybrid passed at all tested sizes in all three phases. The
deep-Mott hybrid passes at $L=24,32,48,64$ followed 2,048 total SR updates.
At $L=64$ the plain dihedral fits missed $G_1(32)$ in both gapless phases.
The larger Mott FCNet and plain Conv1D runs produced a mix of target misses,
numerical failures, and an unresolved evaluation. These outcomes describe
the attempted budgets. Passing counts are upper bounds on the capacity
required, and the tested budgets vary across models.
[Final follow-up](pilot-run.md#december-9-size-scaling-follow-up)

## Standalone Gutzwiller–Jastrow

At $L=8,10$, exact-energy fits of the fixed-number condensate with onsite
Gutzwiller, distance-resolved Jastrow, and isolated-defect terms were compared
against ED. The standalone state passed the superfluid test at $L=8$ and
missed the $L=10$ energy tolerance by $8.75\times10^{-6}t$ per site. At BKT
it passed the two tested correlations, with energy errors of $0.00396t$
and $0.00414t$ per site. In deep Mott it missed energy and $G_1(3)$ at both
sizes. With the classical coefficients fixed, the CNN correction brought
the small-ring fits within the joint targets after training. Standalone
Gutzwiller–Jastrow remains untested in the $L=16$–$64$ VMC sweep.
[Standalone and hybrid benchmarks](pilot-run.md#december-7-larger-size-cnn-and-non-neural-variational-baseline)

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
